# -*- coding: utf-8 -*-
"""
Синхронные субтитры EN -> RU для Windows.

Захватывает системный звук (всё, что слышно в наушниках/колонках) через WASAPI loopback,
поэтому работает с любой программой звонка: Zoom, Teams, Телемост, Meet в браузере и т. д.
Распознаёт английскую речь и показывает русский перевод полоской поверх всех окон.

Режимы (переключаются правой кнопкой мыши по субтитрам):
  - Локально (офлайн): faster-whisper + Argos Translate. Без ключей, звук никуда не уходит.
  - Облако (Яндекс): SpeechKit + Yandex Translate. Нужны API-ключ и folder_id.
  - Облако (OpenAI): транскрибация + перевод моделью. Нужен API-ключ.

Запуск для проверки без звонка:  python subtitles.py --file speech.wav
"""
import argparse
import datetime
import io
import json
import os
import queue
import sys
import threading
import time
import wave

import numpy as np

if getattr(sys, "frozen", False):  # собранный .exe: настройки и стенограммы рядом с ним
    BASE = os.path.dirname(sys.executable)
else:
    BASE = os.path.dirname(os.path.abspath(__file__))


def _writable(d):
    try:
        t = os.path.join(d, ".write_test")
        open(t, "w").close()
        os.remove(t)
        return True
    except Exception:
        return False


if not _writable(BASE):  # например, exe лежит в C:\ или Program Files
    BASE = os.path.join(os.environ.get("APPDATA") or os.path.expanduser("~"), "SubtitlesEN-RU")
    os.makedirs(BASE, exist_ok=True)
CFG_PATH = os.path.join(BASE, "config.json")
LOG_PATH = os.path.join(BASE, "subtitles.log")


def log(msg):
    try:
        with open(LOG_PATH, "a", encoding="utf-8") as f:
            f.write(f"{datetime.datetime.now():%Y-%m-%d %H:%M:%S} {msg}\n")
    except Exception:
        pass


def log_exc(prefix):
    import traceback
    log(prefix + "\n" + traceback.format_exc())
SR = 16000  # частота, которую ждут распознаватели

DEFAULT_CFG = {
    "mode": "cloud",
    "cloud_provider": "openai",
    "local": {"whisper_model": "small.en", "device": "auto"},
    "yandex": {"api_key": "", "folder_id": ""},
    "openai": {
        "api_key": "",
        "base_url": "https://api.openai.com/v1",
        "stt_model": "gpt-4o-mini-transcribe",
        "translate_model": "gpt-4o-mini",
    },
    "glossary": {"roadmap": "дорожная карта"},
    "ui": {"font_size": 28, "show_original": True, "opacity": 0.85, "width": 1100},
    "audio": {"pause_ms": 600, "max_segment_sec": 7, "min_rms": 0.004},
    "save_transcript": True,
}


def deep_merge(base, extra):
    out = dict(base)
    for k, v in (extra or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = v
    return out


def load_cfg():
    cfg = DEFAULT_CFG
    if os.path.exists(CFG_PATH):
        with open(CFG_PATH, "r", encoding="utf-8") as f:
            cfg = deep_merge(DEFAULT_CFG, json.load(f))
    return cfg


def save_cfg(cfg):
    with open(CFG_PATH, "w", encoding="utf-8") as f:
        json.dump(cfg, f, ensure_ascii=False, indent=2)


def resample(x, src_rate, dst_rate=SR):
    if src_rate == dst_rate or len(x) == 0:
        return x.astype(np.float32)
    n = int(round(len(x) * dst_rate / src_rate))
    t_src = np.linspace(0, 1, len(x), endpoint=False)
    t_dst = np.linspace(0, 1, n, endpoint=False)
    return np.interp(t_dst, t_src, x).astype(np.float32)


def to_wav_bytes(audio16k):
    pcm = (np.clip(audio16k, -1, 1) * 32767).astype(np.int16)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes(pcm.tobytes())
    return buf.getvalue()


# ---------------------------------------------------------------- нарезка речи на фразы
class Segmenter:
    """Режет поток на фразы по паузам. Порог громкости подстраивается под фоновый шум."""

    def __init__(self, rate, on_segment, pause_ms=600, max_sec=7.0, min_rms=0.004):
        self.rate = rate
        self.on_segment = on_segment
        self.frame = int(rate * 0.03)  # 30 мс
        self.pause_frames = max(1, int(pause_ms / 30))
        self.max_frames = int(max_sec / 0.03)
        self.min_rms = min_rms
        self.noise = min_rms
        self.pre = []  # ~300 мс до начала речи
        self.buf = []
        self.speech_frames = 0
        self.silent_run = 0
        self.rest = np.zeros(0, np.float32)

    def feed(self, x):
        x = np.concatenate([self.rest, x])
        n = len(x) // self.frame
        for i in range(n):
            self._frame(x[i * self.frame:(i + 1) * self.frame])
        self.rest = x[n * self.frame:]

    def _frame(self, f):
        rms = float(np.sqrt(np.mean(f * f)) + 1e-9)
        thr = max(self.min_rms, self.noise * 3.0)
        voiced = rms > thr
        if not voiced:  # медленно следим за уровнем шума
            self.noise = 0.95 * self.noise + 0.05 * rms
        if not self.buf:
            if voiced:
                self.buf = self.pre + [f]
                self.speech_frames = 1
                self.silent_run = 0
            else:
                self.pre = (self.pre + [f])[-10:]
            return
        self.buf.append(f)
        if voiced:
            self.speech_frames += 1
            self.silent_run = 0
        else:
            self.silent_run += 1
        if self.silent_run >= self.pause_frames or len(self.buf) >= self.max_frames:
            self.flush()

    def flush(self):
        if self.buf and self.speech_frames >= 13:  # меньше ~0,4 с речи — шум
            audio = np.concatenate(self.buf)
            self.on_segment(resample(audio, self.rate))
        self.buf, self.pre = [], []
        self.speech_frames = self.silent_run = 0

    def idle(self):
        """Звук перестал приходить совсем (в Windows loopback молчит, если ничего не играет)."""
        if self.buf:
            self.flush()


# ---------------------------------------------------------------- захват системного звука
class LoopbackCapture(threading.Thread):
    def __init__(self, cfg, seg_q, status, level=lambda v: None):
        super().__init__(daemon=True)
        self.cfg, self.seg_q, self.status, self.level = cfg, seg_q, status, level

    @staticmethod
    def _default_loopback(pyaudio, p):
        wasapi = p.get_host_api_info_by_type(pyaudio.paWASAPI)
        dev = p.get_device_info_by_index(wasapi["defaultOutputDevice"])
        if dev.get("isLoopbackDevice"):
            return dev
        for lb in p.get_loopback_device_info_generator():
            if dev["name"] in lb["name"]:
                return lb
        raise RuntimeError(f"не найден loopback для «{dev['name']}»")

    def _current_default_name(self, pyaudio):
        p = pyaudio.PyAudio()  # новый экземпляр видит актуальный список устройств
        try:
            return self._default_loopback(pyaudio, p)["name"]
        finally:
            p.terminate()

    def run(self):
        try:
            import pyaudiowpatch as pyaudio
        except Exception:
            log_exc("Не загрузился модуль звука PyAudioWPatch")
            self.status("Модуль звука не загрузился — см. subtitles.log")
            return
        a = self.cfg["audio"]
        while True:  # переподключаемся, если сменилось устройство вывода (надели наушники и т. п.)
            p = pyaudio.PyAudio()
            stream = None
            try:
                dev = self._default_loopback(pyaudio, p)
                ch = int(dev["maxInputChannels"])
                rate = int(dev["defaultSampleRate"])
                seg = Segmenter(rate, self.seg_q.put, a["pause_ms"], a["max_segment_sec"], a["min_rms"])
                raw_q = queue.Queue()

                def cb(data, frames, info, flags, q=raw_q):
                    q.put(data)
                    return (None, pyaudio.paContinue)

                stream = p.open(format=pyaudio.paFloat32, channels=ch, rate=rate, input=True,
                                input_device_index=dev["index"],
                                frames_per_buffer=int(rate * 0.03), stream_callback=cb)
                stream.start_stream()
                log(f"Захват звука: {dev['name']}, {rate} Гц, каналов {ch}")
                self.status(dev['name'].replace(' [Loopback]', ''), ready=True)
                last_check = last_lvl = time.time()
                peak = 0.0
                while True:
                    try:
                        data = raw_q.get(timeout=0.3)
                        x = np.frombuffer(data, np.float32).reshape(-1, ch).mean(axis=1)
                        if len(x):
                            peak = max(peak, float(np.sqrt(np.mean(x * x))))
                        seg.feed(x)
                    except queue.Empty:
                        seg.idle()
                    if time.time() - last_lvl > 0.25:
                        self.level(peak)
                        peak, last_lvl = 0.0, time.time()
                    if time.time() - last_check > 4:
                        last_check = time.time()
                        if self._current_default_name(pyaudio) != dev["name"]:
                            seg.idle()
                            self.status("Сменилось устройство звука — переподключаюсь…")
                            break
            except Exception as e:
                log_exc("Ошибка захвата звука")
                self.status(f"ошибка: {str(e)[:80]} — повтор через 3 с")
                time.sleep(3)
            finally:
                try:
                    if stream:
                        stream.stop_stream()
                        stream.close()
                    p.terminate()
                except Exception:
                    pass


class FileCapture(threading.Thread):
    """Подаёт WAV-файл как будто он звучит в реальном времени — для проверки без звонка."""

    def __init__(self, path, cfg, seg_q, status, level=lambda v: None):
        super().__init__(daemon=True)
        self.path, self.cfg, self.seg_q, self.status, self.level = path, cfg, seg_q, status, level

    def run(self):
        with wave.open(self.path, "rb") as w:
            rate, ch, sw = w.getframerate(), w.getnchannels(), w.getsampwidth()
            raw = w.readframes(w.getnframes())
        if sw == 1:  # 8-бит WAV — беззнаковый
            x = (np.frombuffer(raw, np.uint8).astype(np.float32) - 128) / 128
        else:
            dtype = {2: np.int16, 4: np.int32}[sw]
            x = np.frombuffer(raw, dtype).astype(np.float32) / float(np.iinfo(dtype).max)
        x = x.reshape(-1, ch).mean(axis=1)
        a = self.cfg["audio"]
        seg = Segmenter(rate, self.seg_q.put, a["pause_ms"], a["max_segment_sec"], a["min_rms"])
        self.status(f"Файл: {os.path.basename(self.path)}", ready=True)
        step = int(rate * 0.1)
        for i in range(0, len(x), step):
            chunk = x[i:i + step]
            self.level(float(np.sqrt(np.mean(chunk * chunk))) if len(chunk) else 0.0)
            seg.feed(chunk)
            time.sleep(0.1)
        seg.feed(np.zeros(rate, np.float32))
        seg.idle()


# ---------------------------------------------------------------- движки
HALLUCINATIONS = {"", "you", "thank you.", "thanks for watching!", "thank you for watching.", ".", "bye."}


class LocalEngine:
    name = "Локально (офлайн)"
    context_aware = False

    def __init__(self, cfg, status):
        status("Загружаю Whisper… (первый раз скачивается модель)")
        try:
            from faster_whisper import WhisperModel
        except ImportError:
            raise RuntimeError("в этой версии нет офлайн-моделей — нужна полная версия (run.bat)")
        lc = cfg["local"]
        device = lc.get("device", "auto")
        try:
            self.model = WhisperModel(lc["whisper_model"], device=device,
                                      compute_type="int8" if device != "cuda" else "float16")
        except Exception:
            self.model = WhisperModel(lc["whisper_model"], device="cpu", compute_type="int8")
        status("Загружаю модель перевода… (первый раз скачивается)")
        import argostranslate.package
        import argostranslate.translate
        self.at = argostranslate.translate
        if not self._find():
            argostranslate.package.update_package_index()
            pkg = next(p for p in argostranslate.package.get_available_packages()
                       if p.from_code == "en" and p.to_code == "ru")
            argostranslate.package.install_from_path(pkg.download())
        self.tr = self._find()
        self.glossary = cfg.get("glossary", {})
        self.prev = ""

    def _find(self):
        langs = {l.code: l for l in self.at.get_installed_languages()}
        if "en" in langs and "ru" in langs:
            return langs["en"].get_translation(langs["ru"])
        return None

    def stt(self, audio):
        segs, _ = self.model.transcribe(audio, language="en", beam_size=1, vad_filter=True,
                                        condition_on_previous_text=False,
                                        initial_prompt=self.prev[-200:] or None)
        text = " ".join(s.text.strip() for s in segs).strip()
        if text:
            self.prev = text
        return text

    def translate(self, text, context):
        out = self.tr.translate(text)
        # Глоссарий в офлайн-режиме: подстановка, если термин остался английским
        for en, ru in self.glossary.items():
            out = out.replace(en, ru)
        return out


class YandexEngine:
    name = "Облако (Яндекс)"
    context_aware = False

    def __init__(self, cfg, status):
        import requests
        self.rq = requests.Session()
        y = cfg["yandex"]
        if not y["api_key"] or not y["folder_id"]:
            raise RuntimeError("Впишите yandex.api_key и yandex.folder_id в config.json")
        self.rq.headers["Authorization"] = f"Api-Key {y['api_key']}"
        self.folder = y["folder_id"]
        self.glossary = cfg.get("glossary", {})

    def stt(self, audio):
        pcm = (np.clip(audio, -1, 1) * 32767).astype(np.int16).tobytes()
        r = self.rq.post("https://stt.api.cloud.yandex.net/speech/v1/stt:recognize",
                         params={"lang": "en-US", "format": "lpcm", "sampleRateHertz": SR,
                                 "folderId": self.folder},
                         data=pcm, timeout=20)
        r.raise_for_status()
        return r.json().get("result", "").strip()

    def translate(self, text, context):
        body = {"folderId": self.folder, "texts": [text],
                "sourceLanguageCode": "en", "targetLanguageCode": "ru"}
        if self.glossary:
            body["glossaryConfig"] = {"glossaryData": {"glossaryPairs": [
                {"sourceText": k, "translatedText": v} for k, v in self.glossary.items()]}}
        r = self.rq.post("https://translate.api.cloud.yandex.net/translate/v2/translate",
                         json=body, timeout=20)
        r.raise_for_status()
        return r.json()["translations"][0]["text"]


class OpenAIEngine:
    name = "Облако (OpenAI)"
    context_aware = True

    def __init__(self, cfg, status):
        import requests
        o = cfg["openai"]
        if not o["api_key"]:
            raise RuntimeError("ключ не задан — правая кнопка мыши → «Ввести ключ OpenAI…»")
        self.rq = requests.Session()
        self.rq.headers["Authorization"] = f"Bearer {o['api_key']}"
        self.base = o["base_url"].rstrip("/")
        self.o = o
        self.glossary = cfg.get("glossary", {})

    def stt(self, audio):
        r = self.rq.post(f"{self.base}/audio/transcriptions",
                         files={"file": ("a.wav", to_wav_bytes(audio), "audio/wav")},
                         data={"model": self.o["stt_model"], "language": "en"}, timeout=30)
        r.raise_for_status()
        return r.json().get("text", "").strip()

    def translate(self, text, context):
        gl = "\n".join(f"{k} = {v}" for k, v in self.glossary.items())
        ctx = "\n".join(f"EN: {e}\nRU: {r}" for e, r in context)
        sys_msg = ("Ты синхронный переводчик с английского на русский, переводишь живую речь для "
                   "субтитров. Переводи смысл, коротко и естественно; сохраняй имена и числа; "
                   "распознавание может ошибаться — восстанавливай очевидный смысл. "
                   "Выводи только перевод.")
        if gl:
            sys_msg += "\nГлоссарий (использовать строго):\n" + gl
        user = (f"Контекст (не переводить):\n{ctx}\n\n" if ctx else "") + f"Переведи:\n{text}"
        r = self.rq.post(f"{self.base}/chat/completions", json={
            "model": self.o["translate_model"], "temperature": 0.2,
            "messages": [{"role": "system", "content": sys_msg}, {"role": "user", "content": user}],
        }, timeout=30)
        r.raise_for_status()
        return r.json()["choices"][0]["message"]["content"].strip()


def friendly_error(e):
    code = getattr(getattr(e, "response", None), "status_code", None)
    if code == 401:
        return "Неверный API-ключ — правая кнопка мыши → «Ввести ключ…»"
    if code == 403:
        return "Сервис отказал в доступе (часто: недоступен из вашего региона)"
    if code == 429:
        return "Лимит или закончились деньги на счёте API"
    if e.__class__.__name__ in ("ConnectionError", "Timeout", "ConnectTimeout", "ReadTimeout"):
        return "Нет связи с сервисом — проверьте интернет"
    return f"Ошибка: {str(e)[:120]}"


ENGINES = {"local": LocalEngine, "yandex": YandexEngine, "openai": OpenAIEngine}


def engine_key(cfg):
    return "local" if cfg["mode"] == "local" else cfg["cloud_provider"]


# ---------------------------------------------------------------- обработка фраз
class Worker(threading.Thread):
    def __init__(self, cfg, seg_q, ui_q):
        super().__init__(daemon=True)
        self.cfg, self.seg_q, self.ui_q = cfg, seg_q, ui_q
        self.engine = None
        self.want = engine_key(cfg)
        self.history = []
        self.log = None
        if cfg.get("save_transcript"):
            d = os.path.join(BASE, "transcripts")
            os.makedirs(d, exist_ok=True)
            fn = datetime.datetime.now().strftime("%Y-%m-%d_%H-%M") + ".txt"
            self.log = open(os.path.join(d, fn), "a", encoding="utf-8")

    def status(self, text, ready=False):
        log("СТАТУС " + text)
        self.ui_q.put(("status", text))

    def switch(self, key):
        self.want = key
        self.engine = None

    def _ensure_engine(self):
        if self.engine is not None and self.engine_key == self.want:
            return True
        key = self.want
        try:
            self.engine = ENGINES[key](self.cfg, self.status)
            self.engine_key = key
            self.status(f"Режим: {self.engine.name}")
            return True
        except Exception as e:
            log_exc(f"Не запустился режим {key}")
            self.engine = None
            self.engine_key = None
            self.status(f"{ENGINES[key].name}: {e}")
            self.want = None if key != "local" else key
            return False

    def run(self):
        self._ensure_engine()
        while True:
            try:
                audio = self.seg_q.get(timeout=0.5)
            except queue.Empty:
                if self.want and self.engine is None:  # сменили режим или ввели ключ
                    self._ensure_engine()
                continue
            log(f"Фраза {len(audio) / SR:.1f} с")
            # если фраз накопилось много — склеиваем, чтобы не отставать
            while self.seg_q.qsize() > 1 and len(audio) < SR * 20:
                audio = np.concatenate([audio, self.seg_q.get()])
            if self.want and not self._ensure_engine():
                continue
            eng = self.engine
            if not eng:
                continue
            try:
                t0 = time.time()
                en = eng.stt(audio)
                log(f"EN: {en!r}")
                if en.lower().strip() in HALLUCINATIONS:
                    continue
                self.ui_q.put(("en", en))
                ru = eng.translate(en, self.history[-3:])
                self.history.append((en, ru))
                self.ui_q.put(("ru", ru, en, time.time() - t0))
                if self.log:
                    ts = datetime.datetime.now().strftime("%H:%M:%S")
                    self.log.write(f"[{ts}] EN: {en}\n[{ts}] RU: {ru}\n\n")
                    self.log.flush()
            except Exception as e:
                log_exc("Ошибка распознавания/перевода")
                self.status(friendly_error(e))


# ---------------------------------------------------------------- оверлей
class Overlay:
    def __init__(self, cfg, worker, ui_q):
        import tkinter as tk
        self.tk = tk
        self.cfg, self.worker, self.ui_q = cfg, worker, ui_q
        u = cfg["ui"]
        r = self.root = tk.Tk()
        r.title("Субтитры EN→RU")
        r.overrideredirect(True)
        r.attributes("-topmost", True)
        r.attributes("-alpha", u["opacity"])
        r.configure(bg="#0b0c0e")
        sw, sh = r.winfo_screenwidth(), r.winfo_screenheight()
        w = min(u["width"], sw - 40)
        r.geometry(f"{w}x10+{(sw - w) // 2}+{sh - 260}")

        pad = dict(bg="#0b0c0e", anchor="w", justify="left")
        self.prev = tk.Label(r, fg="#7d858c", **pad)
        self.cur = tk.Label(r, fg="#ffffff", **pad)
        self.en = tk.Label(r, fg="#9aa3ab", **pad)
        self.bar = tk.Frame(r, bg="#0b0c0e")
        self.st = tk.Label(self.bar, fg="#e8251a", bg="#0b0c0e", anchor="w", font=("Segoe UI", 10))
        self.au = tk.Label(self.bar, fg="#9aa3ab", bg="#0b0c0e", anchor="e", font=("Segoe UI", 10),
                           text="Звук: подключаюсь…")
        self.st.pack(side="left", fill="x", expand=True)
        self.au.pack(side="right")
        self.dev, self.last_level = "", 0.0
        for wdg in (self.prev, self.cur, self.en):
            wdg.pack(fill="x", padx=18)
        self.bar.pack(fill="x", padx=18)
        self.st_ref = self.bar
        self.cur.configure(text="Жду английскую речь…")
        self.apply_fonts()

        for wdg in (r, self.prev, self.cur, self.en, self.st, self.au, self.bar):
            wdg.bind("<ButtonPress-1>", self.start_drag)
            wdg.bind("<B1-Motion>", self.drag)
            wdg.bind("<Button-3>", self.menu)
        r.bind("<plus>", lambda e: self.font(+2))
        r.bind("<equal>", lambda e: self.font(+2))
        r.bind("<minus>", lambda e: self.font(-2))
        r.after(100, self.poll)
        if engine_key(cfg) == "openai" and not cfg["openai"]["api_key"]:
            r.after(600, self.ask_key)

    def apply_fonts(self):
        u = self.cfg["ui"]
        fs = u["font_size"]
        w = self.root.winfo_width() if self.root.winfo_width() > 50 else u["width"]
        self.prev.configure(font=("Segoe UI Semibold", int(fs * 0.75)), wraplength=w - 40)
        self.cur.configure(font=("Segoe UI Semibold", fs), wraplength=w - 40)
        self.en.configure(font=("Segoe UI", max(10, int(fs * 0.5))), wraplength=w - 40)
        if u["show_original"]:
            self.en.pack(fill="x", padx=18, before=self.bar)
        else:
            self.en.pack_forget()
        self.root.after(10, self.fit)

    def fit(self):
        r = self.root
        r.update_idletasks()
        h = sum(wd.winfo_reqheight() for wd in (self.prev, self.cur, self.en, self.bar)
                if wd.winfo_manager()) + 16
        old_h = r.winfo_height()
        bottom = r.winfo_y() + (old_h if old_h > 20 else h)  # нижний край остаётся на месте
        y = max(0, min(bottom, r.winfo_screenheight() - 40) - h)
        r.geometry(f"{r.winfo_width()}x{h}+{r.winfo_x()}+{y}")

    def font(self, d):
        self.cfg["ui"]["font_size"] = max(14, min(72, self.cfg["ui"]["font_size"] + d))
        self.apply_fonts()
        save_cfg(self.cfg)

    def width(self, d):
        u = self.cfg["ui"]
        u["width"] = max(500, min(self.root.winfo_screenwidth(), u["width"] + d))
        r = self.root
        r.geometry(f"{u['width']}x{r.winfo_height()}+{r.winfo_x()}+{r.winfo_y()}")
        self.apply_fonts()
        save_cfg(self.cfg)

    def start_drag(self, e):
        self.root.focus_force()  # чтобы работали клавиши + и −
        self._dx, self._dy = e.x_root - self.root.winfo_x(), e.y_root - self.root.winfo_y()

    def drag(self, e):
        self.root.geometry(f"+{e.x_root - self._dx}+{e.y_root - self._dy}")

    def set_mode(self, key):
        if key == "local":
            self.cfg["mode"] = "local"
        else:
            self.cfg["mode"] = "cloud"
            self.cfg["cloud_provider"] = key
        save_cfg(self.cfg)
        self.worker.switch(key)
        self.st.configure(text=f"Переключаю: {ENGINES[key].name}…")

    def ask_key(self):
        from tkinter import simpledialog
        self.root.attributes("-topmost", False)
        key = simpledialog.askstring("Ключ OpenAI", "Вставьте API-ключ OpenAI (начинается с sk-):",
                                     parent=self.root, initialvalue=self.cfg["openai"]["api_key"])
        self.root.attributes("-topmost", True)
        if key is None:
            return
        self.cfg["openai"]["api_key"] = key.strip()
        save_cfg(self.cfg)
        self.set_mode("openai")

    def toggle_orig(self):
        self.cfg["ui"]["show_original"] = not self.cfg["ui"]["show_original"]
        save_cfg(self.cfg)
        self.apply_fonts()

    def menu(self, e):
        tk = self.tk
        m = tk.Menu(self.root, tearoff=0)
        cur = engine_key(self.cfg)
        for key, cls in ENGINES.items():
            m.add_command(label=("● " if key == cur else "   ") + cls.name,
                          command=lambda k=key: self.set_mode(k))
        m.add_separator()
        m.add_command(label=("✓ " if self.cfg["ui"]["show_original"] else "   ") + "Показывать оригинал",
                      command=self.toggle_orig)
        m.add_command(label="Шрифт крупнее  (+)", command=lambda: self.font(+2))
        m.add_command(label="Шрифт мельче  (−)", command=lambda: self.font(-2))
        m.add_command(label="Шире", command=lambda: self.width(+100))
        m.add_command(label="Уже", command=lambda: self.width(-100))
        m.add_command(label="Открыть папку стенограмм",
                      command=lambda: os.startfile(os.path.join(BASE, "transcripts"))
                      if hasattr(os, "startfile") else None)
        m.add_command(label="Ввести ключ OpenAI…", command=self.ask_key)
        m.add_command(label="Открыть журнал (subtitles.log)",
                      command=lambda: os.startfile(LOG_PATH) if hasattr(os, "startfile") and os.path.exists(LOG_PATH) else None)
        m.add_separator()
        m.add_command(label="Выход", command=self.root.destroy)
        m.tk_popup(e.x_root, e.y_root)

    def poll(self):
        changed = False
        try:
            while True:
                msg = self.ui_q.get_nowait()
                if msg[0] == "status":
                    self.st.configure(text=msg[1])
                elif msg[0] == "audio":
                    if msg[2]:  # подключились к устройству
                        self.dev = msg[1]
                        self.last_level_t = time.time()
                        self.show_level(0.0)
                    else:  # ошибка звука
                        self.dev = ""
                        self.au.configure(text=f"Звук: {msg[1]}", fg="#e8251a")
                elif msg[0] == "level":
                    self.last_level_t = time.time()
                    self.show_level(msg[1])
                    continue
                elif msg[0] == "en":
                    self.en.configure(text=msg[1])
                elif msg[0] == "ru":
                    self.prev.configure(text=self.cur.cget("text") if self.cur.cget("text") != "Жду английскую речь…" else "")
                    self.cur.configure(text=msg[1])
                    self.en.configure(text=msg[2])
                    self.st.configure(text=f"{ENGINES[engine_key(self.cfg)].name} · {msg[3]:.1f} с")
                changed = True
        except queue.Empty:
            pass
        if changed:
            self.fit()
        self.root.after(80, self.poll)

    def show_level(self, v):
        steps = [0.002, 0.006, 0.015, 0.04, 0.1]
        n = sum(v > t for t in steps)
        bars = "▮" * n + "▯" * (5 - n)
        name = self.dev if len(self.dev) <= 28 else self.dev[:27] + "…"
        self.au.configure(text=f"Звук: {name}  {bars}" if name else f"Звук: {bars}",
                          fg="#9aa3ab" if n else "#5b646c")

    def watchdog(self):
        if self.dev and time.time() - getattr(self, "last_level_t", 0) > 3:
            self.au.configure(text=f"Звук: {self.dev[:28]} — не приходит", fg="#e8251a")
        self.root.after(1000, self.watchdog)

    def run(self):
        self.root.after(1000, self.watchdog)
        self.root.mainloop()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--file", help="WAV-файл вместо системного звука (для проверки)")
    args = ap.parse_args()

    cfg = load_cfg()
    if not os.path.exists(CFG_PATH):
        save_cfg(cfg)
    seg_q, ui_q = queue.Queue(), queue.Queue()
    worker = Worker(cfg, seg_q, ui_q)
    log(f"=== Запуск. Папка настроек: {BASE}")
    audio_status = lambda t, ready=False: (log("ЗВУК " + t), ui_q.put(("audio", t, ready)))
    level = lambda v: ui_q.put(("level", v))
    cap = (FileCapture(args.file, cfg, seg_q, audio_status, level) if args.file
           else LoopbackCapture(cfg, seg_q, audio_status, level))
    ui = Overlay(cfg, worker, ui_q)
    worker.start()
    cap.start()
    ui.run()


if __name__ == "__main__":
    try:
        main()
    except Exception:
        import traceback
        with open(os.path.join(BASE, "error.log"), "w", encoding="utf-8") as f:
            traceback.print_exc(file=f)
        raise
