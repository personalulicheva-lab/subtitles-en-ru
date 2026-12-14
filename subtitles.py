# -*- coding: utf-8 -*-
"""
Синхронные субтитры EN -> RU для Windows.

Слушает системный звук (всё, что слышно в наушниках/колонках) через WASAPI loopback,
поэтому работает с любой программой звонка: Zoom, Teams, Телемост, Meet, YouTube и т. д.
Показывает русский перевод полоской поверх всех окон.

Режимы (правая кнопка мыши по субтитрам):
  - OpenAI синхронно (по умолчанию): gpt-realtime-translate, перевод идёт, пока человек говорит.
  - OpenAI по фразам: распознавание + перевод каждой фразы. Дешевле, но с задержкой.
  - Яндекс: SpeechKit + Translate (нужны ключ и folder_id в config.json).
  - Локально (офлайн): faster-whisper + Argos (только в версии через run.bat).

Проверка без звонка:  python subtitles.py --file speech.wav
"""
import argparse
import base64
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

# ================================================================ папки, журнал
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


if not _writable(BASE):  # exe лежит в C:\ или Program Files — пишем в профиль пользователя
    BASE = os.path.join(os.environ.get("APPDATA") or os.path.expanduser("~"), "SubtitlesEN-RU")
    os.makedirs(BASE, exist_ok=True)
CFG_PATH = os.path.join(BASE, "config.json")
LOG_PATH = os.path.join(BASE, "subtitles.log")
_log_lock = threading.Lock()


def log(msg):
    try:
        with _log_lock, open(LOG_PATH, "a", encoding="utf-8") as f:
            f.write(f"{datetime.datetime.now():%Y-%m-%d %H:%M:%S} {msg}\n")
    except Exception:
        pass


def log_exc(prefix):
    import traceback
    log(prefix + "\n" + traceback.format_exc())


if sys.stderr is None or sys.stdout is None:  # .exe без консоли: печать — в журнал
    try:
        _logf = open(LOG_PATH, "a", encoding="utf-8", buffering=1)
        sys.stdout = sys.stdout or _logf
        sys.stderr = sys.stderr or _logf
    except Exception:
        pass

SR = 16000  # частота для распознавания по фразам
RT_SR = 24000  # частота для потокового перевода

# ================================================================ настройки
DEFAULT_CFG = {
    "engine": "realtime",  # realtime | openai | yandex | local
    "openai": {
        "api_key": "",
        "base_url": "https://api.openai.com/v1",
        "realtime_model": "gpt-realtime-translate",
        "stt_model": "auto",
        "translate_model": "auto",
    },
    "yandex": {"api_key": "", "folder_id": ""},
    "local": {"whisper_model": "small.en", "device": "auto"},
    "glossary": {"roadmap": "дорожная карта"},
    "ui": {"font_size": 26, "show_original": False, "speakers": True, "opacity": 0.97,
           "width": 1000, "height": 190, "x": None, "y": None},
    "audio": {"pause_ms": 700, "max_segment_sec": 12, "min_rms": 0.004},
    "save_transcript": True,
}
ENGINE_NAMES = {
    "realtime": "OpenAI — синхронно",
    "openai": "OpenAI — по фразам (дешевле)",
    "yandex": "Яндекс",
    "local": "Локально (офлайн)",
}
CFG_PROBLEM = ""


def deep_merge(base, extra):
    out = dict(base)
    for k, v in (extra or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = v
    return out


def load_cfg():
    global CFG_PROBLEM
    raw = {}
    if os.path.exists(CFG_PATH):
        try:
            # utf-8-sig: Блокнот иногда добавляет невидимую метку кодировки в начало файла
            with open(CFG_PATH, "r", encoding="utf-8-sig") as f:
                raw = json.load(f)
        except Exception:
            log_exc("config.json не читается")
            try:
                os.replace(CFG_PATH, CFG_PATH + ".broken.txt")
            except Exception:
                pass
            CFG_PROBLEM = "config.json был испорчен — настройки сброшены"
            raw = {}
    cfg = deep_merge(DEFAULT_CFG, raw)
    # перенос настроек старых версий
    if "engine" not in raw and "mode" in raw:
        old = "local" if raw.get("mode") == "local" else raw.get("cloud_provider", "openai")
        cfg["engine"] = "realtime" if old == "openai" else old
        cfg["ui"] = dict(DEFAULT_CFG["ui"])  # старые размеры не подходят новому окну
        cfg["audio"] = dict(DEFAULT_CFG["audio"])
    for k in ("mode", "cloud_provider"):
        cfg.pop(k, None)
    if cfg["engine"] not in ENGINE_NAMES:
        cfg["engine"] = "realtime"
    o = cfg["openai"]
    if o.get("translate_model") in ("gpt-4o-mini", "", None):  # выключается 14.01.2027
        o["translate_model"] = "auto"
    if o.get("stt_model") in ("gpt-4o-mini-transcribe", "", None):
        o["stt_model"] = "auto"
    o["api_key"] = (o.get("api_key") or "").strip()
    return cfg


def save_cfg(cfg):
    try:
        with open(CFG_PATH, "w", encoding="utf-8") as f:
            json.dump(cfg, f, ensure_ascii=False, indent=2)
    except Exception:
        log_exc("Не удалось сохранить config.json")


def key_problem(cfg):
    k = cfg["openai"]["api_key"]
    if not k:
        return "ключ OpenAI не задан — правая кнопка мыши → «Ввести ключ OpenAI…»"
    if k.startswith("sk-ant-"):
        return "это ключ Claude, а нужен ключ OpenAI — правая кнопка → «Ввести ключ OpenAI…»"
    return ""


# ================================================================ звук: утилиты
def resample(x, src_rate, dst_rate):
    x = np.asarray(x, np.float32)
    if src_rate == dst_rate or len(x) == 0:
        return x
    if src_rate % dst_rate == 0:  # 48000 -> 16000/24000: среднее по k отсчётам (простой фильтр)
        k = src_rate // dst_rate
        m = len(x) // k * k
        return x[:m].reshape(-1, k).mean(axis=1)
    n = int(round(len(x) * dst_rate / src_rate))
    if n <= 0:
        return np.zeros(0, np.float32)
    t_src = np.linspace(0, 1, len(x), endpoint=False)
    t_dst = np.linspace(0, 1, n, endpoint=False)
    return np.interp(t_dst, t_src, x).astype(np.float32)


def to_pcm16(x):
    return (np.clip(x, -1, 1) * 32767).astype("<i2").tobytes()


def to_wav_bytes(audio16k):
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes(to_pcm16(audio16k))
    return buf.getvalue()


# ================================================================ кто говорит (примерно)
def _mel_filterbank(n_fft=512, sr=SR, n_mels=26, fmin=80, fmax=7600):
    def hz2mel(f):
        return 2595 * np.log10(1 + f / 700)

    def mel2hz(m):
        return 700 * (10 ** (m / 2595) - 1)

    mels = np.linspace(hz2mel(fmin), hz2mel(fmax), n_mels + 2)
    bins = np.floor((n_fft + 1) * mel2hz(mels) / sr).astype(int)
    fb = np.zeros((n_mels, n_fft // 2 + 1), np.float32)
    for i in range(1, n_mels + 1):
        a, b, c = bins[i - 1], bins[i], bins[i + 1]
        for k in range(a, b):
            fb[i - 1, k] = (k - a) / max(1, b - a)
        for k in range(b, c):
            fb[i - 1, k] = (c - k) / max(1, c - b)
    return fb


_FB = _mel_filterbank()
_DCT = np.cos(np.pi / 26 * (np.arange(26)[None, :] + 0.5) * np.arange(1, 14)[:, None])  # c1..c13


def voice_print(x):
    """Отпечаток голоса: средние кепстральные коэффициенты + высота голоса. None — мало звука."""
    n, hop = 400, 160
    if len(x) < SR * 0.6:
        return None
    frames = np.lib.stride_tricks.sliding_window_view(x, n)[::hop]
    energy = (frames ** 2).mean(axis=1)
    voiced = frames[energy > max(energy.max() * 0.1, 1e-6)]
    if len(voiced) < 30:
        return None
    win = voiced * np.hanning(n)
    spec = np.abs(np.fft.rfft(win, 512)) ** 2
    logmel = np.log(spec @ _FB.T + 1e-8)
    logmel -= logmel.mean(axis=1, keepdims=True)  # убираем громкость
    cep = logmel @ _DCT.T
    pitches = []  # высота голоса по автокорреляции (70–350 Гц)
    lo, hi = SR // 350, SR // 70
    for f in voiced[::4]:
        f = f - f.mean()
        ac = np.correlate(f, f, "full")[n - 1:]
        if ac[0] <= 0:
            continue
        k = lo + int(np.argmax(ac[lo:hi]))
        if ac[k] / ac[0] > 0.3:
            pitches.append(SR / k)
    pitch = float(np.median(pitches)) if len(pitches) >= 5 else 0.0
    return np.concatenate([cep.mean(axis=0), [pitch]])


class SpeakerTracker:
    """Раскладывает фразы по голосам: «Собеседник 1», «Собеседник 2»… (до 4)."""

    MAX = 4
    NEW_SPEAKER = 6.5  # насколько голос должен отличаться, чтобы считать его новым (по замерам)

    def __init__(self):
        self.lock = threading.Lock()
        self.centroids = []  # [вектор, число наблюдений]
        self.timeline = []  # (время начала, номер)
        self.starts = []  # начала всех фраз

    def reset(self):
        with self.lock:
            self.centroids, self.timeline = [], []

    def mark_start(self, t):
        """Начало любой фразы — по нему меряем, насколько перевод отстаёт от речи."""
        with self.lock:
            if not self.starts or t - self.starts[-1] > 0.3:
                self.starts.append(t)
                self.starts = self.starts[-200:]

    def last_start_before(self, t):
        with self.lock:
            prev = None
            for s in self.starts:
                if s <= t:
                    prev = s
                else:
                    break
            return prev

    @staticmethod
    def _dist(a, b):
        ca, cb = a[:-1], b[:-1]
        d = float(np.linalg.norm(ca - cb)) / (np.sqrt(len(ca)) + 1e-9)
        pa, pb = a[-1], b[-1]
        if pa > 0 and pb > 0:
            d += 1.6 * abs(np.log(pa / pb))  # разница высоты голоса
        return d

    def classify(self, audio16k, t_start=None, update=True):
        vp = voice_print(audio16k)
        with self.lock:
            if vp is None:
                spk = self.timeline[-1][1] if self.timeline else 1
            else:
                best, bd = None, 9e9
                for i, (c, _) in enumerate(self.centroids):
                    d = self._dist(vp, c)
                    if d < bd:
                        best, bd = i, d
                # проба (первые ~1,2 с фразы) шумнее: нового собеседника по ней заводим только
                # при явном отличии (например, женский голос после мужского), иначе ждём всю фразу
                thr = self.NEW_SPEAKER * (1.0 if update else 1.45)
                if not update and best is not None and self.NEW_SPEAKER < bd <= thr:
                    return None
                if best is None or (bd > thr and len(self.centroids) < self.MAX):
                    self.centroids.append([vp.copy(), 1])
                    best = len(self.centroids) - 1
                elif update:
                    c, cnt = self.centroids[best]
                    w = 1.0 / min(cnt + 1, 20)
                    c[:-1] = (1 - w) * c[:-1] + w * vp[:-1]
                    if vp[-1] > 0:
                        c[-1] = vp[-1] if c[-1] <= 0 else (1 - w) * c[-1] + w * vp[-1]
                    self.centroids[best][1] = cnt + 1
                spk = best + 1
            if t_start is not None and (not self.timeline or self.timeline[-1][1] != spk):
                self.timeline.append((t_start, spk))
                self.timeline = self.timeline[-200:]
            return spk

    def change_after(self, t_from, t_to):
        """Последняя смена собеседника в промежутке (t_from, t_to], или None."""
        with self.lock:
            ch = [(ts, s) for ts, s in self.timeline if t_from < ts <= t_to]
            return ch[-1][1] if ch else None

    def speaker_at(self, t):
        with self.lock:
            spk = None
            for ts, s in self.timeline:
                if ts <= t:
                    spk = s
                else:
                    break
            return spk


# ================================================================ нарезка речи
class Segmenter:
    """Режет поток на фразы по паузам. Через ~1,2 с речи отдаёт «пробу» для определения голоса."""

    def __init__(self, rate, on_segment, on_probe=None, pause_ms=700, max_sec=12.0, min_rms=0.004):
        self.rate = rate
        self.on_segment = on_segment
        self.on_probe = on_probe
        self.frame = int(rate * 0.03)
        self.pause_frames = max(1, int(pause_ms / 30))
        self.soft_frames = int(min(max_sec, 6) / 0.03)  # после 6 с режем на первой короткой паузе
        self.max_frames = int(max_sec / 0.03)
        self.probe_frames = int(1.2 / 0.03)
        self.min_rms = min_rms
        self.noise = min_rms
        self.pre, self.buf = [], []
        self.speech_frames = self.silent_run = 0
        self.probed = False
        self.t_start = 0.0
        self.rest = np.zeros(0, np.float32)

    def feed(self, x):
        x = np.concatenate([self.rest, x])
        n = len(x) // self.frame
        for i in range(n):
            self._frame(x[i * self.frame:(i + 1) * self.frame])
        self.rest = x[n * self.frame:]

    def _frame(self, f):
        rms = float(np.sqrt(np.mean(f * f)) + 1e-9)
        voiced = rms > max(self.min_rms, self.noise * 3.0)
        if not voiced:
            self.noise = 0.95 * self.noise + 0.05 * rms
        if not self.buf:
            if voiced:
                self.buf = self.pre + [f]
                self.speech_frames, self.silent_run, self.probed = 1, 0, False
                self.t_start = time.time() - len(self.buf) * 0.03
            else:
                self.pre = (self.pre + [f])[-10:]
            return
        self.buf.append(f)
        if voiced:
            self.speech_frames += 1
            self.silent_run = 0
        else:
            self.silent_run += 1
        if self.on_probe and not self.probed and self.speech_frames >= self.probe_frames:
            self.probed = True
            self.on_probe(resample(np.concatenate(self.buf), self.rate, SR), self.t_start)
        long_enough = len(self.buf) >= self.soft_frames and self.silent_run >= 5  # пауза 150 мс
        if self.silent_run >= self.pause_frames or long_enough or len(self.buf) >= self.max_frames:
            self.flush()

    def flush(self):
        if self.buf and self.speech_frames >= 13:  # меньше ~0,4 с речи — шум
            self.on_segment(resample(np.concatenate(self.buf), self.rate, SR), self.t_start)
        self.buf, self.pre = [], []
        self.speech_frames = self.silent_run = 0

    def idle(self):
        if self.buf:
            self.flush()


class AudioRouter:
    """Раздаёт звук: нарезке на фразы (голоса, режим «по фразам») и потоковому переводу."""

    def __init__(self, cfg, seg_q, tracker):
        self.cfg, self.seg_q, self.tracker = cfg, seg_q, tracker
        self.seg, self.rate = None, None
        self.rt = None  # RealtimeSession, когда включён синхронный режим
        self.by_phrase = False

    def audio(self, x, rate):
        if rate != self.rate:
            a = self.cfg["audio"]
            self.rate = rate
            self.seg = Segmenter(rate, self._segment, self._probe, a["pause_ms"],
                                 a["max_segment_sec"], a["min_rms"])
        self.seg.feed(x)
        rt = self.rt
        if rt:
            rt.feed(x, rate)

    def idle(self):
        if self.seg:
            self.seg.idle()

    def _probe(self, audio, t_start):
        self.tracker.mark_start(t_start)
        if self.cfg["ui"]["speakers"]:
            self.tracker.classify(audio, t_start, update=False)

    def _segment(self, audio, t_start):
        self.tracker.mark_start(t_start)
        spk = self.tracker.classify(audio, t_start) if self.cfg["ui"]["speakers"] else None
        if self.by_phrase:
            self.seg_q.put((audio, spk))


# ================================================================ захват системного звука
class LoopbackCapture(threading.Thread):
    def __init__(self, router, status, level):
        super().__init__(daemon=True)
        self.router, self.status, self.level = router, status, level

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

    def run(self):
        try:
            import pyaudiowpatch as pyaudio
        except Exception:
            log_exc("Не загрузился модуль звука PyAudioWPatch")
            self.status("модуль звука не загрузился — см. журнал", False)
            return
        prev_name = None
        while True:
            # После 5 с без звука переподключаемся: так подхватывается новое устройство
            # по умолчанию (надели наушники, Bluetooth перешёл в режим гарнитуры и т. п.).
            p = pyaudio.PyAudio()
            stream = None
            try:
                dev = self._default_loopback(pyaudio, p)
                ch = int(dev["maxInputChannels"])
                rate = int(dev["defaultSampleRate"])
                raw_q = queue.Queue()

                def cb(data, frames, info, flags, q=raw_q):
                    q.put(data)
                    return (None, pyaudio.paContinue)

                stream = p.open(format=pyaudio.paFloat32, channels=ch, rate=rate, input=True,
                                input_device_index=dev["index"],
                                frames_per_buffer=int(rate * 0.03), stream_callback=cb)
                stream.start_stream()
                if dev["name"] != prev_name:
                    log(f"Захват звука: {dev['name']}, {rate} Гц, каналов {ch}")
                    self.status(dev["name"].replace(" [Loopback]", ""), True)
                    prev_name = dev["name"]
                last_data = last_lvl = time.time()
                peak = 0.0
                while True:
                    try:
                        data = raw_q.get(timeout=0.3)
                        x = np.frombuffer(data, np.float32).reshape(-1, ch).mean(axis=1)
                        if len(x):
                            peak = max(peak, float(np.sqrt(np.mean(x * x))))
                            last_data = time.time()
                            self.router.audio(x, rate)
                    except queue.Empty:
                        self.router.idle()
                    if time.time() - last_lvl > 0.25:
                        self.level(peak)
                        peak, last_lvl = 0.0, time.time()
                    if time.time() - last_data > 5:
                        self.router.idle()
                        break
            except Exception as e:
                log_exc("Ошибка захвата звука")
                self.status(f"ошибка звука: {str(e)[:70]} — повтор через 3 с", False)
                prev_name = None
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
    """Проигрывает WAV-файл как будто он звучит в звонке — для проверки."""

    def __init__(self, path, router, status, level):
        super().__init__(daemon=True)
        self.path, self.router, self.status, self.level = path, router, status, level

    def run(self):
        with wave.open(self.path, "rb") as w:
            rate, ch, sw = w.getframerate(), w.getnchannels(), w.getsampwidth()
            raw = w.readframes(w.getnframes())
        if sw == 1:
            x = (np.frombuffer(raw, np.uint8).astype(np.float32) - 128) / 128
        else:
            dtype = {2: np.int16, 4: np.int32}[sw]
            x = np.frombuffer(raw, dtype).astype(np.float32) / float(np.iinfo(dtype).max)
        x = x.reshape(-1, ch).mean(axis=1)
        self.status(f"файл {os.path.basename(self.path)}", True)
        step = int(rate * 0.1)
        for i in range(0, len(x), step):
            chunk = x[i:i + step]
            if len(chunk):
                self.level(float(np.sqrt(np.mean(chunk * chunk))))
                self.router.audio(chunk, rate)
            time.sleep(0.1)
        for _ in range(20):  # хвост тишины
            self.router.audio(np.zeros(step, np.float32), rate)
            time.sleep(0.1)
        self.router.idle()


# ================================================================ ошибки сервисов
def server_message(e):
    try:
        return e.response.json()["error"]["message"][:160]
    except Exception:
        return ""


def http_code(e):
    return getattr(getattr(e, "response", None), "status_code", None) or getattr(e, "status_code", None)


def friendly_error(e):
    code = http_code(e)
    if code == 401:
        return "неверный ключ OpenAI — правая кнопка мыши → «Ввести ключ OpenAI…»"
    if code == 403:
        return "сервис отказал в доступе (часто: недоступен из вашего региона)"
    if code == 429:
        if "quota" in (server_message(e) + str(e)).lower():
            return "на счёте OpenAI закончились деньги — пополните в Billing"
        return "слишком много запросов — подождите немного"
    name = e.__class__.__name__
    if name in ("ConnectionError", "Timeout", "ConnectTimeout", "ReadTimeout", "ConnectionRefusedError",
                "WebSocketConnectionClosedException", "WebSocketAddressException", "gaierror"):
        return "нет связи с сервисом — проверьте интернет"
    if isinstance(e, RuntimeError):
        return str(e)
    msg = server_message(e)
    return f"ошибка {code}: {msg}" if code and msg else f"ошибка: {str(e)[:120]}"


MODEL_ERR = ("model_not_found", "does not exist", "deprecated", "no longer available",
             "do not have access", "does not have access", "invalid model", "unknown model")


def is_model_error(text):
    t = text.lower()
    return any(k in t for k in MODEL_ERR)


# ================================================================ синхронный перевод (поток)
class RealtimeSession(threading.Thread):
    """gpt-realtime-translate: звук уходит потоком, перевод приходит кусочками, пока человек говорит."""

    def __init__(self, cfg, ui_q, status):
        super().__init__(daemon=True)
        self.cfg, self.ui_q, self.status = cfg, ui_q, status
        self.lock = threading.Lock()
        self.buf = []
        self.last_audio = 0.0
        self.stopped = threading.Event()
        self.ws = None
        o = cfg["openai"]
        base = o["base_url"].rstrip("/")
        if base.startswith("https://"):
            base = "wss://" + base[len("https://"):]
        elif base.startswith("http://"):
            base = "ws://" + base[len("http://"):]
        self.url = f"{base}/realtime/translations?model={o['realtime_model']}"

    def feed(self, x, rate):
        x24 = resample(x, rate, RT_SR)
        with self.lock:
            self.buf.append(x24)
            self.last_audio = time.time()

    def stop(self):
        self.stopped.set()
        ws = self.ws
        if ws:
            try:
                ws.send(json.dumps({"type": "session.close"}))
            except Exception:
                pass
            try:
                ws.close()
            except Exception:
                pass

    def _sender(self, ws):
        """Каждые 100 мс отправляет накопленный звук; в паузах до 3 с шлёт тишину (так просит API)."""
        last = time.time()
        while not self.stopped.is_set() and self.ws is ws:
            time.sleep(0.1)
            now = time.time()
            with self.lock:
                chunks, self.buf = self.buf, []
                recent = now - self.last_audio < 3
            if chunks:
                pcm = np.concatenate(chunks)
            elif recent:
                pcm = np.zeros(int(RT_SR * min(now - last, 0.5)), np.float32)
            else:
                last = now
                continue  # долгая тишина — не тратим деньги
            last = now
            try:
                ws.send(json.dumps({"type": "session.input_audio_buffer.append",
                                    "audio": base64.b64encode(to_pcm16(pcm)).decode("ascii")}))
            except Exception:
                return

    def run(self):
        import websocket
        backoff = 2
        while not self.stopped.is_set():
            kp = key_problem(self.cfg)
            if kp:
                self.status(kp, True)
                self.ui_q.put(("need_key",))
                return
            ws = None
            try:
                self.status("подключаюсь к OpenAI…")
                ws = websocket.create_connection(
                    self.url, timeout=15,
                    header=[f"Authorization: Bearer {self.cfg['openai']['api_key']}"])
                ws.send(json.dumps({"type": "session.update",
                                    "session": {"audio": {"output": {"language": "ru"}}}}))
                ws.settimeout(1.0)
                self.ws = ws
                threading.Thread(target=self._sender, args=(ws,), daemon=True).start()
                log(f"Синхронный перевод: подключено ({self.url})")
                self.status("синхронный перевод")
                backoff = 2
                while not self.stopped.is_set():
                    try:
                        raw = ws.recv()
                    except websocket.WebSocketTimeoutException:
                        continue
                    if not raw:
                        raise ConnectionError("соединение закрыто сервером")
                    ev = json.loads(raw)
                    t = ev.get("type", "")
                    if t == "session.output_transcript.delta":
                        self.ui_q.put(("ru_delta", ev.get("delta", ""), time.time()))
                    elif t == "session.input_transcript.delta":
                        self.ui_q.put(("en_delta", ev.get("delta", ""), time.time()))
                    elif t == "error":
                        err = ev.get("error") or {}
                        code, msg = str(err.get("code", "")), str(err.get("message", ""))
                        log(f"Ошибка сервиса: {code} {msg}")
                        if "api_key" in code or "auth" in code.lower():
                            self.status("неверный ключ OpenAI", True)
                            self.ui_q.put(("need_key",))
                            self.stopped.set()
                        elif "quota" in (code + msg).lower():
                            self.status("на счёте OpenAI закончились деньги — пополните в Billing", True)
                        else:
                            self.status(f"OpenAI: {msg[:110] or code}", True)
                    elif t == "session.closed":
                        raise ConnectionError("сессия закрыта")
            except Exception as e:
                if self.stopped.is_set():
                    break
                code = http_code(e)
                log_exc("Синхронный перевод: ошибка")
                if code == 401:
                    self.status(friendly_error(e), True)
                    self.ui_q.put(("need_key",))
                    return
                self.status(f"{friendly_error(e)} — переподключение через {backoff} с", True)
                time.sleep(backoff)
                backoff = min(backoff * 2, 30)
            finally:
                self.ws = None
                if ws:
                    try:
                        ws.close()
                    except Exception:
                        pass
        log("Синхронный перевод: остановлен")


# ================================================================ режимы «по фразам»
HALLUCINATIONS = {"", "you", "thank you.", "thanks for watching!", "thank you for watching.", ".", "bye."}

TRANSLATE_PROMPT = (
    "Ты профессиональный синхронный переводчик с английского на русский. Переводишь живую "
    "разговорную речь (созвоны, видео) для субтитров. Правила: передавай смысл и интонацию, "
    "а не слова; пиши так, как это естественно сказал бы русскоязычный человек в разговоре; "
    "идиомы и сленг переводи по смыслу; сохраняй имена, числа, названия продуктов; фраза может "
    "быть оборвана или распознана с ошибками — опирайся на контекст и восстанавливай очевидный "
    "смысл; не добавляй пояснений и кавычек. Выводи только перевод последней фразы."
)


class LocalEngine:
    name = ENGINE_NAMES["local"]

    def __init__(self, cfg, status):
        status("загружаю Whisper… (первый раз скачивается модель)")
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
        status("загружаю модель перевода… (первый раз скачивается)")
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
        for en, ru in self.glossary.items():
            out = out.replace(en, ru)
        return out


class YandexEngine:
    name = ENGINE_NAMES["yandex"]

    def __init__(self, cfg, status):
        import requests
        y = cfg["yandex"]
        if not y["api_key"] or not y["folder_id"]:
            raise RuntimeError("впишите yandex.api_key и yandex.folder_id в config.json")
        self.rq = requests.Session()
        self.rq.headers["Authorization"] = f"Api-Key {y['api_key']}"
        self.folder = y["folder_id"]
        self.glossary = cfg.get("glossary", {})

    def stt(self, audio):
        r = self.rq.post("https://stt.api.cloud.yandex.net/speech/v1/stt:recognize",
                         params={"lang": "en-US", "format": "lpcm", "sampleRateHertz": SR,
                                 "folderId": self.folder},
                         data=to_pcm16(audio), timeout=20)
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
    name = ENGINE_NAMES["openai"]
    STT_PREF = ["gpt-transcribe", "gpt-4o-mini-transcribe", "gpt-4o-transcribe", "whisper-1"]
    TR_PREF = ["gpt-5.4-mini", "gpt-6-luna", "gpt-5-mini", "gpt-4.1-mini", "gpt-4o-mini"]

    def __init__(self, cfg, status):
        import requests
        kp = key_problem(cfg)
        if kp:
            raise RuntimeError(kp)
        o = cfg["openai"]
        self.rq = requests.Session()
        self.rq.headers["Authorization"] = f"Bearer {o['api_key']}"
        self.base = o["base_url"].rstrip("/")
        self.glossary = cfg.get("glossary", {})
        status("проверяю ключ OpenAI…")
        r = self.rq.get(f"{self.base}/models", timeout=15)
        available = set()
        if r.status_code != 404:  # у сервисов-посредников списка моделей может не быть
            r.raise_for_status()
            try:
                available = {m["id"] for m in r.json().get("data", [])}
            except Exception:
                pass
        self.stt_candidates = self._candidates(o["stt_model"], self.STT_PREF, available)
        self.tr_candidates = self._candidates(o["translate_model"], self.TR_PREF, available)
        self.stt_model, self.tr_model = self.stt_candidates[0], self.tr_candidates[0]
        self.reasoning_ok = True
        log(f"OpenAI по фразам: распознавание {self.stt_model}, перевод {self.tr_model}")

    @staticmethod
    def _candidates(want, pref, available):
        if want and want != "auto":
            return [want] + [m for m in pref if m != want]
        ok = [m for m in pref if m in available]
        return ok + [m for m in pref if m not in ok]

    def stt(self, audio):
        wav = to_wav_bytes(audio)
        while True:
            r = self.rq.post(f"{self.base}/audio/transcriptions",
                             files={"file": ("a.wav", wav, "audio/wav")},
                             data={"model": self.stt_model, "language": "en"}, timeout=30)
            if r.status_code in (400, 403, 404) and is_model_error(r.text) and len(self.stt_candidates) > 1:
                log(f"Модель распознавания {self.stt_model} недоступна: {r.text[:200]}")
                self.stt_candidates = self.stt_candidates[1:]
                self.stt_model = self.stt_candidates[0]
                continue
            r.raise_for_status()
            return r.json().get("text", "").strip()

    def translate(self, text, context):
        sys_msg = TRANSLATE_PROMPT
        if self.glossary:
            sys_msg += "\nГлоссарий (использовать строго):\n" + "\n".join(
                f"{k} = {v}" for k, v in self.glossary.items())
        ctx = "\n".join(f"EN: {e}\nRU: {r}" for e, r in context)
        user = (f"Предыдущие реплики (для контекста, не переводить):\n{ctx}\n\n" if ctx else "") + \
               f"Переведи последнюю фразу:\n{text}"
        r = None
        for _ in range(len(self.tr_candidates) + 2):
            body = {"model": self.tr_model,
                    "messages": [{"role": "system", "content": sys_msg},
                                 {"role": "user", "content": user}]}
            if self.reasoning_ok:
                body["reasoning_effort"] = "none"  # без «размышлений» — быстрее
            r = self.rq.post(f"{self.base}/chat/completions", json=body, timeout=30)
            if r.status_code in (400, 403, 404):
                t = r.text.lower()
                if "reasoning" in t and self.reasoning_ok:
                    self.reasoning_ok = False
                    continue
                if is_model_error(t) and len(self.tr_candidates) > 1:
                    log(f"Модель перевода {self.tr_model} недоступна: {r.text[:200]}")
                    self.tr_candidates = self.tr_candidates[1:]
                    self.tr_model, self.reasoning_ok = self.tr_candidates[0], True
                    continue
            r.raise_for_status()
            return r.json()["choices"][0]["message"]["content"].strip()
        r.raise_for_status()
        raise RuntimeError("не нашлось доступной модели перевода")


PHRASE_ENGINES = {"local": LocalEngine, "yandex": YandexEngine, "openai": OpenAIEngine}


# ================================================================ управление режимами
class Controller(threading.Thread):
    """Запускает выбранный режим и переводит фразы в режимах «по фразам»."""

    def __init__(self, cfg, seg_q, ui_q, router):
        super().__init__(daemon=True)
        self.cfg, self.seg_q, self.ui_q, self.router = cfg, seg_q, ui_q, router
        self.want = cfg["engine"]
        self.active = None
        self.engine = None
        self.rt = None
        self.history = []
        self.retry_at = 0.0
        self.lock = threading.Lock()
        self.restart = False

    def status(self, text, important=False):
        log("СТАТУС " + text)
        self.ui_q.put(("status", text, important))

    def switch(self, key, restart=False):
        with self.lock:
            self.want = key
            self.retry_at = 0.0
            self.restart = self.restart or restart

    def _stop_current(self):
        if self.rt:
            self.router.rt = None
            self.rt.stop()
            self.rt = None
        self.engine = None
        self.router.by_phrase = False
        self.active = None

    def _activate(self, key):
        self._stop_current()
        if key == "realtime":
            kp = key_problem(self.cfg)
            if kp:
                self.status(kp, True)
                self.ui_q.put(("need_key",))
                with self.lock:
                    if self.want == key:
                        self.want = None
                return
            self.rt = RealtimeSession(self.cfg, self.ui_q, self.status)
            self.router.rt = self.rt
            self.rt.start()
            self.active = key
            return
        try:
            self.engine = PHRASE_ENGINES[key](self.cfg, self.status)
            self.router.by_phrase = True
            self.active = key
            self.history = []
            self.status(ENGINE_NAMES[key])
        except Exception as e:
            log_exc(f"Не запустился режим {key}")
            self.status(f"{ENGINE_NAMES[key]}: {friendly_error(e)}", True)
            with self.lock:
                if http_code(e) == 401 or "ключ" in str(e):
                    if self.want == key:
                        self.want = None
                    if key == "openai":
                        self.ui_q.put(("need_key",))
                else:
                    self.retry_at = time.time() + 10

    def run(self):
        while True:
            with self.lock:
                key = self.want
                need = key and (key != self.active or self.restart) and time.time() >= self.retry_at
                self.restart = False if need else self.restart
            if need:
                self._activate(key)
            elif key is None and self.active:
                self._stop_current()
            try:
                audio, spk = self.seg_q.get(timeout=0.3)
            except queue.Empty:
                continue
            eng = self.engine
            if not eng:
                continue
            while not self.seg_q.empty() and len(audio) < SR * 20:  # догоняем, если отстали
                a2, _ = self.seg_q.get()
                audio = np.concatenate([audio, a2])
            try:
                t0 = time.time()
                en = eng.stt(audio)
                log(f"EN: {en!r}")
                if en.lower().strip() in HALLUCINATIONS:
                    continue
                ru = eng.translate(en, self.history[-6:])
                self.history = (self.history + [(en, ru)])[-20:]
                self.ui_q.put(("line", spk, ru, en, time.time() - t0))
            except Exception as e:
                log_exc("Ошибка распознавания/перевода")
                self.status(friendly_error(e), True)
                if http_code(e) == 401:
                    with self.lock:
                        self.want = None
                    self.ui_q.put(("need_key",))


# ================================================================ строки субтитров
class Captions:
    """Собирает строки: в синхронном режиме — из кусочков перевода, в режиме по фразам — целиком."""

    ENDS = (".", "?", "!", "…")

    def __init__(self, cfg, tracker, transcript):
        self.cfg, self.tracker, self.transcript = cfg, tracker, transcript
        self.lines = []  # dict(spk, ru, en)
        self.cur = None
        self.last_delta = 0.0
        self.pending_en = ""
        self.lag = 1.5  # насколько перевод отстаёт от речи; уточняется на ходу
        self.next_spk = None  # сменился говорящий — переключимся на конце предложения
        self.next_spk_t = 0.0
        self.start_spk = None  # с какого собеседника начать следующую строку

    def _spk(self, t):
        if not self.cfg["ui"]["speakers"]:
            return None
        return self.tracker.speaker_at(t - self.lag) or self.tracker.speaker_at(t)

    def _new_line(self, spk, t, fixed=False):
        st = self.tracker.last_start_before(t - 0.3)
        line = {"spk": spk, "ru": "", "en": self.pending_en, "t0": t, "fixed": fixed,
                "os": st if st is not None else t - 2}
        self.pending_en = ""
        return line

    def _spk_line(self, t0):
        """Кому принадлежит строка, начавшаяся в t0: тому, кто последним начал говорить до неё."""
        if not self.cfg["ui"]["speakers"]:
            return None
        st = self.tracker.last_start_before(t0 - 0.3)
        return (self.tracker.speaker_at(st + 0.01) if st is not None else None) or self._spk(t0)

    def _measure_lag(self, t):
        """Первый кусочек после паузы: замеряем задержку от начала фразы до перевода."""
        st = self.tracker.last_start_before(t - 0.2)
        if st is not None and 0.3 < t - st < 6:
            self.lag = 0.7 * self.lag + 0.3 * (t - st)

    def ru_delta(self, text, t):
        if t - self.last_delta > 1.2:
            self._measure_lag(t)
        self._relabel()
        if self.cur and self.cfg["ui"]["speakers"]:
            # смена говорящего засчитывается, только если новый голос зазвучал после начала строки
            spk = self.tracker.change_after(self.cur["os"] + 0.5, t - 0.5)
            if spk is not None and spk != self.cur["spk"] and self.next_spk != spk:
                self.next_spk, self.next_spk_t = spk, t
        if not self.cur:
            first = self.start_spk if self.start_spk is not None else self._spk_line(t)
            self.cur = self._new_line(first, t)
            self.pending_en, self.start_spk, self.next_spk = "", None, None
        # говорящий сменился, а предложение всё не кончается — переносим принудительно через 2,5 с
        if self.next_spk is not None and self.cur["ru"].strip() and t - self.next_spk_t > 2.5:
            nxt = self.next_spk
            self.finish()
            self.cur = self._new_line(nxt, t)
        if not self.cur["ru"]:
            text = text.lstrip()
        self.cur["ru"] += text
        self.last_delta = t
        # говорящий сменился и предложение закончилось — следующая строка уже за новым собеседником
        if self.next_spk is not None and self.cur["ru"].rstrip().endswith(self.ENDS):
            self.start_spk = self.next_spk
            self.finish()
            return
        ru = self.cur["ru"]
        if len(ru) > 120:  # длинный монолог — переносим по концу предложения
            cut = max(ru.rfind(". ", 40), ru.rfind("? ", 40), ru.rfind("! ", 40))
            if cut > 0:
                rest = ru[cut + 2:]
                self.cur["ru"] = ru[:cut + 1]
                spk0 = self.cur["spk"]
                self.finish()
                self.cur = self._new_line(spk0, t, fixed=True)
                self.cur["ru"] = rest

    def _relabel(self):
        """Голос определяется через ~1,2 с после начала фразы — уточняем подпись задним числом."""
        c = self.cur
        if c and not c.get("fixed") and self.cfg["ui"]["speakers"]:
            s0 = self._spk_line(c["t0"])
            if s0 is not None and s0 != c["spk"]:
                c["spk"] = s0
                if self.next_spk == s0:
                    self.next_spk = None

    def en_delta(self, text, t):
        if self.cur and t - self.last_delta < 3:
            self.cur["en"] += text
        else:
            self.pending_en = (self.pending_en + text)[-400:]

    def tick(self, now):
        self._relabel()
        changed = self.settle(now)
        if self.cur and self.cur["ru"].strip() and now - self.last_delta > 1.6:
            self.finish()
            return True
        return changed

    SETTLE = 4.0  # столько секунд после конца строки подпись ещё может уточниться

    def finish(self):
        self.next_spk = None
        if self.cur and self.cur["ru"].strip():
            self.cur["ru"] = self.cur["ru"].strip()
            self.cur["en"] = self.cur["en"].strip()
            self.cur["t_fin"] = time.time()
            self.lines.append(self.cur)
        self.cur = None
        self._trim()

    def _trim(self):
        while len(self.lines) > 30:
            ln = self.lines.pop(0)
            self._write(ln)

    def _write(self, ln):
        if not ln.get("written"):
            ln["written"] = True
            self.transcript.write(ln)

    def settle(self, now, force=False):
        """Уточняет подписи недавних строк и записывает устоявшиеся строки в стенограмму."""
        changed = False
        for ln in self.lines:
            if ln.get("written"):
                continue
            if force or now - ln.get("t_fin", 0) > self.SETTLE:
                self._write(ln)
            elif not ln.get("fixed") and self.cfg["ui"]["speakers"] and "t0" in ln:
                s0 = self._spk_line(ln["t0"])
                if s0 is not None and s0 != ln["spk"]:
                    ln["spk"] = s0
                    changed = True
        return changed

    def add_line(self, spk, ru, en):
        self.finish()
        line = {"spk": spk, "ru": ru.strip(), "en": en.strip(), "fixed": True, "t_fin": 0}
        self.lines.append(line)
        self._write(line)
        self._trim()

    def clear(self):
        self.finish()
        self.settle(0, force=True)
        self.lines, self.cur, self.pending_en = [], None, ""
        self.next_spk = self.start_spk = None

    def visible(self, n):
        out = self.lines[-n:] + ([self.cur] if self.cur and self.cur["ru"].strip() else [])
        return out[-n:]


class Transcript:
    def __init__(self, cfg):
        self.f, self.path = None, None
        if cfg.get("save_transcript"):
            try:
                d = os.path.join(BASE, "transcripts")
                os.makedirs(d, exist_ok=True)
                self.path = os.path.join(d, datetime.datetime.now().strftime("%Y-%m-%d_%H-%M") + ".txt")
            except Exception:
                self.path = None

    def write(self, line):
        if not self.path:
            return
        try:
            if self.f is None:
                self.f = open(self.path, "a", encoding="utf-8")
            ts = datetime.datetime.now().strftime("%H:%M:%S")
            who = f"Собеседник {line['spk']}: " if line.get("spk") else ""
            if line.get("en"):
                self.f.write(f"[{ts}] EN {who}{line['en']}\n")
            self.f.write(f"[{ts}] RU {who}{line['ru']}\n\n")
            self.f.flush()
        except Exception:
            log_exc("Не удалось записать стенограмму")


# ================================================================ окно субтитров
BG = "#121417"
SPK_COLORS = {1: "#5fb3ff", 2: "#ffb547", 3: "#7ddc8a", 4: "#ff7fb0"}


class Overlay:
    def __init__(self, cfg, ctl, ui_q, tracker):
        import tkinter as tk
        import tkinter.font as tkfont
        self.tk, self.tkfont = tk, tkfont
        self.cfg, self.ctl, self.ui_q, self.tracker = cfg, ctl, ui_q, tracker
        self.captions = Captions(cfg, tracker, Transcript(cfg))
        self.dev, self.last_level_t = "", 0.0
        self.status_text, self.status_important = "", False
        self.latency = None
        self._key_win = None

        r = self.root = tk.Tk()
        r.title("Субтитры EN→RU")
        r.report_callback_exception = lambda *a: log("Ошибка в окне:\n" + "".join(
            __import__("traceback").format_exception(*a)))
        r.overrideredirect(True)
        r.attributes("-topmost", True)
        r.attributes("-alpha", max(0.5, min(1.0, cfg["ui"]["opacity"])))
        r.configure(bg=BG)
        self.family = self._pick_family()

        self.bar = tk.Frame(r, bg=BG)
        self.bar.pack(fill="x", side="bottom")
        self.st = tk.Label(self.bar, bg=BG, fg="#7a828a", anchor="w", font=(self.family, 9))
        self.st.pack(side="left", padx=(22, 6), pady=(0, 6), fill="x", expand=True)
        self.grip = tk.Label(self.bar, text="◢", bg=BG, fg="#5b636b", font=(self.family, 12))
        for cur in ("size_nw_se", "bottom_right_corner", "sizing"):  # первый есть только в Windows
            try:
                self.grip.configure(cursor=cur)
                break
            except tk.TclError:
                pass
        self.grip.pack(side="right", padx=(4, 6), pady=(0, 2))
        self.au = tk.Label(self.bar, bg=BG, fg="#7a828a", anchor="e", font=(self.family, 9),
                           text="звук: подключаюсь…")
        self.au.pack(side="right", pady=(0, 6))
        self.text = tk.Text(r, bg=BG, fg="#ffffff", bd=0, highlightthickness=0, wrap="word",
                            padx=22, pady=10, cursor="arrow", takefocus=0)
        self.text.pack(fill="both", expand=True, side="top")

        self._place()
        self.apply_fonts()

        for wdg in (r, self.text, self.st, self.au, self.bar):
            wdg.bind("<ButtonPress-1>", self.start_drag)
            wdg.bind("<B1-Motion>", self.drag)
            wdg.bind("<ButtonRelease-1>", self.end_drag)
            wdg.bind("<Button-3>", self.menu)
            wdg.bind("<Control-MouseWheel>", self.wheel)
            wdg.bind("<Double-Button-1>", lambda e: "break")
            wdg.bind("<Triple-Button-1>", lambda e: "break")
        self.grip.bind("<ButtonPress-1>", self.start_resize)
        self.grip.bind("<B1-Motion>", self.resize)
        self.grip.bind("<ButtonRelease-1>", self.end_drag)
        self.grip.bind("<Button-3>", self.menu)
        r.bind("<Control-plus>", lambda e: self.font(+2))
        r.bind("<Control-equal>", lambda e: self.font(+2))
        r.bind("<Control-minus>", lambda e: self.font(-2))
        self.text.bind("<Configure>", lambda e: self.root.after_idle(self.render))

        r.after(100, self.poll)
        r.after(1000, self.watchdog)
        if cfg["engine"] in ("realtime", "openai") and key_problem(cfg):
            r.after(800, self.ask_key)
        if CFG_PROBLEM:
            self.set_status(CFG_PROBLEM, True)
        else:
            self._show_status()

    # ---------- оформление
    def _pick_family(self):
        fams = set(self.tkfont.families())
        for f in ("Segoe UI", "Inter", "Arial", "DejaVu Sans"):
            if f in fams:
                return f
        return "TkDefaultFont"

    def _place(self):
        u = self.cfg["ui"]
        sw, sh = self.root.winfo_screenwidth(), self.root.winfo_screenheight()
        w = int(max(420, min(u["width"], sw)))
        h = int(max(90, min(u["height"], sh)))
        x = u["x"] if isinstance(u["x"], int) else (sw - w) // 2
        y = u["y"] if isinstance(u["y"], int) else sh - h - 90
        x = max(-w + 80, min(x, sw - 80))  # не даём окну целиком уехать за экран
        y = max(0, min(y, sh - 60))
        self.root.geometry(f"{w}x{h}+{x}+{y}")

    def apply_fonts(self):
        fs = self.cfg["ui"]["font_size"]
        f = self.family
        t = self.text
        t.configure(font=(f, fs), spacing1=int(fs * 0.3), spacing3=int(fs * 0.05))
        t.tag_configure("cur", foreground="#ffffff", font=(f, fs))
        t.tag_configure("old", foreground="#8f979f", font=(f, int(fs * 0.86)))
        t.tag_configure("en", foreground="#6f777f", font=(f, max(10, int(fs * 0.5))), spacing1=2)
        for i, col in SPK_COLORS.items():
            t.tag_configure(f"spk{i}", foreground=col, font=(f, max(10, int(fs * 0.6)), "bold"))
            t.tag_configure(f"spk{i}o", foreground=col, font=(f, max(10, int(fs * 0.52)), "bold"))
        t.tag_configure("hint", foreground="#6f777f", font=(f, int(fs * 0.8)))
        self.render()

    def _fill(self, lines):
        t = self.text
        t.configure(state="normal")
        t.delete("1.0", "end")
        if not lines:
            t.insert("end", "Жду английскую речь…", "hint")
        show_en = self.cfg["ui"]["show_original"]
        speakers = self.cfg["ui"]["speakers"]
        for i, ln in enumerate(lines):
            last = i == len(lines) - 1
            if i:
                t.insert("end", "\n")
            spk = ln.get("spk")
            if speakers and spk:
                t.insert("end", f"Собеседник {spk}   ", f"spk{spk}" if last else f"spk{spk}o")
            t.insert("end", ln["ru"], "cur" if last else "old")
            if show_en and ln.get("en"):
                t.insert("end", "\n" + ln["en"], "en")
        t.configure(state="disabled")

    def _content_height(self):
        try:
            return int(self.text.count("1.0", "end", "update", "ypixels")[0])
        except Exception:
            return 0

    def render(self):
        """Показывает столько последних строк, сколько помещается целиком (без обрезанной сверху)."""
        h = self.text.winfo_height() - 2 * int(self.text.cget("pady"))
        n = 6
        lines = self.captions.visible(n)
        self._fill(lines)
        while len(lines) > 1 and h > 20 and self._content_height() > h - 4:
            lines = lines[1:]
            self._fill(lines)
        self.text.see("end")

    # ---------- статус
    def set_status(self, text, important=False):
        self.status_text, self.status_important = text, important
        self._show_status()

    def _show_status(self):
        txt = self.status_text or ENGINE_NAMES.get(self.cfg["engine"], "")
        if self.latency is not None and not self.status_important and self.cfg["engine"] != "realtime":
            txt += f" · {self.latency:.1f} с"
        self.st.configure(text=txt, fg="#ff6b5e" if self.status_important else "#7a828a")

    def show_level(self, v):
        n = sum(v > t for t in (0.002, 0.006, 0.015, 0.04, 0.1))
        name = self.dev if len(self.dev) <= 26 else self.dev[:25] + "…"
        self.au.configure(text=f"{name}  {'▮' * n}{'▯' * (5 - n)}", fg="#7a828a" if n else "#4f565d")

    def watchdog(self):
        if self.dev and time.time() - self.last_level_t > 3:
            self.au.configure(text=f"{self.dev[:26]} · тишина", fg="#4f565d")
        self.root.after(1000, self.watchdog)

    # ---------- перемещение и размер
    def start_drag(self, e):
        self.root.focus_force()
        self._dx, self._dy = e.x_root - self.root.winfo_x(), e.y_root - self.root.winfo_y()
        return "break"

    def drag(self, e):
        self.root.geometry(f"+{e.x_root - self._dx}+{e.y_root - self._dy}")
        return "break"

    def end_drag(self, e=None):
        self.root.update_idletasks()
        u = self.cfg["ui"]
        u["x"], u["y"] = self.root.winfo_x(), self.root.winfo_y()
        u["width"], u["height"] = self.root.winfo_width(), self.root.winfo_height()
        save_cfg(self.cfg)
        return "break"

    def start_resize(self, e):
        self._rs = (e.x_root, e.y_root, self.root.winfo_width(), self.root.winfo_height())
        return "break"

    def resize(self, e):
        x0, y0, w0, h0 = self._rs
        w = max(420, w0 + e.x_root - x0)
        h = max(90, h0 + e.y_root - y0)
        self.root.geometry(f"{w}x{h}+{self.root.winfo_x()}+{self.root.winfo_y()}")
        self.cfg["ui"]["width"], self.cfg["ui"]["height"] = w, h
        return "break"

    def wheel(self, e):
        self.font(+2 if e.delta > 0 else -2)
        return "break"

    def font(self, d):
        u = self.cfg["ui"]
        u["font_size"] = max(12, min(72, u["font_size"] + d))
        self.apply_fonts()
        save_cfg(self.cfg)

    def set_opacity(self, v):
        self.cfg["ui"]["opacity"] = v
        self.root.attributes("-alpha", v)
        save_cfg(self.cfg)

    # ---------- меню и настройки
    def set_engine(self, key, restart=False):
        self.cfg["engine"] = key
        save_cfg(self.cfg)
        self.latency = None
        self.ctl.switch(key, restart)
        self.set_status(f"переключаю: {ENGINE_NAMES[key]}…")

    def toggle(self, name):
        self.cfg["ui"][name] = not self.cfg["ui"][name]
        save_cfg(self.cfg)
        self.apply_fonts()

    def menu(self, e):
        tk = self.tk
        m = tk.Menu(self.root, tearoff=0)
        for key, nm in ENGINE_NAMES.items():
            m.add_command(label=("● " if key == self.cfg["engine"] else "    ") + nm,
                          command=lambda k=key: self.set_engine(k))
        m.add_separator()
        u = self.cfg["ui"]
        m.add_command(label=("✓ " if u["speakers"] else "    ") + "Подписывать собеседников",
                      command=lambda: self.toggle("speakers"))
        m.add_command(label="    Сбросить собеседников (новый звонок)", command=self.reset_speakers)
        m.add_command(label=("✓ " if u["show_original"] else "    ") + "Показывать английский оригинал",
                      command=lambda: self.toggle("show_original"))
        m.add_command(label="    Шрифт крупнее   (Ctrl + колесо мыши)", command=lambda: self.font(+2))
        m.add_command(label="    Шрифт мельче", command=lambda: self.font(-2))
        op = tk.Menu(m, tearoff=0)
        for v, nm in ((1.0, "Непрозрачный"), (0.92, "Почти непрозрачный"), (0.8, "Полупрозрачный")):
            op.add_command(label=("● " if abs(u["opacity"] - v) < 0.04 else "    ") + nm,
                           command=lambda v=v: self.set_opacity(v))
        m.add_cascade(label="    Прозрачность", menu=op)
        m.add_command(label="    Очистить субтитры", command=self.clear)
        m.add_separator()
        m.add_command(label="    Ввести ключ OpenAI…", command=lambda: self.root.after(150, self.ask_key))
        m.add_command(label="    Открыть папку стенограмм", command=self.open_transcripts)
        m.add_command(label="    Открыть журнал", command=self.open_log)
        m.add_separator()
        m.add_command(label="    Выход", command=lambda: self.root.after(50, self.root.destroy))
        try:
            m.tk_popup(e.x_root, e.y_root)
        finally:
            try:
                m.grab_release()
            except Exception:
                pass
        return "break"

    def reset_speakers(self):
        self.tracker.reset()
        self.set_status("собеседники сброшены")

    def clear(self):
        self.captions.clear()
        self.render()

    def open_transcripts(self):
        d = os.path.join(BASE, "transcripts")
        os.makedirs(d, exist_ok=True)
        if hasattr(os, "startfile"):
            os.startfile(d)

    def open_log(self):
        if hasattr(os, "startfile") and os.path.exists(LOG_PATH):
            os.startfile(LOG_PATH)

    def ask_key(self):
        """Окно ввода ключа: кнопка «Вставить», Ctrl+V при любой раскладке."""
        tk = self.tk
        if self._key_win is not None and self._key_win.winfo_exists():
            self._key_win.lift()
            return
        self.root.attributes("-topmost", False)
        w = self._key_win = tk.Toplevel(self.root)
        w.title("Ключ OpenAI")
        w.attributes("-topmost", True)
        w.resizable(False, False)
        tk.Label(w, text="Вставьте API-ключ OpenAI (начинается с sk-, но не sk-ant-):",
                 font=(self.family, 10)).pack(padx=14, pady=(12, 6), anchor="w")
        var = tk.StringVar(value=self.cfg["openai"]["api_key"])
        ent = tk.Entry(w, textvariable=var, width=56, font=(self.family, 10))
        ent.pack(padx=14, fill="x")
        msg = tk.Label(w, text="Ключ берётся на platform.openai.com/api-keys", fg="#666",
                       font=(self.family, 9))
        msg.pack(padx=14, anchor="w")

        def paste(_=None):
            try:
                var.set(self.root.clipboard_get().strip())
                ent.icursor("end")
            except Exception:
                msg.configure(text="В буфере обмена нет текста — скопируйте ключ ещё раз", fg="#c0392b")
            return "break"

        def ctrl_key(ev):  # Ctrl+V / Ctrl+A при русской раскладке: смотрим код клавиши
            if ev.keycode == 86:
                return paste()
            if ev.keycode == 65:
                ent.select_range(0, "end")
                return "break"

        def close():
            self.root.attributes("-topmost", True)
            w.destroy()

        def ok(_=None):
            key = var.get().strip()
            if key.startswith("sk-ant-"):
                msg.configure(text="Это ключ Claude (Anthropic), а нужен ключ OpenAI", fg="#c0392b")
                return
            if not key.startswith("sk-"):
                msg.configure(text="Ключ OpenAI начинается с sk-", fg="#c0392b")
                return
            self.cfg["openai"]["api_key"] = key
            save_cfg(self.cfg)
            close()
            eng = self.cfg["engine"] if self.cfg["engine"] in ("realtime", "openai") else "realtime"
            self.set_engine(eng, restart=True)

        ent.bind("<Control-KeyPress>", ctrl_key)
        ent.bind("<Shift-Insert>", paste)
        ent.bind("<Return>", ok)
        row = tk.Frame(w)
        row.pack(padx=14, pady=(4, 12), fill="x")
        tk.Button(row, text="Вставить из буфера", command=paste).pack(side="left")
        tk.Button(row, text="Отмена", width=10, command=close).pack(side="right")
        tk.Button(row, text="OK", width=10, command=ok).pack(side="right", padx=6)
        w.protocol("WM_DELETE_WINDOW", close)
        w.update_idletasks()
        x = self.root.winfo_x() + max(0, (self.root.winfo_width() - w.winfo_width()) // 2)
        y = self.root.winfo_y() - w.winfo_height() - 30
        if y < 0:
            y = self.root.winfo_y() + self.root.winfo_height() + 10
        w.geometry(f"+{x}+{y}")
        w.focus_force()
        ent.focus_set()

    # ---------- события
    def poll(self):
        changed = False
        now = time.time()
        try:
            while True:
                msg = self.ui_q.get_nowait()
                kind = msg[0]
                if kind == "status":
                    self.set_status(msg[1], msg[2] if len(msg) > 2 else False)
                elif kind == "audio":
                    if msg[2]:
                        self.dev, self.last_level_t = msg[1], now
                        self.show_level(0.0)
                    else:
                        self.dev = ""
                        self.au.configure(text=msg[1], fg="#ff6b5e")
                elif kind == "level":
                    self.last_level_t = now
                    if self.dev:
                        self.show_level(msg[1])
                elif kind == "need_key":
                    self.root.after(300, self.ask_key)
                elif kind == "ru_delta":
                    if self.status_important:
                        self.set_status("")
                    self.captions.ru_delta(msg[1], msg[2])
                    changed = True
                elif kind == "en_delta":
                    self.captions.en_delta(msg[1], msg[2])
                    changed = changed or self.cfg["ui"]["show_original"]
                elif kind == "line":
                    _, spk, ru, en, lat = msg
                    self.latency = lat
                    if self.status_important:
                        self.status_text, self.status_important = "", False
                    self._show_status()
                    self.captions.add_line(spk, ru, en)
                    changed = True
        except queue.Empty:
            pass
        if self.captions.tick(now):
            changed = True
        if changed:
            self.render()
        self.root.after(60, self.poll)

    def run(self):
        try:
            self.root.mainloop()
        finally:
            self.captions.finish()
            self.captions.settle(0, force=True)


# ================================================================ запуск
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--file", help="WAV-файл вместо системного звука (для проверки)")
    args = ap.parse_args()

    cfg = load_cfg()
    save_cfg(cfg)
    log(f"=== Запуск. Папка настроек: {BASE}. Режим: {cfg['engine']}")
    seg_q, ui_q = queue.Queue(), queue.Queue()
    tracker = SpeakerTracker()
    router = AudioRouter(cfg, seg_q, tracker)
    ctl = Controller(cfg, seg_q, ui_q, router)
    audio_status = lambda t, ok: (log("ЗВУК " + t), ui_q.put(("audio", t, ok)))
    level = lambda v: ui_q.put(("level", v))
    cap = (FileCapture(args.file, router, audio_status, level) if args.file
           else LoopbackCapture(router, audio_status, level))
    ui = Overlay(cfg, ctl, ui_q, tracker)
    ctl.start()
    cap.start()
    ui.run()
    if ctl.rt:
        ctl.rt.stop()


if __name__ == "__main__":
    try:
        main()
    except Exception:
        import traceback
        try:
            with open(os.path.join(BASE, "error.log"), "w", encoding="utf-8") as f:
                traceback.print_exc(file=f)
        except Exception:
            pass
        raise
