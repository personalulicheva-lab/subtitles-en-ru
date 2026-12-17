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


APP_DIR = BASE  # где лежит программа
# Настройки, ключ, словарь и стенограммы — всегда в постоянной папке пользователя: так они не
# пропадают, если .exe запускают прямо из архива (Windows распаковывает его во временную папку).
if sys.platform == "win32" or getattr(sys, "frozen", False):
    BASE = os.path.join(os.environ.get("APPDATA") or os.path.expanduser("~"), "SubtitlesEN-RU")
elif not _writable(BASE):
    BASE = os.path.join(os.path.expanduser("~"), ".subtitles-en-ru")
os.makedirs(BASE, exist_ok=True)
CFG_PATH = os.path.join(BASE, "config.json")
GLOSSARY_PATH = os.path.join(BASE, "glossary.txt")
LOG_PATH = os.path.join(BASE, "subtitles.log")
_log_lock = threading.Lock()


def log(msg):
    try:
        with _log_lock:
            try:
                if os.path.getsize(LOG_PATH) > 5_000_000:  # журнал не больше ~5 МБ
                    os.replace(LOG_PATH, LOG_PATH + ".old")
            except OSError:
                pass
        with _log_lock, open(LOG_PATH, "a", encoding="utf-8") as f:
            f.write(f"{datetime.datetime.now():%Y-%m-%d %H:%M:%S} {msg}\n")
    except Exception:
        pass


_last_exc = {"text": "", "n": 0}


def log_exc(prefix):
    """Ошибка с подробностями; одинаковые подряд не повторяем (только счётчик)."""
    import traceback
    tb = traceback.format_exc()
    key = prefix + tb.strip().splitlines()[-1] if tb.strip() else prefix
    if key == _last_exc["text"]:
        _last_exc["n"] += 1
        if _last_exc["n"] in (10, 100, 1000):
            log(f"{prefix}: та же ошибка повторилась {_last_exc['n']} раз")
        return
    _last_exc["text"], _last_exc["n"] = key, 0
    log(prefix + "\n" + tb)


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
    "glossary": {},  # дополнительно к glossary.txt
    "topic": "product",
    "ui": {"layout": "cinema",  # cinema | feed | line
           "dock_cinema": "bottom", "dock_feed": "right", "dock_line": "top",
           "font_size": 24, "spacing": 1.15, "opacity": 0.94, "theme": "dark",
           "rows": 3, "cinema_width": 70, "feed_width": 440, "speakers": True, "free": {}},
    "prices": {"realtime_min": 0.034, "transcribe_min": 0.003, "text_in_1m": 1.25, "text_out_1m": 10.0},
    "audio": {"pause_ms": 900, "max_segment_sec": 15, "min_rms": 0.004},
    "save_transcript": True,
    "polish_transcript": False,  # аккуратный перевод фраз — только в стенограмму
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


def _migrate_old_files():
    """Переносит настройки и словарь, которые прошлые версии хранили рядом с программой."""
    import shutil
    for name in ("config.json", "glossary.txt"):
        old, new = os.path.join(APP_DIR, name), os.path.join(BASE, name)
        if old != new and os.path.exists(old) and not os.path.exists(new):
            try:
                shutil.copy2(old, new)
                log(f"Перенесён {name} из папки программы")
            except Exception:
                log_exc(f"Не удалось перенести {name}")


def load_cfg():
    global CFG_PROBLEM
    _migrate_old_files()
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
    for k in ("width", "height", "x", "y"):  # размеры окна прошлых версий
        cfg["ui"].pop(k, None)
    if cfg["audio"].get("pause_ms") in (550, 600, 700):  # прошлые версии резали речь слишком мелко
        cfg["audio"]["pause_ms"] = 900
    if cfg["audio"].get("max_segment_sec") == 12:
        cfg["audio"]["max_segment_sec"] = 15
    if cfg["ui"].get("layout") not in ("cinema", "feed", "line"):
        cfg["ui"]["layout"] = "cinema"
    if cfg.get("topic") not in TOPICS:
        cfg["topic"] = "product"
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


DEFAULT_GLOSSARY = "# СЛОВАРЬ ДЛЯ ПЕРЕВОДА\n# версия словаря: 2\n# Одна строка — один термин:  английский = как переводить\n# Если правая часть совпадает с английским (или пустая) — слово не переводится (имена, названия).\n# Термины действуют «в рабочем смысле»: если слово сказано в другом значении, переводчик переведёт по смыслу.\n# Строка «тема:» — дополнительное пояснение, о чём разговоры (основная тема выбирается в настройках).\n# Строки с # — комментарии. Правки подхватываются сами, перезапуск программы не нужен.\n# Дописывайте сюда имена коллег, названия фич, уровней, персонажей — так их будут лучше распознавать.\n\nтема: компания Neki делает игру Spine; Redline — главная героиня игры.\n\n# ================= ИМЕНА И НАЗВАНИЯ (не переводить)\nNeki = Neki\nSpine = Spine\nRedline = Redline\nStar = Star\nSun = Sun\n3C = 3C\nJira = Jira\nConfluence = Confluence\nMiro = Miro\nFigma = Figma\nSlack = Slack\nNotion = Notion\nGoogle Docs = Google Docs\nGitHub = GitHub\nGitLab = GitLab\nPerforce = Perforce\nUnity = Unity\nUnreal = Unreal\nUnreal Engine = Unreal Engine\nSteam = Steam\nEpic Games Store = Epic Games Store\nPlayStation = PlayStation\nXbox = Xbox\nNintendo Switch = Nintendo Switch\nApp Store = App Store\nGoogle Play = Google Play\nDiscord = Discord\nTwitch = Twitch\nYouTube = YouTube\nZoom = Zoom\nTeams = Teams\n\n# ================= СОЗВОНЫ И ПРОЦЕССЫ\nmeeting = встреча\ncall = созвон\nsync = синк\nsync up = синхронизироваться\ncatch-up = созвон\none-on-one = один на один\n1:1 = один на один\nall-hands = общий созвон\ntown hall = общее собрание\nstand-up = стендап\nstandup = стендап\ndaily = дейли\ndaily stand-up = дейли\nweekly = еженедельная встреча\nretro = ретро\nretrospective = ретроспектива\nplanning = планирование\nsprint planning = планирование спринта\nsprint = спринт\nsprint goal = цель спринта\nsprint review = ревью спринта\nreview = ревью\ndemo = демо\ngrooming = груминг\nbacklog grooming = груминг бэклога\nrefinement = груминг\nkickoff = кикофф\nkick-off = кикофф\nworkshop = воркшоп\nbrainstorm = брейншторм\npostmortem = постмортем\npost-mortem = постмортем\nagenda = повестка\naction items = экшен-айтемы\naction item = экшен-айтем\ntakeaways = выводы\nnext steps = следующие шаги\nfollow-up = фоллоуап\nfollow up = вернуться к вопросу\nrecap = краткое резюме\nminutes = протокол встречи\nnotes = заметки\ndeadline = дедлайн\ndue date = срок\nmilestone = майлстоун\ntimeline = таймлайн\nschedule = график\nroadmap = роадмап\nbacklog = бэклог\nscope = скоуп\nscope creep = расползание скоупа\ndescope = урезать скоуп\nestimate = оценка\nestimation = оценка\nstory points = стори поинты\nvelocity = велосити\ncapacity = ресурс команды\nbandwidth = ресурс\npriority = приоритет\nprioritize = приоритизировать\nblocker = блокер\nblocked = заблокировано\ndependency = зависимость\nrisk = риск\nbottleneck = узкое место\nworkaround = обходное решение\ntrade-off = компромисс\ntradeoff = компромисс\ndeliverable = результат\ndeliverables = результаты\nownership = ответственность\nowner = ответственный\nstakeholder = стейкхолдер\nstakeholders = стейкхолдеры\nalignment = согласованность\naligned = на одной волне\nsign-off = согласование\napproval = одобрение\nescalate = эскалировать\nescalation = эскалация\nhandoff = передача\nhand off = передать\nonboarding = онбординг\noffboarding = офбординг\nheadcount = штат\nhiring = найм\nOKR = OKR\nOKRs = OKR\nKPI = KPI\nKPIs = KPI\nKanban = канбан\nScrum = скрам\nAgile = эджайл\nwaterfall = водопад\nETA = срок\nEOD = до конца дня\nEOW = до конца недели\nASAP = как можно скорее\nFYI = к сведению\nTBD = пока не решено\nTBA = объявим позже\nOOO = не в офисе\nPTO = отпуск\nWIP = в работе\nPOC = прототип\nproof of concept = проверка концепции\n\n# ================= ДЕЛОВЫЕ ВЫРАЖЕНИЯ\nlet's circle back = вернёмся к этому позже\ncircle back = вернуться к вопросу\ntouch base = свериться\non the same page = на одной волне\ntake it offline = обсудим отдельно\ntake this offline = обсудим это отдельно\ndeep dive = подробный разбор\nheads-up = предупреждение\nheads up = предупреждаю\nping me = напиши мне\nping = пинг\nloop in = подключить\nkeep me in the loop = держи меня в курсе\nlow-hanging fruit = быстрые победы\nquick win = быстрая победа\nquick wins = быстрые победы\nballpark = примерная оценка\nballpark figure = примерная цифра\nbig picture = общая картина\nmoving forward = в дальнейшем\ngoing forward = в дальнейшем\naction on = взять в работу\ndouble-click on = разобрать подробнее\ndrill down = углубиться\nparking lot = отложенные вопросы\npush back = возразить\npushback = возражения\nbuy-in = поддержка\nno-brainer = очевидное решение\ngame changer = прорыв\nsanity check = быстрая проверка\ngut check = проверка на чутьё\nmakes sense = логично\nfair enough = справедливо\ngood point = хорошее замечание\nI'm with you = согласен\nsounds good = звучит хорошо\nworks for me = меня устраивает\nmy bad = моя ошибка\nno worries = ничего страшного\njust to clarify = уточню\nto be honest = честно говоря\nat the end of the day = в итоге\nlong story short = короче говоря\nfor what it's worth = как бы то ни было\non track = идём по плану\noff track = отстаём от плана\nbehind schedule = отстаём от графика\nahead of schedule = опережаем график\nup and running = работает\nnice to have = желательно, но не обязательно\nmust-have = обязательно\ndeal breaker = критичное условие\nsweet spot = золотая середина\nlearning curve = порог входа\nbest practice = лучшая практика\nbest practices = лучшие практики\n\n# ================= ПРОДУКТ\nproduct = продукт\nfeature = фича\nfeatures = фичи\nfeature flag = фича-флаг\nfeature request = запрос на фичу\nrelease = релиз\nrelease candidate = релиз-кандидат\nrelease notes = описание релиза\nrollout = раскатка\nroll out = раскатить\nrollback = откат\nroll back = откатить\nship = выпустить\nlaunch = запуск\nsoft launch = софт-лонч\nglobal launch = глобальный запуск\nhotfix = хотфикс\npatch = патч\nupdate = обновление\nbug = баг\nbugs = баги\nbug fix = багфикс\nedge case = пограничный случай\nuser story = юзер-стори\nepic = эпик\nrequirements = требования\nspec = спека\nspecs = спеки\nPRD = PRD\nmockup = макет\nmockups = макеты\nprototype = прототип\nwireframe = вайрфрейм\nwireframes = вайрфреймы\nuser flow = пользовательский сценарий\nuse case = кейс\nuser journey = путь пользователя\npain point = боль пользователя\npain points = боли пользователей\nuser research = исследование пользователей\nuser testing = юзер-тестирование\nusability = юзабилити\nfeedback = фидбек\ninsights = инсайты\nhypothesis = гипотеза\nMVP = MVP\nA/B test = A/B-тест\nA/B testing = A/B-тестирование\nexperiment = эксперимент\niteration = итерация\niterate = итерировать\npolish = полишинг\nproduct owner = продакт-оунер\nproduct manager = продакт-менеджер\nproduct lead = руководитель продукта\nPM = продакт\nproducer = продюсер\nexecutive producer = исполнительный продюсер\ntech lead = техлид\nteam lead = тимлид\nlead = лид\nQA = QA\nUX = UX\nUI = UI\nUX/UI = UX/UI\nCJM = CJM\n\n# ================= МЕТРИКИ И АНАЛИТИКА\nmetrics = метрики\nmetric = метрика\nanalytics = аналитика\ndashboard = дашборд\nretention = ретеншн\nD1 retention = ретеншн первого дня\nD7 retention = ретеншн седьмого дня\nD30 retention = ретеншн тридцатого дня\nchurn = отток\nchurn rate = уровень оттока\nconversion = конверсия\nconversion rate = конверсия\nengagement = вовлечённость\nfunnel = воронка\ncohort = когорта\nDAU = DAU\nMAU = MAU\nWAU = WAU\nCCU = CCU\npeak CCU = пиковый онлайн\nsession length = длина сессии\nplaytime = время в игре\nLTV = LTV\nARPU = ARPU\nARPPU = ARPPU\nARPDAU = ARPDAU\nCPI = CPI\nCAC = CAC\nROI = ROI\nROAS = ROAS\nrevenue = выручка\ngross revenue = валовая выручка\nnet revenue = чистая выручка\npayers = платящие игроки\npaying users = платящие пользователи\nwhales = киты\nbenchmark = бенчмарк\nbaseline = базовый уровень\nuplift = прирост\nsignificance = значимость\nsample size = размер выборки\nwishlist = вишлист\nwishlists = вишлисты\nreviews = отзывы\nrating = рейтинг\n\n# ================= ГЕЙМДИЗАЙН И ИГРА\ngame = игра\ngameplay = геймплей\ngame design = геймдизайн\ngame designer = геймдизайнер\nlevel design = левел-дизайн\nlevel designer = левел-дизайнер\nnarrative designer = нарративный дизайнер\ncore loop = кор-луп\ngameplay loop = геймплейный цикл\nmeta = мета\nmetagame = метагейм\nmechanic = механика\nmechanics = механики\ncore mechanic = основная механика\ngame feel = ощущение от игры\nbalance = баланс\nbalancing = балансировка\ndifficulty = сложность\ndifficulty curve = кривая сложности\nprogression = прогрессия\nlevel = уровень\nlevels = уровни\nstage = этап\nchapter = глава\nmission = миссия\nquest = квест\nside quest = побочный квест\nmain quest = основной квест\nobjective = цель\ntutorial = туториал\nboss = босс\nboss fight = бой с боссом\nmini-boss = мини-босс\nenemy = враг\nenemies = враги\nmob = моб\nmobs = мобы\nNPC = NPC\nplayer = игрок\nplayers = игроки\nplayer character = персонаж игрока\nplayable character = играбельный персонаж\nprotagonist = главная героиня\nhero = герой\nheroine = героиня\ncharacter = персонаж\ncompanion = спутник\ncombat = боёвка\ncombat system = боевая система\nmelee = ближний бой\nranged = дальний бой\ncombo = комбо\ndodge = уворот\nparry = парирование\nblock = блок\nattack = атака\nheavy attack = сильная атака\nlight attack = лёгкая атака\nspecial attack = особая атака\nability = способность\nabilities = способности\nskill = навык\nskills = навыки\nskill tree = дерево навыков\ncooldown = кулдаун\ndamage = урон\nDPS = DPS\nhealth = здоровье\nHP = HP\nstamina = выносливость\nmana = мана\nbuff = бафф\ndebuff = дебафф\nhitbox = хитбокс\nhurtbox = хёртбокс\ni-frames = кадры неуязвимости\naggro = агро\nspawn = спавн\nrespawn = респаун\ncheckpoint = чекпоинт\nsave point = точка сохранения\nsave = сохранение\nloot = лут\ndrop = дроп\ndrop rate = шанс выпадения\ninventory = инвентарь\ncrafting = крафт\nupgrade = апгрейд\nequipment = снаряжение\ngear = снаряжение\nweapon = оружие\nweapons = оружие\narmor = броня\nitem = предмет\nitems = предметы\ncollectible = коллекционный предмет\ncollectibles = коллекционные предметы\ncurrency = валюта\nsoft currency = мягкая валюта\nhard currency = твёрдая валюта\neconomy = экономика\nreward = награда\nrewards = награды\nachievement = достижение\nachievements = достижения\nunlock = открыть\nunlockable = открываемый контент\nopen world = открытый мир\nlinear = линейный\nsandbox = песочница\nexploration = исследование\ntraversal = перемещение по миру\nmovement = передвижение\nplatforming = платформинг\npuzzle = головоломка\nstealth = стелс\ncutscene = катсцена\ncinematic = синематик\ncinematics = синематики\ndialogue = диалог\ndialogue tree = дерево диалогов\nvoice over = озвучка\nvoiceover = озвучка\nVO = озвучка\nlore = лор\nnarrative = нарратив\nstory = сюжет\nstoryline = сюжетная линия\nplot = сюжет\nsetting = сеттинг\nworld building = проработка мира\nworldbuilding = проработка мира\nbackstory = предыстория\npacing = темп\ncamera = камера\ncontrols = управление\ninput = ввод\ncontroller = геймпад\ngamepad = геймпад\nkeyboard and mouse = клавиатура и мышь\nHUD = HUD\nUI flow = флоу интерфейса\nmenu = меню\nmain menu = главное меню\npause menu = меню паузы\nsettings = настройки\naccessibility = доступность\nlocalization = локализация\nloc = локализация\nsubtitles = субтитры\nmultiplayer = мультиплеер\nsingle-player = одиночная игра\nco-op = кооператив\nPvP = PvP\nPvE = PvE\nmatchmaking = матчмейкинг\nleaderboard = таблица лидеров\nendgame = эндгейм\nreplayability = реиграбельность\ngame over = конец игры\ndeath = смерть\npermadeath = перманентная смерть\nroguelike = рогалик\nroguelite = роглайт\nsoulslike = соулслайк\nmetroidvania = метроидвания\naction RPG = экшен-RPG\nRPG = RPG\nshooter = шутер\nthird-person = от третьего лица\nfirst-person = от первого лица\nvertical slice = вертикальный срез\nfirst playable = первая играбельная версия\ngreybox = грейбокс\ngraybox = грейбокс\nblockout = блокаут\nwhite box = вайтбокс\nfun factor = фан\nthe fun = фан\n\n# ================= ПРОДАКШН\nproduction = продакшн\npre-production = препродакшн\npost-production = постпродакшн\nconcept phase = этап концепта\nalpha = альфа\nbeta = бета\nclosed beta = закрытая бета\nopen beta = открытая бета\nearly access = ранний доступ\ndemo build = демо-билд\ngold = золото\ngoing gold = выход на золото\ncontent lock = контент-лок\nfeature complete = фича-комплит\nfeature freeze = фича-фриз\ncode freeze = код-фриз\ncrunch = кранч\nbuild = билд\nbuilds = билды\nnightly build = ночной билд\nplaytest = плейтест\nplaytesting = плейтестинг\nplaytester = плейтестер\nfocus test = фокус-тест\nuser test = юзер-тест\ncertification = сертификация\ncert = серт\nsubmission = сабмит\nplatform holder = платформодержатель\npublisher = издатель\npublishing = издательство\ndeveloper = разработчик\nstudio = студия\noutsource = аутсорс\noutsourcing = аутсорс\nco-dev = ко-дев\nvendor = подрядчик\ncontractor = подрядчик\nbudget = бюджет\nburn rate = скорость расходов\nrunway = запас денег\npitch = питч\npitch deck = питч-дек\ngreenlight = зелёный свет\nmilestone payment = оплата за майлстоун\n\n# ================= АРТ, АНИМАЦИЯ, ЗВУК\nart = арт\nartist = художник\nart director = арт-директор\nart style = арт-стиль\nconcept art = концепт-арт\nconcept = концепт\nkey art = ки-арт\nasset = ассет\nassets = ассеты\nmodel = модель\n3D model = 3D-модель\nmodeling = моделирование\nsculpting = скульптинг\ntexture = текстура\ntextures = текстуры\ntexturing = текстурирование\nmaterial = материал\nshader = шейдер\nshaders = шейдеры\nlighting = освещение\nrendering = рендеринг\nrender = рендер\nVFX = VFX\nvisual effects = визуальные эффекты\nparticles = частицы\nenvironment = окружение\nenvironment art = арт окружения\nprops = пропсы\ncharacter art = арт персонажей\nrig = риг\nrigging = риггинг\nskinning = скиннинг\nanimation = анимация\nanimations = анимации\nanimator = аниматор\nmocap = мокап\nmotion capture = захват движений\nkeyframe = ключевой кадр\nblend tree = блендтри\nragdoll = рэгдолл\nLOD = LOD\npolycount = полигонаж\nUV = UV\nsprite = спрайт\npixel art = пиксель-арт\ncolor palette = палитра\nsilhouette = силуэт\nreadability = читаемость\nsound design = саунд-дизайн\nsound designer = саунд-дизайнер\nSFX = звуковые эффекты\nmusic = музыка\nsoundtrack = саундтрек\ncomposer = композитор\naudio = звук\nmix = микс\n\n# ================= РАЗРАБОТКА\nengine = движок\ngame engine = игровой движок\ncode = код\ncodebase = кодовая база\ntech debt = техдолг\ntechnical debt = технический долг\nrefactor = рефакторинг\nrefactoring = рефакторинг\narchitecture = архитектура\nbackend = бэкенд\nfrontend = фронтенд\nserver = сервер\nservers = серверы\nclient = клиент\nAPI = API\nSDK = SDK\ndatabase = база данных\ncloud = облако\ninfrastructure = инфраструктура\npipeline = пайплайн\nCI = CI\nCI/CD = CI/CD\ndeploy = деплой\ndeployment = деплой\nstaging = стейджинг\nproduction server = прод\nprod = прод\nenvironment variable = переменная окружения\nbranch = ветка\nmain branch = основная ветка\nmerge = мерж\nmerge conflict = конфликт при мерже\npull request = пул-реквест\nPR = пул-реквест\nmerge request = мерж-реквест\ncode review = код-ревью\ncommit = коммит\nrepo = репозиторий\nrepository = репозиторий\nversion control = контроль версий\ncrash = краш\ncrashes = краши\ncrash rate = процент крашей\nmemory leak = утечка памяти\nperformance = производительность\noptimization = оптимизация\noptimize = оптимизировать\nframe rate = частота кадров\nframerate = частота кадров\nFPS = FPS\nframe drops = просадки FPS\nstutter = фризы\nlag = лаги\nlatency = задержка\nloading time = время загрузки\nloading screen = экран загрузки\nstreaming = стриминг\nmemory = память\nCPU = CPU\nGPU = GPU\nconsole = консоль\nconsoles = консоли\nPC = ПК\nmobile = мобильные\ncross-platform = кросс-платформа\nporting = портирование\nport = порт\ntools = инструменты\ntooling = инструментарий\neditor = редактор\nplugin = плагин\nscript = скрипт\nscripting = скриптинг\nblueprint = блюпринт\nblueprints = блюпринты\nprefab = префаб\nscene = сцена\nphysics = физика\nAI = ИИ\npathfinding = поиск пути\nnavmesh = навмеш\nnetcode = неткод\nsave system = система сохранений\ntelemetry = телеметрия\nlogs = логи\ndebug = отладка\ndebugging = отладка\nQA pass = QA-проход\nregression = регресс\nregression testing = регрессионное тестирование\nsmoke test = смоук-тест\ntest case = тест-кейс\nrepro = воспроизведение\nrepro steps = шаги воспроизведения\nseverity = критичность\nshowstopper = блокирующий баг\nknown issue = известная проблема\nticket = тикет\ntickets = тикеты\ntask = задача\nsubtask = подзадача\nstory = стори\n\n# ================= ЛАЙВ-ОПС И МОНЕТИЗАЦИЯ\nlive ops = лайв-опс\nliveops = лайв-опс\nlive service = игра-сервис\ngames as a service = игры как сервис\nseason = сезон\nseasons = сезоны\nseason pass = сезонный пропуск\nbattle pass = батл-пасс\nevent = ивент\nevents = ивенты\nlimited-time event = временный ивент\ncontent update = контентное обновление\nDLC = DLC\nexpansion = дополнение\nmonetization = монетизация\nIAP = внутриигровые покупки\nin-app purchase = внутриигровая покупка\nin-game purchase = внутриигровая покупка\nmicrotransactions = микротранзакции\npremium = премиум\nfree-to-play = фритуплей\nF2P = F2P\npay-to-win = пэй-ту-вин\npaywall = пейволл\nloot box = лутбокс\ngacha = гача\ncosmetics = косметика\nskin = скин\nskins = скины\nbundle = бандл\noffer = оффер\nstore = магазин\nstorefront = страница в магазине\nstore page = страница в магазине\npricing = ценообразование\ndiscount = скидка\nsale = распродажа\nads = реклама\nrewarded ads = реклама за награду\n\n# ================= МАРКЕТИНГ И КОМЬЮНИТИ\nmarketing = маркетинг\nuser acquisition = закупка трафика\nUA = закупка трафика\ncreatives = креативы\ntrailer = трейлер\ngameplay trailer = геймплейный трейлер\nteaser = тизер\nannouncement = анонс\nannounce = анонсировать\nreveal = показ\nshowcase = шоукейс\npress kit = пресс-кит\npress release = пресс-релиз\nPR campaign = PR-кампания\ninfluencers = инфлюенсеры\nstreamers = стримеры\ncontent creators = контент-мейкеры\ncommunity = комьюнити\ncommunity manager = комьюнити-менеджер\nfans = фанаты\nfanbase = фанбаза\nsocial media = соцсети\nengagement rate = уровень вовлечённости\nhype = хайп\nbuzz = шумиха\nlaunch date = дата релиза\nrelease date = дата релиза\ngo-to-market = выход на рынок\ntarget audience = целевая аудитория\nTA = ЦА\ncompetitors = конкуренты\nmarket research = исследование рынка\npositioning = позиционирование\nbrand = бренд\nIP = IP\nfranchise = франшиза\nsequel = сиквел\nage rating = возрастной рейтинг\nESRB = ESRB\nPEGI = PEGI\n"
GLOSSARY_VERSION = 2

TOPICS = {
    "product": ("Рабочий созвон продуктовой команды",
                "рабочие созвоны продуктовой команды игровой студии: планирование, релизы, метрики, геймдизайн, "
                "арт, разработка. Деловой, но живой разговорный стиль; принятый в российском геймдеве и IT "
                "жаргон (бэклог, фича, билд, релиз)."),
    "tech": ("Технический разговор",
             "технические обсуждения разработчиков: движок, код, архитектура, производительность, баги, билды. "
             "Принятый у русскоязычных разработчиков жаргон (деплой, пул-реквест, прод, мерж)."),
    "client": ("Встреча с партнёром / издателем",
               "деловые встречи с партнёрами, издателями, инвесторами: условия, сроки, бюджеты. Вежливый деловой "
               "стиль, минимум жаргона."),
    "casual": ("Интервью / видео / неформально",
               "интервью, видео, неформальная беседа. Живой разговорный стиль, сленг и шутки передавай русскими "
               "аналогами."),
}


def _parse_glossary(text):
    terms, topic = {}, ""
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        if line.lower().startswith("тема:"):
            topic = line.split(":", 1)[1].strip()
            continue
        if "=" in line:
            en, ru = line.split("=", 1)
            en, ru = en.strip(), ru.strip()
            if en:
                terms[en] = ru or en
    return terms, topic


def load_glossary():
    """Читает glossary.txt. Создаёт его при первом запуске; в старый файл дописывает новые термины,
    не трогая правки пользователя. Возвращает (словарь, тема)."""
    try:
        if not os.path.exists(GLOSSARY_PATH):
            with open(GLOSSARY_PATH, "w", encoding="utf-8") as f:
                f.write(DEFAULT_GLOSSARY)
        else:
            with open(GLOSSARY_PATH, "r", encoding="utf-8-sig") as f:
                text = f.read()
            if f"версия словаря: {GLOSSARY_VERSION}" not in text:
                have = {k.lower() for k in _parse_glossary(text)[0]}
                base = _parse_glossary(DEFAULT_GLOSSARY)[0]
                add = [f"{k} = {v}" for k, v in base.items() if k.lower() not in have]
                with open(GLOSSARY_PATH, "a", encoding="utf-8") as f:
                    f.write(f"\n\n# ================= ДОБАВЛЕНО ОБНОВЛЕНИЕМ\n# версия словаря: {GLOSSARY_VERSION}\n")
                    f.write("\n".join(add) + "\n")
                log(f"Словарь обновлён: добавлено {len(add)} терминов")
    except Exception:
        log_exc("Не удалось подготовить glossary.txt")
    try:
        with open(GLOSSARY_PATH, "r", encoding="utf-8-sig") as f:
            return _parse_glossary(f.read())
    except Exception:
        log_exc("Не удалось прочитать glossary.txt")
        return _parse_glossary(DEFAULT_GLOSSARY)


class Glossary:
    """Словарь с автоматической перезагрузкой. В запрос попадают только прозвучавшие термины."""

    def __init__(self, cfg):
        import re
        self.re = re
        self.cfg = cfg
        self.mtime = -1
        self.terms, self.topic, self.rx, self.lower = {}, "", None, {}
        self.check()

    def check(self):
        try:
            m = os.path.getmtime(GLOSSARY_PATH) if os.path.exists(GLOSSARY_PATH) else None
        except Exception:
            m = None
        if m is None or m != self.mtime:
            terms, self.topic = load_glossary()
            self.terms = dict(self.cfg.get("glossary") or {})
            self.terms.update(terms)
            self.lower = {k.lower(): k for k in self.terms}
            keys = sorted(self.lower, key=len, reverse=True)
            pat = "|".join(self.re.escape(k) for k in keys)
            self.rx = self.re.compile(r"(?<![\w-])(" + pat + r")(?![\w-])", self.re.I) if keys else None
            try:
                self.mtime = os.path.getmtime(GLOSSARY_PATH)
            except Exception:
                self.mtime = 0
            log(f"Словарь: {len(self.terms)} терминов")
        return self

    def names(self):
        return [k for k, v in self.terms.items() if k == v]

    def found(self, text):
        if not self.rx or not text:
            return {}
        out = {}
        for m in self.rx.finditer(text):
            k = self.lower.get(m.group(1).lower())
            if k:
                out[k] = self.terms[k]
        return out

    def stt_prompt(self):
        """Подсказка распознаванию: имена и названия в первую очередь."""
        words = self.names()[:60]
        return ("Work call at Neki about the game Spine. Names and terms: " + ", ".join(words) + ".") if words else ""

    def prompt_block(self, text=""):
        key = self.cfg.get("topic", "product")
        out = "\nТема разговора: " + TOPICS.get(key, TOPICS["product"])[1]
        if self.topic:
            out += " " + self.topic
        found = self.found(text)
        names = [k for k, v in found.items() if k == v]
        if names:
            out += "\nИмена и названия (не переводить, писать как в оригинале): " + ", ".join(names)
        hits = {k: v for k, v in found.items() if k != v}
        if hits:
            out += ("\nСловарь для этой фразы (переводи так, если слово употреблено в рабочем смысле; "
                    "в другом значении — по смыслу):\n" + "\n".join(f"{k} = {v}" for k, v in hits.items()))
        return out


class Usage:
    """Сколько звука и текста ушло в сервисы за этот запуск — для счётчика стоимости."""

    def __init__(self):
        self.lock = threading.Lock()
        self.rt_sec = self.stt_sec = 0.0
        self.tok_in = self.tok_out = 0

    def add(self, rt=0.0, stt=0.0, tin=0, tout=0):
        with self.lock:
            self.rt_sec += rt
            self.stt_sec += stt
            self.tok_in += tin
            self.tok_out += tout

    def summary(self, prices):
        with self.lock:
            cost = (self.rt_sec / 60 * prices.get("realtime_min", 0) +
                    self.stt_sec / 60 * prices.get("transcribe_min", 0) +
                    self.tok_in / 1e6 * prices.get("text_in_1m", 0) +
                    self.tok_out / 1e6 * prices.get("text_out_1m", 0))
            minutes = max(self.rt_sec, self.stt_sec) / 60
        return minutes, cost


USAGE = Usage()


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
        self.by_start = {}  # начало фразы -> номер собеседника (когда голос уже определён)

    def reset(self):
        with self.lock:
            self.centroids, self.timeline, self.by_start = [], [], {}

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
                dists = []
                for i, (c, _) in enumerate(self.centroids):
                    d = self._dist(vp, c)
                    dists.append(d)
                    if d < bd:
                        best, bd = i, d
                second = sorted(dists)[1] if len(dists) > 1 else 9e9
                # проба (первые ~1,2 с фразы) шумнее: нового собеседника по ней заводим только
                # при явном отличии (например, женский голос после мужского), иначе ждём всю фразу
                thr = self.NEW_SPEAKER * (1.0 if update else 1.45)
                if not update and best is not None and self.NEW_SPEAKER < bd <= thr:
                    if bd < second * 0.75:  # голос явно ближе к одному из известных собеседников
                        if t_start is not None:
                            self.by_start[round(t_start, 2)] = best + 1
                        return best + 1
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
            if t_start is not None:
                self.by_start[round(t_start, 2)] = spk
                if len(self.by_start) > 300:
                    for k in sorted(self.by_start)[:100]:
                        del self.by_start[k]
                if not self.timeline or self.timeline[-1][1] != spk:
                    self.timeline.append((t_start, spk))
                    self.timeline = self.timeline[-200:]
            return spk

    def spk_for_start(self, st):
        with self.lock:
            return self.by_start.get(round(st, 2))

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

    def __init__(self, rate, on_segment, on_probe=None, pause_ms=700, max_sec=12.0, min_rms=0.004,
                 on_start=None):
        self.rate = rate
        self.on_start = on_start  # голос зазвучал — сообщаем сразу
        self.on_segment = on_segment
        self.on_probe = on_probe
        self.frame = int(rate * 0.03)
        self.pause_frames = max(1, int(pause_ms / 30))
        self.soft_frames = int(min(max_sec, 9) / 0.03)  # после 9 с режем на первой паузе между словами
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
                if self.on_start:
                    self.on_start(self.t_start)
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
        long_enough = len(self.buf) >= self.soft_frames and self.silent_run >= 10  # пауза 300 мс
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
        self.paused = False  # пауза: звук никуда не отправляется и не тратит деньги

    def audio(self, x, rate):
        if self.paused:
            return
        if rate != self.rate:
            a = self.cfg["audio"]
            self.rate = rate
            self.seg = Segmenter(rate, self._segment, self._probe, a["pause_ms"],
                                 a["max_segment_sec"], a["min_rms"], on_start=self.tracker.mark_start)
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
            self.seg_q.put((audio, spk, t_start, time.time()))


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
    if code == 429 or is_billing_problem(server_message(e)):
        if is_billing_problem(server_message(e) + " " + str(e)):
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
BILLING_CODES = ("credit_balance_exhausted", "insufficient_quota", "billing", "quota")


def is_billing_problem(text):
    t = (text or "").lower()
    return any(k in t for k in BILLING_CODES) or "no credits" in t


class RealtimeSession(threading.Thread):
    """gpt-realtime-translate: звук уходит потоком, перевод приходит кусочками, пока человек говорит."""

    VOICE_RMS = 0.003  # тише этого — тишина: её не отправляем (оплачивается каждая секунда звука)
    TAIL = 3.0  # после звука ещё столько секунд шлём тишину — так просит API, чтобы закончить фразу

    def __init__(self, cfg, ui_q, status):
        super().__init__(daemon=True)
        self.cfg, self.ui_q, self.status = cfg, ui_q, status
        self.lock = threading.Lock()
        self.buf = []
        self.last_audio = 0.0  # когда последний раз звучал звук (не тишина)
        self.stopped = threading.Event()
        self.wake = threading.Event()  # «Продолжить» после пустого счёта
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
        loud = len(x24) and float(np.sqrt(np.mean(x24 * x24))) > self.VOICE_RMS
        now = time.time()
        with self.lock:
            if loud:
                self.last_audio = now
            if now - self.last_audio < self.TAIL:
                self.buf.append(x24)
            else:
                self.buf = []  # тишина (например, видео на паузе) — не отправляем и не платим

    def stop(self):
        self.stopped.set()
        self.wake.set()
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
        """Каждые 100 мс отправляет накопленный звук. Тишину дольше 3 с не отправляет."""
        while not self.stopped.is_set() and self.ws is ws:
            time.sleep(0.1)
            with self.lock:
                chunks, self.buf = self.buf, []
            if not chunks:
                continue
            pcm = np.concatenate(chunks)
            try:
                ws.send(json.dumps({"type": "session.input_audio_buffer.append",
                                    "audio": base64.b64encode(to_pcm16(pcm)).decode("ascii")}))
                USAGE.add(rt=len(pcm) / RT_SR)
            except Exception:
                return

    def _wait(self, seconds):
        """Ждём перед новой попыткой; «Продолжить» в меню прерывает ожидание."""
        self.wake.clear()
        self.wake.wait(seconds)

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
            billing = False
            got_text = False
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
                        if not got_text:
                            got_text, backoff = True, 2  # соединение рабочее — сбрасываем паузу между попытками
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
                        elif is_billing_problem(code + " " + msg):
                            billing = True
                        elif code == "session_expired":
                            backoff = 0  # сессия длится не больше 60 минут — сразу открываем новую
                        else:
                            self.status(f"OpenAI: {msg[:110] or code}", True)
                    elif t == "session.closed":
                        raise ConnectionError("сессия закрыта")
            except Exception as e:
                if self.stopped.is_set():
                    break
                code = http_code(e)
                if code == 401:
                    self.status(friendly_error(e), True)
                    self.ui_q.put(("need_key",))
                    return
                if billing or is_billing_problem(str(e)) or code == 429 and is_billing_problem(server_message(e)):
                    log("Синхронный перевод: на счёте нет денег — ждём пополнения")
                    self.status("на счёте OpenAI нет денег — пополните Billing, потом меню → «Продолжить»", True)
                    self.ui_q.put(("billing",))
                    self._wait(600)
                    continue
                if backoff == 0:
                    log("Синхронный перевод: сессия истекла (60 минут) — открываю новую")
                    backoff = 2
                    continue
                log_exc("Синхронный перевод: ошибка")
                self.status(f"{friendly_error(e)} — переподключение через {backoff} с", True)
                self._wait(backoff)
                backoff = min(backoff * 2, 60)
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
    "разговорную речь для субтитров.\n"
    "Правила:\n"
    "1. Передавай смысл и интонацию, а не слова. Пиши так, как это естественно сказал бы "
    "русскоязычный человек в такой же ситуации.\n"
    "2. Идиомы, сленг, шутки и ругательства — русскими аналогами того же тона, не дословно и не "
    "транслитом. Примеры: \"I'll take it\" → \"Засчитано\" / \"Принимается\"; \"I'll pass\" → "
    "\"Пропущу\"; \"bollocks\" → \"фигня\" / \"чёрт\"; \"no way\" → \"да ладно\" / \"не может быть\"; "
    "\"makes sense\" → \"логично\" / \"понятно\"; \"let's circle back\" → \"вернёмся к этому позже\".\n"
    "3. Междометия (um, uh, like, you know) и повторы опускай, если они не несут смысла.\n"
    "4. Имена, названия, числа и даты сохраняй точно.\n"
    "5. Фраза может быть началом или продолжением предыдущей и распознана с ошибками — опирайся "
    "на контекст, восстанавливай очевидный смысл, переводи так, чтобы склеивалось с предыдущим.\n"
    "6. Выводи только перевод последней фразы, без пояснений и кавычек."
)


class LocalEngine:
    name = ENGINE_NAMES["local"]

    def __init__(self, cfg, status, glossary=None):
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
        self.gl = glossary or Glossary(cfg)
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
        for en, ru in self.gl.check().terms.items():
            out = out.replace(en, ru)
        return out


class YandexEngine:
    name = ENGINE_NAMES["yandex"]

    def __init__(self, cfg, status, glossary=None):
        import requests
        y = cfg["yandex"]
        if not y["api_key"] or not y["folder_id"]:
            raise RuntimeError("впишите yandex.api_key и yandex.folder_id в config.json")
        self.rq = requests.Session()
        self.rq.headers["Authorization"] = f"Api-Key {y['api_key']}"
        self.folder = y["folder_id"]
        self.gl = glossary or Glossary(cfg)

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
        terms = self.gl.check().terms
        if terms:
            body["glossaryConfig"] = {"glossaryData": {"glossaryPairs": [
                {"sourceText": k, "translatedText": v} for k, v in terms.items()]}}
        r = self.rq.post("https://translate.api.cloud.yandex.net/translate/v2/translate",
                         json=body, timeout=20)
        r.raise_for_status()
        return r.json()["translations"][0]["text"]


class OpenAIEngine:
    name = ENGINE_NAMES["openai"]
    STT_PREF = ["gpt-transcribe", "gpt-4o-mini-transcribe", "gpt-4o-transcribe", "whisper-1"]
    TR_PREF = ["gpt-5.5", "gpt-5.4", "gpt-6-luna", "gpt-5.4-mini", "gpt-5-mini", "gpt-4.1-mini", "gpt-4o-mini"]

    def __init__(self, cfg, status, glossary=None):
        import requests
        kp = key_problem(cfg)
        if kp:
            raise RuntimeError(kp)
        o = cfg["openai"]
        self.rq = requests.Session()
        self.rq.headers["Authorization"] = f"Bearer {o['api_key']}"
        self.base = o["base_url"].rstrip("/")
        self.glossary = glossary or Glossary(cfg)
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
        self.prompt_ok = True
        self.prev_en = ""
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
            data = {"model": self.stt_model, "language": "en"}
            hint = self.glossary.check().stt_prompt()
            if self.prev_en:  # конец предыдущей фразы — чтобы распознавание не теряло связность
                hint = (hint + " Previous: " + self.prev_en[-200:]).strip()
            if hint and self.prompt_ok:
                data["prompt"] = hint
            r = self.rq.post(f"{self.base}/audio/transcriptions",
                             files={"file": ("a.wav", wav, "audio/wav")}, data=data, timeout=30)
            if r.status_code == 400 and "prompt" in r.text.lower() and self.prompt_ok:
                self.prompt_ok = False  # модель не принимает подсказку — шлём без неё
                continue
            if r.status_code in (400, 403, 404) and is_model_error(r.text) and len(self.stt_candidates) > 1:
                log(f"Модель распознавания {self.stt_model} недоступна: {r.text[:200]}")
                self.stt_candidates = self.stt_candidates[1:]
                self.stt_model = self.stt_candidates[0]
                continue
            r.raise_for_status()
            USAGE.add(stt=len(audio) / SR)
            text = r.json().get("text", "").strip()
            if text:
                self.prev_en = text
            return text

    def translate(self, text, context):
        ctx_en = " ".join(e for e, _ in context[-2:])
        sys_msg = TRANSLATE_PROMPT + self.glossary.check().prompt_block(text + " " + ctx_en)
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
            j = r.json()
            u = j.get("usage") or {}
            USAGE.add(tin=int(u.get("prompt_tokens", 0) or 0), tout=int(u.get("completion_tokens", 0) or 0))
            return j["choices"][0]["message"]["content"].strip()
        r.raise_for_status()
        raise RuntimeError("не нашлось доступной модели перевода")


PHRASE_ENGINES = {"local": LocalEngine, "yandex": YandexEngine, "openai": OpenAIEngine}


# ================================================================ управление режимами
class Controller(threading.Thread):
    """Запускает выбранный режим и переводит фразы в режимах «по фразам»."""

    def __init__(self, cfg, seg_q, ui_q, router):
        super().__init__(daemon=True)
        self.cfg, self.seg_q, self.ui_q, self.router = cfg, seg_q, ui_q, router
        self.glossary = Glossary(cfg)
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
        self.ui_q.put(("polish", False))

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
            self._start_polish()
            return
        try:
            self.engine = PHRASE_ENGINES[key](self.cfg, self.status, self.glossary)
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

    def _start_polish(self):
        """Фоновое распознавание английского в синхронном режиме (для помощника и стенограммы);
        перевод фраз — только если включён «аккуратный перевод в стенограмму». Нет сети — повтор через 30 с."""
        try:
            self.engine = OpenAIEngine(self.cfg, lambda *a, **k: None, self.glossary)
            self.history = []
            self.router.by_phrase = True
            self.ui_q.put(("polish", True))
        except Exception:
            log_exc("Уточнение перевода не запустилось — пока работаем только синхронно")
            self.polish_retry_at = time.time() + 30

    def run(self):
        from collections import deque
        from concurrent.futures import ThreadPoolExecutor
        self.pool = ThreadPoolExecutor(max_workers=3)  # фразы распознаются параллельно
        self.pending = deque()
        self.cv = threading.Condition()
        threading.Thread(target=self._translate_loop, daemon=True).start()
        while True:
            with self.lock:
                key = self.want
                need = key and (key != self.active or self.restart) and time.time() >= self.retry_at
                self.restart = False if need else self.restart
            if need:
                self._activate(key)
            elif key is None and self.active:
                self._stop_current()
            elif self.active == "realtime" and self.engine is None and \
                    time.time() >= getattr(self, "polish_retry_at", 0) and not key_problem(self.cfg):
                self._start_polish()
            try:
                audio, spk, t_start, t_end = self.seg_q.get(timeout=0.3)
            except queue.Empty:
                continue
            eng = self.engine
            if not eng:
                continue
            fut = self.pool.submit(eng.stt, audio)
            with self.cv:
                self.pending.append((fut, eng, spk, t_start, t_end))
                self.cv.notify()

    def _translate_loop(self):
        """Переводит распознанные фразы строго по порядку — так каждая видит контекст предыдущих."""
        while True:
            with self.cv:
                while not self.pending:
                    self.cv.wait()
                fut, eng, spk, t_start, t_end = self.pending[0]
            try:
                en = fut.result()
            except Exception as e:
                en = None
                self._fail(e)
            with self.cv:
                self.pending.popleft()
            if en is None or eng is not self.engine:
                continue
            log(f"EN: {en!r}")
            if en.lower().strip() in HALLUCINATIONS:
                continue
            self.ui_q.put(("en_seg", spk, en, t_start, t_end))
            if self.active == "realtime" and not self.cfg.get("polish_transcript"):
                continue  # английский нужен помощнику; перевод уже идёт синхронно
            try:
                ru = eng.translate(en, self.history[-6:])
                self.history = (self.history + [(en, ru)])[-20:]
                self.ui_q.put(("line", spk, ru, en, time.time() - t_end, t_start, t_end))
            except Exception as e:
                self._fail(e)

    def _fail(self, e):
        log_exc("Ошибка распознавания/перевода")
        if self.active == "realtime":
            return  # уточнение не удалось — остаётся черновик синхронного перевода
        self.status(friendly_error(e), True)
        if http_code(e) == 401:
            with self.lock:
                self.want = None
            self.ui_q.put(("need_key",))


# ================================================================ строки субтитров
class Roll:
    """Бегущие субтитры: текст синхронного перевода только дописывается, ничего не заменяется.
    Новый абзац — при смене собеседника (на границе предложения) или после паузы."""

    ENDS = (".", "?", "!", "…")
    PAUSE = 2.5  # пауза в переводе, после которой начинаем новую строку
    PARA_CHARS = 200  # после стольких символов новый абзац начинается на ближайшем конце предложения

    def __init__(self, cfg, tracker, transcript):
        self.cfg, self.tracker, self.transcript = cfg, tracker, transcript
        self.paras = []  # dict(spk, text, t0, os, done)
        self.last_delta = 0.0
        self.lag = 1.5
        self.pending_spk, self.pending_t = None, 0.0
        self.out = []  # что дорисовать в окне: ("new", абзац) / ("text", кусок)
        self.hold = None  # первые слова нового абзаца ждут, пока определится голос: [t, текст, начало фразы]

    def cur(self):
        return self.paras[-1] if self.paras and not self.paras[-1]["done"] else None

    def _spk_line(self, t0):
        if not self.cfg["ui"]["speakers"]:
            return None
        st = self.tracker.last_start_before(t0 - 0.3)
        return (self.tracker.speaker_at(st + 0.01) if st is not None else None) or \
            self.tracker.speaker_at(t0 - self.lag) or self.tracker.speaker_at(t0)

    def _measure_lag(self, t):
        st = self.tracker.last_start_before(t - 0.2)
        if st is not None and 0.3 < t - st < 6:
            self.lag = 0.7 * self.lag + 0.3 * (t - st)

    def _start(self, spk, t):
        self.finish()
        st = self.tracker.last_start_before(t - 0.3)
        self.next_id = getattr(self, "next_id", 0) + 1
        p = {"spk": spk, "text": "", "t0": t, "t1": t, "os": st if st is not None else t - 2, "done": False,
             "id": self.next_id}
        self.paras.append(p)
        if len(self.paras) > 400:
            self.paras = self.paras[-300:]
        self.pending_spk = None
        self.out.append(("new", p))
        return p

    def delta(self, text, t):
        if t - self.last_delta > 1.2:
            self._measure_lag(t)
        c = self.cur()
        if c is not None and self.cfg["ui"]["speakers"]:
            spk = self.tracker.change_after(c["os"] + 0.5, t - 0.5)
            if spk is not None and spk != c["spk"] and spk != self.pending_spk:
                self.pending_spk, self.pending_t = spk, t
            if self.pending_spk is not None and c["text"].strip() and \
                    (c["text"].rstrip().endswith(self.ENDS) or t - self.pending_t > 2.5):
                c = self._start(self.pending_spk, t)
        # длинный монолог: новый абзац на конце предложения (каждые ~2–3 предложения или после паузы)
        if c is not None and self.pending_spk is None and c["text"].rstrip().endswith(self.ENDS) and \
                (len(c["text"]) > self.PARA_CHARS or t - self.last_delta > 1.2):
            c = self._start(c["spk"], t)
        if c is None:
            if self.hold is not None:
                self.hold[1] += text
                self.last_delta = t
                self._release(t)
                return
            if self.pending_spk is None and self.cfg["ui"]["speakers"]:
                st = self.tracker.last_start_before(t - 0.3)
                if st is not None and self.tracker.spk_for_start(st) is None and t - st < 3:
                    self.hold = [t, text, st]  # голос ещё определяется — подождём до 1,5 с
                    self.last_delta = t
                    return
            c = self._start(self.pending_spk if self.pending_spk is not None else self._spk_line(t), t)
        if not c["text"]:
            text = text.lstrip()
        if not text:
            return
        c["text"] += text
        c["t1"] = t
        self.last_delta = t
        self.out.append(("text", text))

    def _release(self, now, force=False):
        """Отпускает придержанные слова, когда голос определился (или прошла секунда)."""
        if self.hold is None:
            return
        t0, text, st = self.hold
        spk = self.tracker.spk_for_start(st)
        if spk is None and not force and now - t0 < 1.5:
            return
        self.hold = None
        p = self._start(spk, t0)  # голос так и не определился — лучше без подписи, чем с неверной
        text = text.lstrip()
        if text:
            p["text"] = text
            self.out.append(("text", text))

    def add_full(self, spk, ru):
        """Целая фраза (режимы «по фразам»)."""
        p = self._start(spk, time.time())
        p["text"] = ru.strip()
        p["no_write"] = True  # в стенограмму фразу пишет окно — вместе с английским
        self.out.append(("text", p["text"]))
        self.finish()

    def finish(self, write=True):
        if self.hold is not None:
            self._release(time.time(), force=True)
        c = self.cur()
        if c is None:
            return
        c["done"] = True
        polished = self.cfg["engine"] == "realtime" and self.cfg.get("polish_transcript")
        if write and not polished and c["text"].strip() and not c.get("no_write"):
            self.transcript.write({"spk": c["spk"], "ru": c["text"].strip(), "en": ""})

    def tick(self, now):
        self._release(now)
        c = self.cur()
        if c is not None and c["text"].strip() and now - self.last_delta > self.PAUSE:
            self.finish()

    def clear(self):
        self.finish()
        self.paras, self.out, self.hold = [], [], None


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
            if line.get("ru"):
                self.f.write(f"[{ts}] RU {who}{line['ru']}\n")
            self.f.write("\n")
            self.f.flush()
        except Exception:
            log_exc("Не удалось записать стенограмму")


# ================================================================ окно субтитров
THEMES = {
    "dark": {"bg": "#111315", "text": "#ffffff", "old": "#9aa1a8", "draft": "#c3c9cf", "draft_old": "#848b92",
             "en": "#727a82", "meta": "#737b83", "dim": "#4c535a", "err": "#ff6b5e", "time": "#5c646b",
             "spk": {1: "#5fb3ff", 2: "#ffb547", 3: "#7ddc8a", 4: "#ff7fb0"}},
    "light": {"bg": "#f6f6f4", "text": "#111315", "old": "#5b6269", "draft": "#3f464c", "draft_old": "#8a9097",
              "en": "#80868c", "meta": "#6b7177", "dim": "#a9aeb3", "err": "#c0392b", "time": "#9aa0a6",
              "spk": {1: "#1f6fd1", 2: "#b86400", 3: "#2e8b3e", 4: "#c2306f"}},
}
LAYOUT_NAMES = {"cinema": "Кино — субтитры снизу по центру", "feed": "Лента — панель у края экрана",
                "line": "Строка — тонкая полоса"}
DOCKS = {"cinema": [("bottom", "Снизу"), ("top", "Сверху"), ("free", "Свободно (перетаскивать мышью)")],
         "feed": [("right", "Справа"), ("left", "Слева"), ("free", "Свободно (перетаскивать мышью)")],
         "line": [("top", "Сверху"), ("bottom", "Снизу")]}
HOTKEYS = [("toggle", 0x48, "Ctrl+Alt+H", "скрыть / показать субтитры"),
           ("pause", 0x50, "Ctrl+Alt+P", "пауза перевода (деньги не тратятся)"),
           ("clear", 0x58, "Ctrl+Alt+X", "очистить субтитры"),
           ("settings", 0x53, "Ctrl+Alt+S", "настройки"),
           ("reply", 0x52, "Ctrl+Alt+R", "подсказать ответ"),
           ("chat", 0x4D, "Ctrl+Alt+M", "сообщение в чат (по-русски → английский в буфере)"),
           ("missed", 0x57, "Ctrl+Alt+W", "что я пропустила (последние 5 минут)")]

def work_area(root):
    """Область экрана без панели задач."""
    if sys.platform == "win32":
        try:
            import ctypes
            from ctypes import wintypes
            r = wintypes.RECT()
            ctypes.windll.user32.SystemParametersInfoW(0x30, 0, ctypes.byref(r), 0)  # SPI_GETWORKAREA
            if r.right > r.left and r.bottom > r.top:
                return r.left, r.top, r.right - r.left, r.bottom - r.top
        except Exception:
            pass
    return 0, 0, root.winfo_screenwidth(), root.winfo_screenheight()


WIN_PAL = {  # окна настроек и помощника — в стиле Windows 11
    "dark": {"bg": "#1c1c1c", "card": "#2b2b2b", "fg": "#f3f3f3", "text2": "#d0d0d0", "muted": "#9a9a9a",
             "accent": "#57c8ff", "say": "#e0b84f", "border": "#3a3a3a"},
    "light": {"bg": "#fafafa", "card": "#ffffff", "fg": "#1b1b1b", "text2": "#3a3a3a", "muted": "#6e6e6e",
              "accent": "#005fb8", "say": "#8a6200", "border": "#d6d6d6"},
}


def win_pal(cfg):
    return WIN_PAL.get(cfg["ui"].get("theme", "dark"), WIN_PAL["dark"])


def apply_window_theme(root, cfg):
    """Современная тема для окон (Sun Valley, как в Windows 11); если её нет — системная."""
    mode = "dark" if cfg["ui"].get("theme", "dark") == "dark" else "light"
    try:
        import sv_ttk
        from tkinter import ttk
        sv_ttk.set_theme(mode, root)
        pal = win_pal(cfg)
        st = ttk.Style(root)
        # фон панелей задаём явно — иначе в некоторых сборках вкладки остаются светлыми
        for k in (".", "TFrame", "TLabel", "TNotebook", "TCheckbutton", "TRadiobutton"):
            st.configure(k, background=pal["bg"])
        for k in ("TLabel", "TCheckbutton", "TRadiobutton"):
            st.configure(k, foreground=pal["fg"])
        return True
    except Exception:
        try:
            from tkinter import ttk
            st = ttk.Style(root)
            st.theme_use("vista" if "vista" in st.theme_names() else "clam")
        except Exception:
            pass
        return False


def style_toplevel(win, cfg):
    """Фон окна и тёмная полоса заголовка в Windows 10/11."""
    pal = win_pal(cfg)
    try:
        win.configure(bg=pal["bg"])
    except Exception:
        pass
    if sys.platform == "win32":
        try:
            import ctypes
            win.update_idletasks()
            hwnd = ctypes.windll.user32.GetParent(win.winfo_id())
            val = ctypes.c_int(1 if cfg["ui"].get("theme", "dark") == "dark" else 0)
            for attr in (20, 19):  # DWMWA_USE_IMMERSIVE_DARK_MODE (новые и старые сборки)
                if ctypes.windll.dwmapi.DwmSetWindowAttribute(hwnd, attr, ctypes.byref(val), ctypes.sizeof(val)) == 0:
                    break
        except Exception:
            pass


class Hotkeys(threading.Thread):
    """Горячие клавиши, которые работают поверх любой программы (только Windows)."""

    def __init__(self, ui_q):
        super().__init__(daemon=True)
        self.ui_q = ui_q

    def run(self):
        if sys.platform != "win32":
            return
        try:
            import ctypes
            from ctypes import wintypes
            user32 = ctypes.windll.user32
            ok = []
            for i, (name, vk, label, _) in enumerate(HOTKEYS, start=1):
                if user32.RegisterHotKey(None, i, 0x0002 | 0x0001 | 0x4000, vk):  # Ctrl+Alt, без повтора
                    ok.append(label)
                else:
                    log(f"Горячая клавиша {label} занята другой программой")
            log("Горячие клавиши: " + ", ".join(ok))
            msg = wintypes.MSG()
            while user32.GetMessageW(ctypes.byref(msg), None, 0, 0) > 0:
                if msg.message == 0x0312 and 1 <= msg.wParam <= len(HOTKEYS):  # WM_HOTKEY
                    self.ui_q.put(("hotkey", HOTKEYS[msg.wParam - 1][0]))
        except Exception:
            log_exc("Горячие клавиши не включились")


class Overlay:
    def __init__(self, cfg, ctl, ui_q, tracker, router):
        import tkinter as tk
        import tkinter.font as tkfont
        self.tk, self.tkfont = tk, tkfont
        self.cfg, self.ctl, self.ui_q, self.tracker, self.router = cfg, ctl, ui_q, tracker, router
        self.transcript = Transcript(cfg)
        self.roll = Roll(cfg, tracker, self.transcript)
        self.en_segs = []  # английский оригинал фраз: (собеседник, текст, начало, конец)
        self.assistant = Assistant(cfg, ctl.glossary)
        self._assist = None
        self.names = {}  # номер собеседника -> имя, которое вписала пользовательница
        self.dev, self.last_level_t = "", 0.0
        self.status_text, self.status_important = "", False
        self.hidden = False
        self._key_win = self._settings = None
        self._drag = None
        self.feed_follow = True

        if sys.platform == "win32":
            try:  # чёткий текст на экранах с масштабированием
                import ctypes
                ctypes.windll.shcore.SetProcessDpiAwareness(1)
            except Exception:
                pass
        r = self.root = tk.Tk()
        r.title("Субтитры EN→RU")
        r.report_callback_exception = lambda *a: log("Ошибка в окне:\n" + "".join(
            __import__("traceback").format_exception(*a)))
        r.overrideredirect(True)
        r.attributes("-topmost", True)
        self.family = self._pick_family()
        apply_window_theme(r, cfg)
        self.build()

        r.after(100, self.poll)
        r.after(1000, self.watchdog)
        r.after(2000, self.update_cost)
        if cfg["engine"] in ("realtime", "openai") and key_problem(cfg):
            r.after(800, self.ask_key)
        if CFG_PROBLEM:
            self.set_status(CFG_PROBLEM, True)

    # ------------------------------------------------------------ оформление
    @property
    def th(self):
        return THEMES.get(self.cfg["ui"]["theme"], THEMES["dark"])

    def _pick_family(self):
        fams = set(self.tkfont.families())
        for f in ("Segoe UI Variable Text", "Segoe UI", "Inter", "Arial", "DejaVu Sans"):
            if f in fams:
                return f
        return "TkDefaultFont"

    def spk_name(self, spk):
        return self.names.get(spk) or f"Собеседник {spk}"

    def build(self):
        """(Пере)строит окно под выбранный вид. Во время работы окно не меняет размер."""
        tk, u, th = self.tk, self.cfg["ui"], self.th
        for w in self.root.winfo_children():
            if not isinstance(w, tk.Toplevel):
                w.destroy()
        r = self.root
        r.configure(bg=th["bg"])
        r.attributes("-alpha", max(0.4, min(1.0, float(u["opacity"]))))
        layout = u["layout"]
        f = self.family
        self.fs = int(u["font_size"]) if layout != "feed" else max(11, int(int(u["font_size"]) * 0.75))
        self.meta_font = (f, 9)

        bar = self.bar = tk.Frame(r, bg=th["bg"])
        bar.pack(fill="x", side="bottom")
        self.st = tk.Label(bar, bg=th["bg"], fg=th["meta"], anchor="w", font=self.meta_font)
        self.st.pack(side="left", padx=(18, 6), pady=(0, 4), fill="x", expand=True)
        self.grip = None
        if self.dock() == "free":
            self.grip = tk.Label(bar, text="◢", bg=th["bg"], fg=th["dim"], font=(f, 10))
            for cur in ("size_nw_se", "bottom_right_corner", "sizing"):
                try:
                    self.grip.configure(cursor=cur)
                    break
                except tk.TclError:
                    pass
            self.grip.pack(side="right", padx=(4, 4))
            self.grip.bind("<ButtonPress-1>", self.start_resize)
            self.grip.bind("<B1-Motion>", self.resize)
            self.grip.bind("<ButtonRelease-1>", self.end_drag)
            self.grip.bind("<Button-3>", self.menu)
        self.au = tk.Label(bar, bg=th["bg"], fg=th["meta"], anchor="e", font=self.meta_font)
        self.au.pack(side="right", padx=(0, 14), pady=(0, 4))

        body = tk.Frame(r, bg=th["bg"])
        body.pack(fill="both", expand=True, side="top")
        self.pady = 8
        self.text = tk.Text(body, bg=th["bg"], fg=th["old"], bd=0, highlightthickness=0, wrap="word",
                            padx=20, pady=self.pady, cursor="arrow", takefocus=0, font=(f, self.fs),
                            spacing1=0, spacing2=0, spacing3=0)
        if layout == "feed":
            sb = tk.Scrollbar(body, command=self._feed_scroll, width=10)
            sb.pack(side="right", fill="y")
            self.text.configure(yscrollcommand=sb.set)
        self.text.pack(fill="both", expand=True, side="left")
        self.text.bind("<MouseWheel>", self._wheel_scroll)
        self.text.bind("<Button-4>", lambda e: self._wheel_scroll(e, -1))
        self.text.bind("<Button-5>", lambda e: self._wheel_scroll(e, 1))
        self._style_text()

        for w in (r, bar, body, self.text, self.st, self.au):
            w.bind("<ButtonPress-1>", self.start_drag)
            w.bind("<B1-Motion>", self.drag)
            w.bind("<ButtonRelease-1>", self.end_drag)
            w.bind("<Button-3>", self.menu)
            w.bind("<Double-Button-1>", lambda e: "break")
            w.bind("<Triple-Button-1>", lambda e: "break")
            w.bind("<Control-MouseWheel>", self.ctrl_wheel)
        self.place()
        self._show_status()
        self.show_level(0.0)
        self.redraw()

    def _style_text(self):
        """Один шрифт и один размер для всего текста; прошлое отличается только цветом."""
        t, u, th, f = self.text, self.cfg["ui"], self.th, self.family
        fs = self.fs
        self.gap = int(fs * 0.35 * float(u["spacing"]))  # межстрочный интервал — одинаковый у всех строк
        t.configure(spacing1=self.gap, spacing2=self.gap)
        t.tag_configure("old", foreground=th["old"])
        t.tag_configure("cur", foreground=th["text"])
        t.tag_configure("hint", foreground=th["dim"])
        # отступ между абзацами — только в «Ленте» (в «Кино» строки должны быть одной высоты)
        t.tag_configure("pstart", spacing1=self.gap + (int(fs * 0.7) if u["layout"] == "feed" else 0))
        for i, col in th["spk"].items():
            t.tag_configure(f"name{i}", foreground=col, font=(f, fs, "bold"))
        t.tag_raise("cur")
        self._para_first = False

    def line_px(self):
        return self.tkfont.Font(family=self.family, size=self.fs).metrics("linespace") + self.gap

    def rows(self):
        u = self.cfg["ui"]
        return 1 if u["layout"] == "line" else max(1, int(u["rows"]))

    # ------------------------------------------------------------ размещение
    def dock(self):
        u = self.cfg["ui"]
        return u.get(f"dock_{u['layout']}", "free")

    def _fixed_height(self):
        """Высота ровно под N строк текста — без обрезанных строк сверху."""
        self.root.update_idletasks()
        bar_h = self.bar.winfo_reqheight()
        return self.rows() * self.line_px() + 2 * self.pady + bar_h

    def place(self):
        u = self.cfg["ui"]
        lay, dock = u["layout"], self.dock()
        X, Y, W, H = work_area(self.root)
        free = (u.get("free") or {}).get(lay)
        if lay == "cinema":
            w = int(W * max(30, min(100, int(u["cinema_width"]))) / 100)
            h = self._fixed_height()
            x = X + (W - w) // 2
            y = Y + 24 if dock == "top" else Y + H - h - 24
        elif lay == "feed":
            w = int(max(260, min(W // 2, int(u["feed_width"]))))
            h = H
            x = X if dock == "left" else X + W - w
            y = Y
        else:
            w, h = W, self._fixed_height()
            x = X
            y = Y if dock == "top" else Y + H - h
        if dock == "free" and free:
            x, y, w, _h = free
            h = h if lay != "feed" else _h  # высоту «Кино» и «Строки» задаёт число строк
            x = max(X - w + 80, min(x, X + W - 80))
            y = max(Y, min(y, Y + H - 40))
        self.root.geometry(f"{int(w)}x{int(h)}+{int(x)}+{int(y)}")

    # ------------------------------------------------------------ отрисовка: только дописываем
    def _pad(self):
        """Пустые строки сверху, чтобы первые слова появлялись внизу плашки."""
        n = self.rows() if self.cfg["ui"]["layout"] != "feed" else 60
        self.text.insert("end", "\n" * max(0, n - 1))

    def redraw(self):
        """Полная перерисовка — только при смене настроек, очистке или переименовании."""
        t = self.text
        t.configure(state="normal")
        t.delete("1.0", "end")
        self._pad()
        self._prev_spk = None
        paras = self.roll.paras[-300:]
        if not paras:
            t.insert("end", "Жду английскую речь…", ("hint",))
            self._hint = True
        else:
            self._hint = False
            for p in paras:
                self._new_para(p, live=False)
                tags = (("old", "cur") if p is paras[-1] and not p["done"] else ("old",)) + (self._pid,)
                t.insert("end", p["text"], tags + (("pstart",) if self._para_first else ()))
                self._para_first = False
        t.configure(state="disabled")
        t.see("end")
        self.feed_follow = True

    def _new_para(self, p, live=True):
        t = self.text
        if getattr(self, "_hint", False):
            t.delete("end-1c linestart", "end-1c")  # убираем «Жду английскую речь…»
            self._hint = False
        t.tag_remove("cur", "1.0", "end")  # прошлые реплики — только приглушаем цвет, без сдвигов
        if t.get("end-2c", "end-1c") not in ("\n", ""):
            t.insert("end", "\n")
        spk = p.get("spk")
        self._para_first = True
        self._pid = f"pid{p.get('id', 0)}"
        if self.cfg["ui"]["speakers"] and spk and spk != self._prev_spk:
            t.insert("end", self.spk_name(spk) + "   ", (f"name{spk}", f"spkname{spk}", "pstart"))
            self._para_first = False
        self._prev_spk = spk if spk else self._prev_spk

    def apply_roll(self):
        """Дорисовывает новые куски перевода в конец текста."""
        if not self.roll.out:
            return
        t = self.text
        t.configure(state="normal")
        for kind, val in self.roll.out:
            if kind == "new":
                self._new_para(val)
            else:
                t.insert("end", val, ("old", "cur", self._pid, "pstart") if self._para_first else ("old", "cur", self._pid))
                self._para_first = False
        self.roll.out = []
        lines = int(t.index("end-1c").split(".")[0])
        if lines > 3000:  # очень длинный звонок — убираем самое старое
            t.delete("1.0", f"{lines - 2000}.0")
        t.configure(state="disabled")
        if self.cfg["ui"]["layout"] != "feed" or self.feed_follow:
            t.see("end")

    def render(self):
        self.apply_roll()

    # ------------------------------------------------------------ лента: прокрутка
    def _feed_scroll(self, *args):
        self.text.yview(*args)
        self.feed_follow = self.text.yview()[1] >= 0.999

    def _wheel_scroll(self, e, direction=None):
        if self.cfg["ui"]["layout"] != "feed":
            return "break"
        step = direction if direction is not None else (-1 if e.delta > 0 else 1)
        self.text.yview_scroll(step * 3, "units")
        self.feed_follow = self.text.yview()[1] >= 0.999
        return "break"

    # ------------------------------------------------------------ статус, звук, стоимость
    def set_status(self, text, important=False):
        self.status_text, self.status_important = text, important
        self._show_status()

    def _show_status(self):
        if self.router.paused:
            txt, imp = "ПАУЗА — перевод остановлен, деньги не тратятся (Ctrl+Alt+P)", True
        else:
            txt = self.status_text or ENGINE_NAMES.get(self.cfg["engine"], "")
            imp = self.status_important
            mins, cost = USAGE.summary(self.cfg.get("prices", {}))
            if not imp and mins >= 0.05:
                m_txt = f"{mins:.1f}" if mins < 10 else f"{mins:.0f}"
                txt += f"  ·  {m_txt} мин  ·  ≈ ${cost:.2f}"
        try:
            self.st.configure(text=txt, fg=self.th["err"] if imp else self.th["meta"])
        except Exception:
            pass

    def update_cost(self):
        self._show_status()
        self.root.after(3000, self.update_cost)

    def show_level(self, v):
        n = sum(v > t for t in (0.002, 0.006, 0.015, 0.04, 0.1))
        name = self.dev if len(self.dev) <= 24 else self.dev[:23] + "…"
        try:
            self.au.configure(text=(f"{name}  " if name else "") + "●" * n + "○" * (5 - n),
                              fg=self.th["meta"] if n else self.th["dim"])
        except Exception:
            pass

    def watchdog(self):
        if self.dev and time.time() - self.last_level_t > 3:
            try:
                self.au.configure(text=f"{self.dev[:24]} · тишина", fg=self.th["dim"])
            except Exception:
                pass
        self.root.after(1000, self.watchdog)

    # ------------------------------------------------------------ мышь: перемещение, размер, имена
    def start_drag(self, e):
        self._drag = (e.x_root, e.y_root, self.root.winfo_x(), self.root.winfo_y(), e)
        return "break"

    def drag(self, e):
        if not self._drag or self.dock() != "free":
            return "break"
        x0, y0, wx, wy, _ = self._drag
        self.root.geometry(f"+{wx + e.x_root - x0}+{wy + e.y_root - y0}")
        return "break"

    def end_drag(self, e=None):
        if self._drag and e is not None:
            x0, y0, _, _, e0 = self._drag
            if abs(e.x_root - x0) < 4 and abs(e.y_root - y0) < 4:
                self._click(e0)  # это был щелчок, а не перетаскивание
        self._drag = None
        if self.dock() == "free":
            self.root.update_idletasks()
            X, Y, W, H = work_area(self.root)
            w, h = self.root.winfo_width(), self.root.winfo_height()
            x = max(X - w + 80, min(self.root.winfo_x(), X + W - 80))  # не даём уехать за экран
            y = max(Y, min(self.root.winfo_y(), Y + H - 40))
            self.root.geometry(f"+{x}+{y}")
            u = self.cfg["ui"]
            u.setdefault("free", {})[u["layout"]] = [x, y, w, h]
            save_cfg(self.cfg)
        return "break"

    def _click(self, e):
        """Щелчок по имени собеседника — переименовать; по тексту — «Что это значит?»."""
        spk, pid = None, None
        if self.text is not None and e.widget is self.text:
            idx = self.text.index(f"@{e.x},{e.y}")
            for tag in self.text.tag_names(idx):
                if tag.startswith("spkname"):
                    spk = int(tag[7:])
                elif tag.startswith("pid"):
                    pid = int(tag[3:])
        if spk:
            self.rename(spk)
        elif pid:
            para = next((p for p in self.roll.paras if p.get("id") == pid), None)
            if para and para["text"].strip():
                ExplainWindow(self, para)

    def start_resize(self, e):
        self._rs = (e.x_root, e.y_root, self.root.winfo_width(), self.root.winfo_height())
        return "break"

    def resize(self, e):
        x0, y0, w0, h0 = self._rs
        w, h = max(300, w0 + e.x_root - x0), max(70, h0 + e.y_root - y0)
        if self.cfg["ui"]["layout"] == "cinema":
            h = h0  # в «Кино» уголок меняет ширину, высота — по числу реплик
        self.root.geometry(f"{w}x{h}+{self.root.winfo_x()}+{self.root.winfo_y()}")
        return "break"

    def ctrl_wheel(self, e):
        self.set_ui("font_size", max(12, min(72, int(self.cfg["ui"]["font_size"]) + (2 if e.delta > 0 else -2))))
        return "break"

    # ------------------------------------------------------------ настройки
    def set_ui(self, key, value, rebuild=True):
        self.cfg["ui"][key] = value
        save_cfg(self.cfg)
        if key == "theme":
            apply_window_theme(self.root, self.cfg)
            for w in self.root.winfo_children():
                if isinstance(w, self.tk.Toplevel):
                    style_toplevel(w, self.cfg)
        if rebuild:
            self.build()

    def set_engine(self, key, restart=False):
        self.cfg["engine"] = key
        save_cfg(self.cfg)
        self.ctl.switch(key, restart)
        self.set_status(f"переключаю: {ENGINE_NAMES[key]}…")

    def toggle_pause(self):
        self.router.paused = not self.router.paused
        if self.router.paused:
            self.router.idle()
            self.roll.finish()
            rt = self.ctl.rt
            if rt:  # сразу перестаём досылать тишину — она тоже оплачивается
                with rt.lock:
                    rt.buf, rt.last_audio = [], 0.0
        elif self.ctl.rt:
            self.ctl.rt.wake.set()  # после паузы сразу пробуем подключиться снова
        log("Пауза" if self.router.paused else "Пауза снята")
        self._show_status()

    def retry_now(self):
        self.billing = False
        if self.ctl.rt:
            self.ctl.rt.wake.set()
        self.set_status("подключаюсь к OpenAI…")

    def toggle_hidden(self):
        self.hidden = not self.hidden
        if self.hidden:
            self.root.withdraw()
        else:
            self.root.deiconify()
            self.root.attributes("-topmost", True)
            if sys.platform == "win32":
                self.root.overrideredirect(True)
            self.place()

    def menu(self, e):
        tk = self.tk
        m = tk.Menu(self.root, tearoff=0)
        m.add_command(label="     Настройки…   Ctrl+Alt+S", command=lambda: self.root.after(120, self.open_settings))
        m.add_command(label=("     Продолжить перевод" if self.router.paused else "     Пауза") + "   Ctrl+Alt+P",
                      command=self.toggle_pause)
        m.add_command(label="     Скрыть субтитры   Ctrl+Alt+H", command=self.toggle_hidden)
        if getattr(self, "billing", False):
            m.add_command(label="     Продолжить (баланс пополнен)", command=self.retry_now)
        m.add_separator()
        m.add_command(label="     Подсказать ответ…   Ctrl+Alt+R", command=lambda: self.root.after(120, lambda: self.open_assistant("reply")))
        m.add_command(label="     Сказать по-английски…", command=lambda: self.root.after(120, lambda: self.open_assistant("say")))
        m.add_command(label="     Сообщение в чат…   Ctrl+Alt+M", command=lambda: self.root.after(120, lambda: self.open_assistant("chat")))
        m.add_command(label="     Что я пропустила?   Ctrl+Alt+W", command=lambda: self.root.after(120, lambda: self.open_assistant("missed")))
        m.add_command(label="     Итоги встречи и письмо…", command=lambda: self.root.after(120, lambda: self.open_assistant("summary")))
        m.add_command(label="     Слова звонка…", command=lambda: self.root.after(120, lambda: self.open_assistant("words")))
        m.add_separator()
        for key, nm in LAYOUT_NAMES.items():
            m.add_command(label=("●  " if self.cfg["ui"]["layout"] == key else "     ") + nm,
                          command=lambda k=key: self.set_ui("layout", k))
        m.add_separator()
        m.add_command(label="     Очистить субтитры   Ctrl+Alt+X", command=self.clear)
        m.add_command(label="     Новый звонок (сбросить собеседников)", command=self.reset_speakers)
        m.add_command(label="     Открыть словарь терминов", command=self.open_glossary)
        m.add_command(label="     Открыть папку стенограмм", command=self.open_transcripts)
        m.add_separator()
        m.add_command(label="     Выход", command=lambda: self.root.after(50, self.root.destroy))
        try:
            m.tk_popup(e.x_root, e.y_root)
        finally:
            try:
                m.grab_release()
            except Exception:
                pass
        return "break"

    def open_assistant(self, tab="reply"):
        if self._assist is not None and self._assist.win.winfo_exists():
            self._assist.select(tab)
            return
        self._assist = AssistantWindow(self, tab)

    def conversation(self, minutes=None, en_only=False):
        """Текст разговора для помощника: английский оригинал и синхронный перевод, по времени."""
        since = time.time() - minutes * 60 if minutes else 0
        items = []
        for spk, en, t0, t1 in self.en_segs:
            if t1 >= since and en.strip():
                items.append((t0, spk, "EN", en.strip()))
        if not en_only:
            for p in self.roll.paras:
                if p.get("t1", p["t0"]) >= since and p["text"].strip():
                    items.append((p["t0"] - self.roll.lag, p.get("spk"), "RU", p["text"].strip()))
        items.sort(key=lambda x: x[0])
        lines = [f"[{self.spk_name(s) if s else 'Собеседник'}] {lang}: {txt}" for _, s, lang, txt in items]
        text = "\n".join(lines)
        return text[-60000:]

    def english_for(self, para):
        """Английский оригинал, который соответствует абзацу субтитров (по времени речи)."""
        lag = self.roll.lag
        a, b = para["t0"] - lag - 0.7, para.get("t1", para["t0"]) - lag + 1.0
        parts = [en for _, en, t0, t1 in self.en_segs if t1 >= a and t0 <= b]
        return " ".join(parts).strip()

    def reset_speakers(self):
        self.tracker.reset()
        self.names = {}
        self.roll.finish()
        self.set_status("новый звонок: собеседники сброшены")
        self.redraw()

    def clear(self):
        self.roll.clear()
        self.redraw()

    def open_transcripts(self):
        d = os.path.join(BASE, "transcripts")
        os.makedirs(d, exist_ok=True)
        if hasattr(os, "startfile"):
            os.startfile(d)

    def open_glossary(self):
        load_glossary()
        if hasattr(os, "startfile") and os.path.exists(GLOSSARY_PATH):
            os.startfile(GLOSSARY_PATH)

    def open_log(self):
        if hasattr(os, "startfile") and os.path.exists(LOG_PATH):
            os.startfile(LOG_PATH)

    def _dialog(self, title):
        tk = self.tk
        from tkinter import ttk
        w = tk.Toplevel(self.root)
        w.title(title)
        w.attributes("-topmost", True)
        w.resizable(False, False)
        style_toplevel(w, self.cfg)
        body = ttk.Frame(w, padding=18)
        body.pack(fill="both", expand=True)
        w.body = body
        return w

    def _center_near(self, w):
        w.update_idletasks()
        X, Y, W, H = work_area(self.root)
        x = X + (W - w.winfo_width()) // 2
        y = Y + (H - w.winfo_height()) // 3
        w.geometry(f"+{x}+{y}")
        w.focus_force()

    def _paste_bindings(self, ent, var):
        def paste(_=None):
            try:
                var.set(self.root.clipboard_get().strip())
                ent.icursor("end")
            except Exception:
                pass
            return "break"

        def ctrl_key(ev):  # Ctrl+V / Ctrl+A при русской раскладке: смотрим код клавиши
            if ev.keycode == 86:
                return paste()
            if ev.keycode == 65:
                ent.select_range(0, "end")
                return "break"

        ent.bind("<Control-KeyPress>", ctrl_key)
        ent.bind("<Shift-Insert>", paste)
        return paste

    def rename(self, spk):
        tk = self.tk
        from tkinter import ttk
        w = self._dialog("Имя собеседника")
        b, f = w.body, self.family
        ttk.Label(b, text=f"Как подписывать «{self.spk_name(spk)}»?", font=(f, 12, "bold")).pack(anchor="w")
        var = tk.StringVar(value=self.names.get(spk, ""))
        ent = ttk.Entry(b, textvariable=var, width=34, font=(f, 11))
        ent.pack(fill="x", pady=(10, 4))
        ttk.Label(b, text="Пусто — снова «Собеседник N». Имена действуют до «Нового звонка».",
                  foreground=win_pal(self.cfg)["muted"], font=(f, 9)).pack(anchor="w")
        self._paste_bindings(ent, var)

        def ok(_=None):
            name = var.get().strip()
            if name:
                self.names[spk] = name[:30]
            else:
                self.names.pop(spk, None)
            w.destroy()
            self.redraw()

        ent.bind("<Return>", ok)
        row = ttk.Frame(b)
        row.pack(fill="x", pady=(14, 0))
        ttk.Button(row, text="Отмена", command=w.destroy).pack(side="right")
        ttk.Button(row, text="Сохранить", style="Accent.TButton", command=ok).pack(side="right", padx=8)
        self._center_near(w)
        ent.focus_set()

    def ask_key(self):
        """Окно ввода ключа: кнопка «Вставить», Ctrl+V при любой раскладке."""
        tk = self.tk
        from tkinter import ttk
        if self._key_win is not None and self._key_win.winfo_exists():
            self._key_win.lift()
            return
        w = self._key_win = self._dialog("Ключ OpenAI")
        b, f, pal = w.body, self.family, win_pal(self.cfg)
        ttk.Label(b, text="Ключ OpenAI", font=(f, 14, "bold")).pack(anchor="w")
        ttk.Label(b, text="Начинается с sk- (но не sk-ant-). Сохранится — вводить при каждом запуске не нужно.",
                  foreground=pal["muted"], font=(f, 10)).pack(anchor="w", pady=(2, 10))
        var = tk.StringVar(value=self.cfg["openai"]["api_key"])
        ent = ttk.Entry(b, textvariable=var, width=60, font=(f, 10))
        ent.pack(fill="x")
        msg = ttk.Label(b, text="Ключ берётся на platform.openai.com/api-keys", foreground=pal["muted"], font=(f, 9))
        msg.pack(anchor="w", pady=(4, 0))
        paste = self._paste_bindings(ent, var)

        def ok(_=None):
            key = var.get().strip()
            if key.startswith("sk-ant-"):
                msg.configure(text="Это ключ Claude (Anthropic), а нужен ключ OpenAI", foreground="#e5534b")
                return
            if not key.startswith("sk-"):
                msg.configure(text="Ключ OpenAI начинается с sk-", foreground="#e5534b")
                return
            self.cfg["openai"]["api_key"] = key
            save_cfg(self.cfg)
            log(f"Ключ сохранён в {CFG_PATH}")
            w.destroy()
            eng = self.cfg["engine"] if self.cfg["engine"] in ("realtime", "openai") else "realtime"
            self.set_engine(eng, restart=True)

        ent.bind("<Return>", ok)
        row = ttk.Frame(b)
        row.pack(fill="x", pady=(14, 0))
        ttk.Button(row, text="Вставить из буфера", command=paste).pack(side="left")
        ttk.Button(row, text="Отмена", command=w.destroy).pack(side="right")
        ttk.Button(row, text="Сохранить", style="Accent.TButton", command=ok).pack(side="right", padx=8)
        self._center_near(w)
        ent.focus_set()

    def open_settings(self):
        if self._settings is not None and self._settings.win.winfo_exists():
            self._settings.win.lift()
            self._settings.win.focus_force()
            return
        self._settings = SettingsWindow(self)

    # ------------------------------------------------------------ события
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
                        self.au.configure(text=msg[1], fg=self.th["err"])
                elif kind == "level":
                    self.last_level_t = now
                    if self.dev:
                        self.show_level(msg[1])
                elif kind == "need_key":
                    self.root.after(300, self.ask_key)
                elif kind == "billing":
                    self.billing = True
                elif kind == "hotkey":
                    {"toggle": self.toggle_hidden, "pause": self.toggle_pause, "clear": self.clear,
                     "settings": self.open_settings, "reply": lambda: self.open_assistant("reply"),
                     "chat": lambda: self.open_assistant("chat"),
                     "missed": lambda: self.open_assistant("missed")}[msg[1]]()
                elif kind == "polish":
                    pass
                elif kind == "ru_delta":
                    if self.status_important:
                        self.set_status("")
                    self.roll.delta(msg[1], msg[2])
                    changed = True
                elif kind == "en_delta":
                    pass
                elif kind == "en_seg":
                    _, spk, en, t_start, t_end = msg
                    self.en_segs.append((spk, en, t_start, t_end))
                    self.en_segs = self.en_segs[-3000:]
                    if not self.cfg.get("polish_transcript"):
                        self.transcript.write({"spk": spk, "ru": "", "en": en})
                elif kind == "line":
                    _, spk, ru, en, lat, t_start, t_end = msg
                    if self.status_important:
                        self.status_text, self.status_important = "", False
                    if self.cfg["engine"] != "realtime":
                        self.en_segs.append((spk, en, t_start, t_end))
                    if self.cfg["engine"] == "realtime":
                        # аккуратный перевод фразы — только в стенограмму, на экране его нет
                        self.transcript.write({"spk": spk, "ru": ru, "en": en})
                    else:
                        self.roll.add_full(spk, ru)
                        self.transcript.write({"spk": spk, "ru": ru, "en": en})
                        changed = True
        except queue.Empty:
            pass
        self.roll.tick(now)
        if (changed or self.roll.out) and not self.hidden:
            self.apply_roll()
        self.root.after(60, self.poll)

    def run(self):
        try:
            self.root.mainloop()
        finally:
            self.roll.finish()


class SettingsWindow:
    """Окно настроек с живым предпросмотром: всё меняется сразу на плашке."""

    def __init__(self, ov):
        import tkinter as tk
        from tkinter import ttk
        self.ov, self.tk = ov, tk
        u = ov.cfg["ui"]
        w = self.win = tk.Toplevel(ov.root)
        style_toplevel(w, ov.cfg)
        w.title("Настройки субтитров")
        w.attributes("-topmost", True)
        w.resizable(False, False)
        w.protocol("WM_DELETE_WINDOW", self.close)
        f = ov.family
        pad = {"padx": 14, "pady": 3}
        nb = ttk.Notebook(w)
        nb.pack(fill="both", expand=True, padx=10, pady=(10, 4))

        # ---------- вкладка «Вид»
        p1 = ttk.Frame(nb, padding=8)
        nb.add(p1, text="Вид")
        self.v_layout = tk.StringVar(value=u["layout"])
        ttk.Label(p1, text="Вид плашки", font=(f, 10, "bold")).grid(row=0, column=0, sticky="w", **pad)
        for i, (k, nm) in enumerate(LAYOUT_NAMES.items()):
            ttk.Radiobutton(p1, text=nm, value=k, variable=self.v_layout, command=self.on_layout).grid(
                row=1 + i, column=0, columnspan=2, sticky="w", padx=24)
        ttk.Label(p1, text="Положение", font=(f, 10, "bold")).grid(row=4, column=0, sticky="w", **pad)
        self.v_dock = tk.StringVar()
        self.dock_box = ttk.Combobox(p1, textvariable=self.v_dock, state="readonly", width=34)
        self.dock_box.grid(row=5, column=0, columnspan=2, sticky="w", padx=24)
        self.dock_box.bind("<<ComboboxSelected>>", self.on_dock)
        self._fill_docks()

        r = 6
        self.scales = {}
        for key, label, lo, hi, step, fmt in (
                ("font_size", "Размер текста", 12, 60, 1, "{:.0f}"),
                ("spacing", "Межстрочный интервал", 0.8, 2.0, 0.05, "{:.2f}"),
                ("opacity", "Непрозрачность фона", 0.4, 1.0, 0.01, "{:.0%}"),
                ("rows", "Строк текста (Кино)", 1, 8, 1, "{:.0f}"),
                ("cinema_width", "Ширина плашки «Кино», % экрана", 30, 100, 1, "{:.0f}"),
                ("feed_width", "Ширина ленты, пикселей", 260, 900, 10, "{:.0f}")):
            ttk.Label(p1, text=label).grid(row=r, column=0, sticky="w", **pad)
            var = tk.DoubleVar(value=float(u[key]))
            val = ttk.Label(p1, text=fmt.format(float(u[key])), width=6)
            sc = ttk.Scale(p1, from_=lo, to=hi, variable=var, length=220,
                           command=lambda v, k=key, var=var, val=val, st=step, fm=fmt: self.on_scale(k, var, val, st, fm))
            sc.grid(row=r, column=1, sticky="w", padx=(0, 4))
            val.grid(row=r, column=2, sticky="w")
            self.scales[key] = var
            r += 1

        ttk.Label(p1, text="Тема", font=(f, 10, "bold")).grid(row=r, column=0, sticky="w", **pad)
        self.v_theme = tk.StringVar(value=u["theme"])
        tf = ttk.Frame(p1)
        tf.grid(row=r, column=1, columnspan=2, sticky="w")
        ttk.Radiobutton(tf, text="Тёмная", value="dark", variable=self.v_theme,
                        command=lambda: ov.set_ui("theme", self.v_theme.get())).pack(side="left")
        ttk.Radiobutton(tf, text="Светлая", value="light", variable=self.v_theme,
                        command=lambda: ov.set_ui("theme", self.v_theme.get())).pack(side="left", padx=10)
        r += 1
        var = tk.BooleanVar(value=bool(u["speakers"]))
        ttk.Checkbutton(p1, text="Подписывать собеседников (щелчок по имени — переименовать)", variable=var,
                        command=lambda v=var: ov.set_ui("speakers", bool(v.get()))).grid(
            row=r, column=0, columnspan=3, sticky="w", **pad)
        self.checks = {"speakers": var}

        # ---------- вкладка «Перевод»
        p2 = ttk.Frame(nb, padding=8)
        nb.add(p2, text="Перевод")
        ttk.Label(p2, text="Режим", font=(f, 10, "bold")).grid(row=0, column=0, sticky="w", **pad)
        self.v_engine = tk.StringVar(value=ov.cfg["engine"])
        for i, (k, nm) in enumerate(ENGINE_NAMES.items()):
            ttk.Radiobutton(p2, text=nm, value=k, variable=self.v_engine,
                            command=lambda: ov.set_engine(self.v_engine.get())).grid(
                row=1 + i, column=0, columnspan=2, sticky="w", padx=24)
        ttk.Label(p2, text="Тема разговора", font=(f, 10, "bold")).grid(row=6, column=0, sticky="w", **pad)
        self.v_topic = tk.StringVar(value=ov.cfg.get("topic", "product"))
        for i, (k, (nm, _)) in enumerate(TOPICS.items()):
            ttk.Radiobutton(p2, text=nm, value=k, variable=self.v_topic, command=self.on_topic).grid(
                row=7 + i, column=0, columnspan=2, sticky="w", padx=24)
        self.v_polish = tk.BooleanVar(value=bool(ov.cfg.get("polish_transcript")))
        ttk.Checkbutton(p2, text="Аккуратный перевод фраз в стенограмму (на экране не показывается, ≈ +$0,3/час)",
                        variable=self.v_polish, command=self.on_polish).grid(
            row=11, column=0, columnspan=3, sticky="w", **pad)
        ttk.Label(p2, text="Ключ OpenAI", font=(f, 10, "bold")).grid(row=12, column=0, sticky="w", **pad)
        kf = ttk.Frame(p2)
        kf.grid(row=13, column=0, columnspan=2, sticky="w", padx=24)
        k = ov.cfg["openai"]["api_key"]
        self.key_lbl = ttk.Label(kf, text=(k[:7] + "…" + k[-4:]) if len(k) > 12 else "не задан")
        self.key_lbl.pack(side="left")
        ttk.Button(kf, text="Изменить…", command=ov.ask_key).pack(side="left", padx=10)
        ttk.Label(p2, text="Словарь терминов", font=(f, 10, "bold")).grid(row=14, column=0, sticky="w", **pad)
        gf = ttk.Frame(p2)
        gf.grid(row=15, column=0, columnspan=2, sticky="w", padx=24)
        ttk.Label(gf, text=f"{len(ov.ctl.glossary.check().terms)} терминов").pack(side="left")
        ttk.Button(gf, text="Открыть словарь", command=ov.open_glossary).pack(side="left", padx=10)

        # ---------- вкладка «Клавиши и файлы»
        p3 = ttk.Frame(nb, padding=8)
        nb.add(p3, text="Клавиши и файлы")
        ttk.Label(p3, text="Горячие клавиши (работают поверх любой программы)", font=(f, 10, "bold")).grid(
            row=0, column=0, columnspan=2, sticky="w", **pad)
        for i, (_, _, label, desc) in enumerate(HOTKEYS):
            ttk.Label(p3, text=label, font=(f, 10, "bold")).grid(row=1 + i, column=0, sticky="w", padx=24, pady=2)
            ttk.Label(p3, text=desc).grid(row=1 + i, column=1, sticky="w", pady=2)
        r3 = len(HOTKEYS) + 1
        ttk.Label(p3, text="Плашка", font=(f, 10, "bold")).grid(row=r3, column=0, sticky="w", **pad)
        ttk.Label(p3, text="Правая кнопка мыши — меню и помощник. Щелчок по абзацу — «Что это значит?»,\n"
                           "по имени — переименовать. Ctrl + колесо — размер текста.\n"
                           "В положении «Свободно»: перетаскивать мышью, размер — уголок ◢.").grid(
            row=r3 + 1, column=0, columnspan=2, sticky="w", padx=24)
        ttk.Label(p3, text="Файлы", font=(f, 10, "bold")).grid(row=r3 + 2, column=0, sticky="w", **pad)
        ff = ttk.Frame(p3)
        ff.grid(row=r3 + 3, column=0, columnspan=2, sticky="w", padx=24)
        ttk.Button(ff, text="Стенограммы", command=ov.open_transcripts).pack(side="left")
        ttk.Button(ff, text="Журнал", command=ov.open_log).pack(side="left", padx=8)
        ttk.Label(p3, text=f"Настройки и ключ хранятся в:\n{BASE}", foreground="#666").grid(
            row=r3 + 4, column=0, columnspan=2, sticky="w", padx=24, pady=(8, 0))

        bf = ttk.Frame(w)
        bf.pack(fill="x", padx=10, pady=(4, 10))
        ttk.Button(bf, text="Готово", style="Accent.TButton", command=self.close).pack(side="right")
        ttk.Label(bf, text="Изменения видны на плашке сразу и сохраняются сами.", foreground="#666").pack(side="left")
        ov._center_near(w)

    def _fill_docks(self):
        lay = self.v_layout.get()
        opts = DOCKS[lay]
        self.dock_box["values"] = [nm for _, nm in opts]
        cur = self.ov.cfg["ui"].get(f"dock_{lay}", opts[0][0])
        self.v_dock.set(dict(opts).get(cur, opts[0][1]))

    def on_layout(self):
        self.ov.set_ui("layout", self.v_layout.get())
        self._fill_docks()

    def on_dock(self, e=None):
        lay = self.v_layout.get()
        key = {nm: k for k, nm in DOCKS[lay]}[self.v_dock.get()]
        self.ov.set_ui(f"dock_{lay}", key)

    def on_scale(self, key, var, val, step, fmt):
        v = round(float(var.get()) / step) * step
        if key in ("font_size", "rows", "cinema_width", "feed_width"):
            v = int(v)
        val.configure(text=fmt.format(v))
        if self.ov.cfg["ui"].get(key) != v:
            self.ov.cfg["ui"][key] = v
            if hasattr(self, "_pending"):
                self.win.after_cancel(self._pending)
            self._pending = self.win.after(120, self._apply)

    def _apply(self):
        save_cfg(self.ov.cfg)
        self.ov.build()

    def on_polish(self):
        self.ov.cfg["polish_transcript"] = bool(self.v_polish.get())
        save_cfg(self.ov.cfg)

    def on_topic(self):
        self.ov.cfg["topic"] = self.v_topic.get()
        save_cfg(self.ov.cfg)

    def close(self):
        self.win.destroy()


# ================================================================ помощник: ответы, чат, объяснения, итоги
class Assistant:
    """Текстовые запросы к OpenAI для помощника (ответы, чат, объяснения, итоги) и озвучка."""

    TTS_PREF = ["gpt-4o-mini-tts", "tts-1"]

    def __init__(self, cfg, glossary):
        self.cfg, self.glossary = cfg, glossary
        self.models = None
        self.reasoning_ok = True
        self.json_ok = True

    def _rq(self):
        import requests
        kp = key_problem(self.cfg)
        if kp:
            raise RuntimeError(kp)
        s = requests.Session()
        s.headers["Authorization"] = f"Bearer {self.cfg['openai']['api_key']}"
        return s, self.cfg["openai"]["base_url"].rstrip("/")

    def _model_list(self, rq, base):
        if self.models is None:
            available = set()
            try:
                r = rq.get(f"{base}/models", timeout=15)
                if r.status_code == 200:
                    available = {m["id"] for m in r.json().get("data", [])}
                elif r.status_code == 401:
                    r.raise_for_status()
            except Exception as e:
                if http_code(e) == 401:
                    raise
            want = self.cfg["openai"].get("translate_model", "auto")
            self.models = OpenAIEngine._candidates(want, OpenAIEngine.TR_PREF, available)
        return self.models

    def context_block(self):
        g = self.glossary.check()
        topic = TOPICS.get(self.cfg.get("topic", "product"), TOPICS["product"])[1]
        return f"Тема: {topic} {g.topic}".strip()

    def chat(self, system, user, as_json=False):
        rq, base = self._rq()
        models = self._model_list(rq, base)
        r = None
        for _ in range(len(models) + 3):
            body = {"model": models[0], "messages": [{"role": "system", "content": system},
                                                    {"role": "user", "content": user}]}
            if self.reasoning_ok:
                body["reasoning_effort"] = "none"
            if as_json and self.json_ok:
                body["response_format"] = {"type": "json_object"}
            r = rq.post(f"{base}/chat/completions", json=body, timeout=60)
            if r.status_code in (400, 403, 404):
                t = r.text.lower()
                if "reasoning" in t and self.reasoning_ok:
                    self.reasoning_ok = False
                    continue
                if "response_format" in t and self.json_ok:
                    self.json_ok = False
                    continue
                if is_model_error(t) and len(models) > 1:
                    models.pop(0)
                    continue
            r.raise_for_status()
            j = r.json()
            u = j.get("usage") or {}
            USAGE.add(tin=int(u.get("prompt_tokens", 0) or 0), tout=int(u.get("completion_tokens", 0) or 0))
            text = j["choices"][0]["message"]["content"].strip()
            if not as_json:
                return text
            a, b = text.find("{"), text.rfind("}")
            return json.loads(text[a:b + 1] if a >= 0 else text)
        r.raise_for_status()
        raise RuntimeError("не нашлось доступной модели")

    def tts(self, text):
        rq, base = self._rq()
        r = None
        for model in self.TTS_PREF:
            r = rq.post(f"{base}/audio/speech", timeout=60, json={
                "model": model, "voice": "alloy", "input": text, "response_format": "wav"})
            if r.status_code in (400, 404) and is_model_error(r.text):
                continue
            r.raise_for_status()
            return r.content
        r.raise_for_status()


ASSIST_SYSTEM = (
    "Ты помощник русскоязычного специалиста на рабочих созвонах на английском. Его английский пока на "
    "начальном уровне: ему нужны простые, короткие, естественные английские фразы (уровень A2–B1), которые "
    "легко произнести. Для каждой английской фразы давай перевод на русский и подсказку произношения "
    "русскими буквами с ударением (например: «ай ТИНК ит МЭЙКС сэнс»). Имена и названия не переводи. "
)

PROMPTS = {
    "reply": "По последним репликам разговора предложи 3 разных варианта ответа от лица пользователя: "
             "согласие/поддержка, уточняющий вопрос, вежливо выиграть время или нейтральный ответ. 1–2 коротких "
             "предложения каждый. Верни JSON: {\"context\": \"о чём сейчас говорят и что спросили — 1–2 "
             "предложения по-русски\", \"replies\": [{\"en\": \"...\", \"ru\": \"...\", \"say\": \"...\"}]}",
    "say": "Пользователь написал по-русски, что хочет сказать. Дай 2 варианта на английском: самый простой и "
           "чуть более деловой. Верни JSON: {\"variants\": [{\"en\": \"...\", \"ru\": \"обратный перевод\", "
           "\"say\": \"...\"}]}",
    "chat": "Пользователь написал по-русски сообщение для чата созвона (Zoom/Slack/Teams). Переведи на "
            "естественный деловой английский в заданном тоне, коротко и ясно, без лишних слов. Верни JSON: "
            "{\"en\": \"...\", \"ru\": \"обратный перевод, чтобы проверить смысл\"}",
    "explain": "Объясни фрагмент разговора. Дан английский оригинал (из распознавания речи, может содержать "
               "ошибки) и быстрый синхронный перевод. Верни JSON: {\"en\": \"очищенный английский оригинал\", "
               "\"ru\": \"точный естественный перевод\", \"meaning\": \"что имелось в виду, простыми словами по-русски, "
               "1–3 предложения\", \"phrases\": [{\"en\": \"идиома/термин/важное выражение\", \"ru\": \"перевод\", "
               "\"note\": \"короткое пояснение\"}]}",
    "missed": "Кратко перескажи по-русски, что обсуждали за этот фрагмент созвона: 3–7 пунктов, что решили, "
              "что спросили, что важно для пользователя. Без вступлений, только пункты, начинающиеся с «• ».",
    "summary": "По стенограмме созвона подготовь итоги. Верни JSON: {\"summary_ru\": \"краткое содержание "
               "по-русски, 3–6 предложений\", \"decisions\": [\"решение (по-русски)\"], \"actions\": [{\"who\": "
               "\"кто\", \"what\": \"что сделать (по-русски)\", \"when\": \"срок или пусто\"}], \"questions\": "
               "[\"открытый вопрос (по-русски)\"], \"email_en\": \"короткое письмо-фоллоуап участникам на простом "
               "деловом английском: благодарность, итоги, задачи, следующие шаги\", \"email_ru\": \"то же письмо "
               "по-русски\"}. Не выдумывай: если чего-то нет в стенограмме — оставь список пустым.",
    "words": "Выбери из английской стенограммы созвона 15–25 самых полезных для изучения слов и выражений "
             "(деловые фразы, идиомы, профессиональные термины), пропусти совсем простые. Верни JSON: "
             "{\"items\": [{\"en\": \"...\", \"ru\": \"...\", \"say\": \"произношение\", \"example\": \"короткий "
             "пример из разговора или похожий\"}]}",
}


def play_wav(data):
    if sys.platform != "win32" or not data:
        return
    try:
        import winsound
        winsound.PlaySound(data, winsound.SND_MEMORY)
    except Exception:
        log_exc("Не удалось проиграть звук")


class AssistantWindow:
    """Окно помощника: «Ответить», «Сказать», «В чат», «Что пропустила», «Итоги», «Слова»."""

    TABS = [("reply", "Ответить"), ("say", "Сказать"), ("chat", "В чат"), ("missed", "Пропустила?"),
            ("summary", "Итоги"), ("words", "Слова")]

    def __init__(self, ov, tab="reply"):
        import tkinter as tk
        from tkinter import ttk
        self.ov, self.tk, self.ttk = ov, tk, ttk
        self.f = ov.family
        w = self.win = tk.Toplevel(ov.root)
        style_toplevel(w, ov.cfg)
        w.title("Помощник")
        w.attributes("-topmost", True)
        w.geometry("700x640")
        w.minsize(480, 420)
        nb = self.nb = ttk.Notebook(w)
        nb.pack(fill="both", expand=True, padx=8, pady=8)
        self.pages, self.outs = {}, {}
        for key, name in self.TABS:
            pg = ttk.Frame(nb, padding=14)
            nb.add(pg, text=name)
            self.pages[key] = pg
        self._build_reply()
        self._build_input("say", "Что вы хотите сказать? Пишите по-русски:", "Перевести",
                          lambda: self.run("say"))
        self._build_input("chat", "Сообщение в чат — пишите по-русски (английский сразу скопируется):",
                          "Перевести и скопировать", lambda: self.run("chat"), tone=True)
        self._build_simple("missed", "Краткий пересказ последних минут разговора.", "Пересказать последние 5 минут",
                           lambda: self.run("missed"))
        self._build_simple("summary", "Итоги всей встречи и письмо участникам. Файл сохранится в папку стенограмм.",
                           "Подготовить итоги", lambda: self.run("summary"))
        self._build_simple("words", "Полезные слова и выражения из этого звонка.", "Собрать слова",
                           lambda: self.run("words"))
        self.select(tab)
        w.protocol("WM_DELETE_WINDOW", self.close)
        ov._center_near(w)

    # ---------- построение вкладок
    def _out(self, pg):
        tk, ttk = self.tk, self.ttk
        pal = win_pal(self.ov.cfg)
        fr = ttk.Frame(pg)
        fr.pack(fill="both", expand=True, pady=(10, 0))
        sb = ttk.Scrollbar(fr)
        sb.pack(side="right", fill="y")
        t = tk.Text(fr, wrap="word", font=(self.f, 11), bd=0, padx=16, pady=12, yscrollcommand=sb.set,
                    bg=pal["card"], fg=pal["fg"], relief="flat", cursor="arrow", spacing1=2, spacing3=2,
                    highlightthickness=1, highlightbackground=pal["border"], highlightcolor=pal["border"],
                    insertbackground=pal["fg"], selectbackground=pal["accent"])
        t.pack(fill="both", expand=True)
        sb.configure(command=t.yview)
        t.tag_configure("en", font=(self.f, 15, "bold"), foreground=pal["fg"], spacing1=14)
        t.tag_configure("ru", font=(self.f, 11), foreground=pal["text2"])
        t.tag_configure("say", font=(self.f, 10), foreground=pal["say"])
        t.tag_configure("h", font=(self.f, 11, "bold"), foreground=pal["accent"], spacing1=14)
        t.tag_configure("muted", font=(self.f, 10), foreground=pal["muted"])
        t.tag_configure("body", font=(self.f, 11), foreground=pal["fg"])
        t.configure(state="disabled")
        return t

    def _build_reply(self):
        ttk, pg = self.ttk, self.pages["reply"]
        ttk.Label(pg, text="Подскажу, что ответить, по последним репликам разговора (Ctrl+Alt+R).",
                  wraplength=580).pack(anchor="w")
        ttk.Button(pg, text="Подсказать ответ", style="Accent.TButton",
                   command=lambda: self.run("reply")).pack(anchor="w", pady=(8, 0))
        self.outs["reply"] = self._out(pg)

    def _build_input(self, key, label, btn, cmd, tone=False):
        tk, ttk, pg = self.tk, self.ttk, self.pages[key]
        ttk.Label(pg, text=label, wraplength=580).pack(anchor="w")
        pal = win_pal(self.ov.cfg)
        box = tk.Text(pg, height=4, wrap="word", font=(self.f, 11), relief="flat", bd=0, padx=10, pady=8,
                      bg=pal["card"], fg=pal["fg"], insertbackground=pal["fg"], highlightthickness=1,
                      highlightbackground=pal["border"], highlightcolor=pal["accent"],
                      selectbackground=pal["accent"])
        box.pack(fill="x", pady=(6, 8))
        box.bind("<Control-Return>", lambda e: (cmd(), "break")[1])
        box.bind("<Control-KeyPress>", lambda e, b=box: self._ctrl_text(e, b))
        setattr(self, f"box_{key}", box)
        row = ttk.Frame(pg)
        row.pack(fill="x")
        if tone:
            self.tone = tk.StringVar(value="нейтрально")
            ttk.Label(row, text="Тон:").pack(side="left")
            for tn in ("нейтрально", "вежливо", "коротко"):
                ttk.Radiobutton(row, text=tn, value=tn, variable=self.tone).pack(side="left", padx=4)
        ttk.Button(row, text=btn, style="Accent.TButton", command=cmd).pack(side="right")
        ttk.Label(pg, text="Ctrl+Enter — тоже отправить", foreground=pal["muted"]).pack(anchor="e", pady=(4, 0))
        self.outs[key] = self._out(pg)

    def _ctrl_text(self, e, box):  # Ctrl+V/C/A при русской раскладке
        try:
            if e.keycode == 86:
                box.insert("insert", self.ov.root.clipboard_get())
                return "break"
            if e.keycode == 65:
                box.tag_add("sel", "1.0", "end")
                return "break"
            if e.keycode == 67 and box.tag_ranges("sel"):
                self.copy(box.get("sel.first", "sel.last"), quiet=True)
                return "break"
        except Exception:
            pass

    def _build_simple(self, key, label, btn, cmd):
        ttk, pg = self.ttk, self.pages[key]
        ttk.Label(pg, text=label, wraplength=580).pack(anchor="w")
        ttk.Button(pg, text=btn, style="Accent.TButton", command=cmd).pack(anchor="w", pady=(8, 0))
        self.outs[key] = self._out(pg)

    def select(self, key):
        self.nb.select(self.pages[key])
        if key in ("say", "chat"):
            getattr(self, f"box_{key}").focus_set()
        if key == "reply":
            self.run("reply")
        self.win.lift()
        self.win.focus_force()

    def close(self):
        self.win.destroy()

    # ---------- вывод
    def write(self, key, parts):
        """parts: список (текст, тег) или ("btn", подпись, функция)."""
        t = self.outs[key]
        t.configure(state="normal")
        t.delete("1.0", "end")
        for p in parts:
            if p[0] == "btn":
                b = self.ttk.Button(t, text=p[1], command=p[2])
                t.window_create("end", window=b, padx=2, pady=2)
            else:
                t.insert("end", p[0], p[1])
        t.configure(state="disabled")
        t.see("1.0")

    def busy(self, key, text="Думаю…"):
        self.write(key, [(text, "muted")])

    def copy(self, text, quiet=False):
        r = self.ov.root
        r.clipboard_clear()
        r.clipboard_append(text)
        if not quiet:
            self.ov.set_status("скопировано в буфер обмена — вставьте Ctrl+V")

    def speak(self, text):
        def job():
            try:
                play_wav(self.ov.assistant.tts(text))
            except Exception as e:
                log_exc("Озвучка не удалась")
                self.ov.ui_q.put(("status", f"озвучка: {friendly_error(e)}", True))
        threading.Thread(target=job, daemon=True).start()

    def phrase(self, en, ru="", say=""):
        out = [(en + "\n", "en")]
        if ru:
            out.append((ru + "\n", "ru"))
        if say:
            out.append((say + "\n", "say"))
        out += [("btn", "Копировать", lambda: self.copy(en)), ("btn", "Прослушать", lambda: self.speak(en)),
                ("\n", "body")]
        return out

    # ---------- запросы
    def run(self, key):
        ov = self.ov
        if key in ("say", "chat"):
            text = getattr(self, f"box_{key}").get("1.0", "end").strip()
            if not text:
                self.write(key, [("Сначала напишите текст по-русски.", "muted")])
                return
        else:
            text = ""
        tone = self.tone.get() if key == "chat" else ""
        minutes = 3 if key == "reply" else 5 if key == "missed" else None
        convo = ov.conversation(minutes=minutes)
        if key in ("reply", "missed", "summary", "words") and not convo.strip():
            self.write(key, [("Пока нечего анализировать: в разговоре ещё не было речи.", "muted")])
            return
        self.busy(key, "Готовлю… (несколько секунд)")

        def job():
            try:
                sys_msg = ASSIST_SYSTEM + ov.assistant.context_block()
                if key == "reply":
                    res = ov.assistant.chat(sys_msg + "\n" + PROMPTS["reply"], "Разговор:\n" + convo, True)
                elif key == "say":
                    res = ov.assistant.chat(sys_msg + "\n" + PROMPTS["say"], text, True)
                elif key == "chat":
                    res = ov.assistant.chat(sys_msg + "\n" + PROMPTS["chat"], f"Тон: {tone}\nСообщение: {text}", True)
                elif key == "missed":
                    res = ov.assistant.chat(sys_msg + "\n" + PROMPTS["missed"], "Фрагмент:\n" + convo)
                elif key == "summary":
                    res = ov.assistant.chat(sys_msg + "\n" + PROMPTS["summary"], "Стенограмма:\n" + convo, True)
                else:
                    en_only = ov.conversation(en_only=True)
                    res = ov.assistant.chat(sys_msg + "\n" + PROMPTS["words"], "Стенограмма:\n" + (en_only or convo), True)
                ov.root.after(0, lambda: self.show(key, res))
            except Exception as e:
                log_exc(f"Помощник ({key}) не ответил")
                err = friendly_error(e)
                ov.root.after(0, lambda: self.write(key, [(f"Не получилось: {err}", "muted")]))
        threading.Thread(target=job, daemon=True).start()

    def show(self, key, res):
        if not self.win.winfo_exists():
            return
        if key == "reply":
            parts = [("О чём речь: " + str(res.get("context", "")) + "\n", "muted")]
            for r in res.get("replies", [])[:4]:
                parts += self.phrase(r.get("en", ""), r.get("ru", ""), r.get("say", ""))
            parts += [("\n", "body"), ("btn", "Ещё варианты", lambda: self.run("reply"))]
        elif key == "say":
            parts = []
            for r in res.get("variants", [])[:3]:
                parts += self.phrase(r.get("en", ""), r.get("ru", ""), r.get("say", ""))
        elif key == "chat":
            en = res.get("en", "")
            self.copy(en)
            parts = [("Скопировано — вставьте в чат: Ctrl+V\n", "muted")] + \
                self.phrase(en, "Смысл: " + res.get("ru", ""))
        elif key == "missed":
            parts = [(res + "\n", "body")]
        elif key == "summary":
            parts, text = self._summary_parts(res)
            self._save("итоги", text)
            parts.insert(0, ("Сохранено в папку стенограмм.\n", "muted"))
        else:
            parts, lines = [], []
            for it in res.get("items", []):
                parts += [(it.get("en", "") + "\n", "en"), (it.get("ru", "") + "\n", "ru")]
                if it.get("say"):
                    parts.append((it["say"] + "\n", "say"))
                if it.get("example"):
                    parts.append(("  " + it["example"] + "\n", "muted"))
                lines.append(f"{it.get('en', '')} — {it.get('ru', '')}  ({it.get('say', '')})\n   {it.get('example', '')}")
            text = "СЛОВА И ВЫРАЖЕНИЯ ЗВОНКА\n\n" + "\n".join(lines)
            self._save("слова", text)
            parts = [("Сохранено в папку стенограмм.\n", "muted"),
                     ("btn", "Копировать список", lambda: self.copy(text)), ("\n", "body")] + parts
        self.write(key, parts)

    def _summary_parts(self, r):
        def lst(items):
            return "".join(f"• {x}\n" for x in items) or "—\n"
        actions = [f"{a.get('who', '') or '?'}: {a.get('what', '')}" + (f" (срок: {a['when']})" if a.get("when") else "")
                   for a in r.get("actions", [])]
        email_en, email_ru = r.get("email_en", ""), r.get("email_ru", "")
        text = (f"ИТОГИ ВСТРЕЧИ — {time.strftime('%d.%m.%Y %H:%M')}\n\n{r.get('summary_ru', '')}\n\n"
                f"РЕШЕНИЯ\n{lst(r.get('decisions', []))}\nЗАДАЧИ\n{lst(actions)}\nОТКРЫТЫЕ ВОПРОСЫ\n"
                f"{lst(r.get('questions', []))}\nПИСЬМО (EN)\n{email_en}\n\nПИСЬМО (RU)\n{email_ru}\n")
        parts = [("Кратко\n", "h"), (r.get("summary_ru", "") + "\n", "body"),
                 ("Решения\n", "h"), (lst(r.get("decisions", [])), "body"),
                 ("Задачи\n", "h"), (lst(actions), "body"),
                 ("Открытые вопросы\n", "h"), (lst(r.get("questions", [])), "body"),
                 ("Письмо участникам (EN)\n", "h"), (email_en + "\n", "body"),
                 ("btn", "Копировать письмо EN", lambda: self.copy(email_en)), ("\n", "body"),
                 ("Письмо по-русски\n", "h"), (email_ru + "\n", "body"),
                 ("btn", "Копировать итоги целиком", lambda: self.copy(text))]
        return parts, text

    def _save(self, kind, text):
        try:
            d = os.path.join(BASE, "transcripts")
            os.makedirs(d, exist_ok=True)
            with open(os.path.join(d, f"{kind}_{time.strftime('%Y-%m-%d_%H-%M')}.txt"), "w", encoding="utf-8") as f:
                f.write(text)
        except Exception:
            log_exc("Не удалось сохранить файл помощника")


class ExplainWindow:
    """Щелчок по абзацу: английский оригинал, точный перевод и объяснение."""

    def __init__(self, ov, para):
        import tkinter as tk
        from tkinter import ttk
        self.ov = ov
        w = self.win = tk.Toplevel(ov.root)
        style_toplevel(w, ov.cfg)
        w.title("Что это значит?")
        w.attributes("-topmost", True)
        w.geometry("600x480")
        aw = AssistantWindow.__new__(AssistantWindow)  # используем вывод и кнопки помощника
        aw.ov, aw.tk, aw.ttk, aw.f, aw.win = ov, tk, ttk, ov.family, w
        aw.outs = {}
        fr = ttk.Frame(w, padding=8)
        fr.pack(fill="both", expand=True)
        aw.outs["explain"] = aw._out(fr)
        self.aw = aw
        en = ov.english_for(para)
        aw.write("explain", [("Перевод в субтитрах:\n", "muted"), (para["text"] + "\n", "body"),
                             ("\nРазбираю…", "muted")])
        ov._center_near(w)

        def job():
            try:
                user = (f"Английский оригинал: {en}\n" if en else "Английский оригинал не распознан.\n") + \
                       f"Синхронный перевод: {para['text']}"
                res = ov.assistant.chat(ASSIST_SYSTEM + ov.assistant.context_block() + "\n" + PROMPTS["explain"],
                                        user, True)
                ov.root.after(0, lambda: self.show(res, para))
            except Exception as e:
                log_exc("Объяснение не удалось")
                err = friendly_error(e)
                ov.root.after(0, lambda: aw.write("explain", [(f"Не получилось: {err}", "muted")]))
        threading.Thread(target=job, daemon=True).start()

    def show(self, r, para):
        if not self.win.winfo_exists():
            return
        aw = self.aw
        parts = []
        if r.get("en"):
            parts += [("Оригинал\n", "h")] + aw.phrase(r["en"])
        parts += [("Точный перевод\n", "h"), (r.get("ru", "") + "\n", "body"),
                  ("Что имелось в виду\n", "h"), (r.get("meaning", "") + "\n", "body")]
        if r.get("phrases"):
            parts.append(("Выражения\n", "h"))
            for p in r["phrases"]:
                parts += [(p.get("en", "") + " — ", "body"), (p.get("ru", "") + "\n", "ru")]
                if p.get("note"):
                    parts.append(("   " + p["note"] + "\n", "muted"))
        aw.write("explain", parts)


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
    ui = Overlay(cfg, ctl, ui_q, tracker, router)
    Hotkeys(ui_q).start()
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
