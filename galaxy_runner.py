"""
GALAXY RUNNER - game ban phi thuyen kieu Jetpack Joyride, dieu khien bang tay (MediaPipe + OpenCV)
Hieu ung (no, dan, xu, set, cong dich chuyen...) lay tu thu vien pixelfx (MIT) cua patch-gg:
https://github.com/patch-gg/pixelfx  (da xuat thanh sprite sheet trong assets/fx)

Dieu khien:
  Tay TRAI : nhich len/xuong -> phi thuyen bay len/xuong (tuong doi, khong can gio tay cao)
  Tay PHAI : co nhe cac ngon tay lai -> BAN. Giu nguyen = tu dong ban lien tuc (hoac bat tay len = 1 phat)
  HAI TAY  : khi vong nang luong day, cham 2 ngon tro + 2 ngon cai vao nhau = ULTIMATE (xung EMP)
Phim: W/S hoac mui ten = len/xuong, SPACE = ban, E = ultimate, R = choi lai, C = can lai tay trai, T = doi trai/phai, ESC
"""
import argparse
import json
import math
import os
import random
import time
import urllib.request
import io
import tempfile
import queue
import threading
import wave
import zipfile

try:
    import winsound
except ImportError:           # khong phai Windows -> khong co tieng bip
    winsound = None

import cv2
import numpy as np

# ----------------------------------------------------------------- hang so
GW, GH, S = 360, 150, 2                 # do phan giai game (pixel) va he so phong to
VW, VH = GW * S, GH * S
CAM_W, CAM_H = 480, 360
WIN_W = VW
PANEL_W = WIN_W - CAM_W
WIN_H = CAM_H + VH
TW = GW * 2                              # chieu rong lop nen tuan hoan
CEIL_Y, FLOOR_Y = 17, GH - 17            # tran va san hanh lang
SHIP_X = 64
HERE = os.path.dirname(os.path.abspath(__file__))
FX_DIR = os.path.join(HERE, "assets", "fx")

MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
             "hand_landmarker/float16/latest/hand_landmarker.task")
MODEL_PATH = os.path.join(HERE, "hand_landmarker.task")
FACE_URL = ("https://storage.googleapis.com/mediapipe-models/face_landmarker/"
            "face_landmarker/float16/latest/face_landmarker.task")
FACE_PATH = os.path.join(HERE, "face_landmarker.task")
VOSK_URL = "https://alphacephei.com/vosk/models/vosk-model-small-en-us-0.15.zip"
VOSK_DIR = os.path.join(HERE, "vosk-model-small-en-us-0.15")

EYE_ON = 0.55                            # diem nham mat (blendshape eyeBlink, 0=mo 1=nham) -> xem so tren bang thong tin
EYE_HOLD = 0.20                          # phai giu nham mat >= 0.2s moi tinh (chop mat binh thuong khong tinh)
FLASH_FUSE = 1.5                         # tu luc bom dung lai den luc no (giay)
FLASH_BEEPS = (0.0, 0.5, 1.0, 1.25)      # thoi diem keu bip
FLASH_SAFE = 1.0                         # sau khi no bao lau thi keu "ting" (mo mat duoc)
GATE_FAR = SHIP_X + 170                  # tuong vao vung nay: bat dau lam cham thoi gian + vong tron thu nho
GATE_NEAR = SHIP_X + 18                  # tuong cham toi tau: het gio
# tu nhan dang -> ky tu (chinh sua o day neu micro nghe sai)
LETTER_WORDS = {"a": "A", "ay": "A", "ah": "A", "eh": "A",
                "b": "B", "be": "B", "bee": "B", "bay": "B",
                "c": "C", "see": "C", "sea": "C", "say": "C", "si": "C"}
# tu dai (de nhan dang hon nhieu): ALPHA / BRAVO / CHARLIE
NATO_WORDS = {"alpha": "A", "alfa": "A", "bravo": "B", "charlie": "C", "charley": "C"}
NATO_NAME = {"A": "ALPHA", "B": "BRAVO", "C": "CHARLIE"}

CURL_ON, CURL_OFF = 1.45, 1.70           # co tay phai: < CURL_ON = ban
FLICK_V = 0.95                           # bat tay phai len nhanh = 1 phat ban
CTRL_RANGE = 0.26                        # tay trai di chuyen ~26% chieu cao camera la quet het man hinh
STAGE_M = 260                            # do dai moi man (met) truoc khi boss xuat hien

HAND_CONNECTIONS = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (5, 9), (9, 10),
                    (10, 11), (11, 12), (9, 13), (13, 14), (14, 15), (15, 16), (13, 17), (17, 18),
                    (18, 19), (19, 20), (0, 17)]


def rgb(*c):
    return (int(c[2]), int(c[1]), int(c[0]))


# ----------------------------------------------------------------- MediaPipe
def ensure_model():
    if not os.path.exists(MODEL_PATH):
        print("Dang tai model hand_landmarker.task (~7MB) ...")
        urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)


class HandTracker:
    def __init__(self):
        import mediapipe as mp
        from mediapipe.tasks import python as mpt
        from mediapipe.tasks.python import vision
        ensure_model()
        opts = vision.HandLandmarkerOptions(
            base_options=mpt.BaseOptions(model_asset_path=MODEL_PATH),
            running_mode=vision.RunningMode.VIDEO, num_hands=2,
            min_hand_detection_confidence=0.5, min_hand_presence_confidence=0.5,
            min_tracking_confidence=0.5)
        self.mp = mp
        self.lm = vision.HandLandmarker.create_from_options(opts)
        self.last_ts = 0
        self.swap = False
        self.last = {"Left": None, "Right": None}
        self.last_seen = 0.0

    def process(self, bgr_mirrored):
        """Tay trai/phai duoc xac dinh theo VI TRI tren man hinh (khong dung nhan cua MediaPipe)."""
        ts = max(int(time.time() * 1000), self.last_ts + 1)
        self.last_ts = ts
        rgb_img = cv2.cvtColor(bgr_mirrored, cv2.COLOR_BGR2RGB)
        img = self.mp.Image(image_format=self.mp.ImageFormat.SRGB, data=rgb_img)
        res = self.lm.detect_for_video(img, ts)
        found = [np.array([[p.x, p.y] for p in lms], dtype=np.float32) for lms in res.hand_landmarks]
        now = time.time()
        if now - self.last_seen > 1.0:
            self.last = {"Left": None, "Right": None}
        hands = {}
        if len(found) >= 2:
            found = sorted(found, key=lambda p: p[0][0])[:2]
            hands["Left"], hands["Right"] = found[0], found[1]
        elif len(found) == 1:
            pts = found[0]
            w = pts[0]
            cands = [r for r in ("Left", "Right") if self.last[r] is not None]
            role = min(cands, key=lambda r: np.linalg.norm(self.last[r] - w)) if cands else \
                ("Left" if w[0] < 0.5 else "Right")
            hands[role] = pts
        if hands:
            self.last_seen = now
            for r in ("Left", "Right"):
                if r in hands:
                    self.last[r] = hands[r][0].copy()
        if self.swap:
            hands = {("Right" if k == "Left" else "Left"): v for k, v in hands.items()}
        return hands


# ----------------------------------------------------------------- am thanh bip (khong can cai them)
_beep_cache = {}
_beep_err = [False]
SND_DIR = os.path.join(tempfile.gettempdir(), "galaxy_runner_snd")


def _beep_file(freq, ms):
    path = _beep_cache.get((freq, ms))
    if path is None:
        os.makedirs(SND_DIR, exist_ok=True)
        path = os.path.join(SND_DIR, f"b{freq}_{ms}.wav")
        sr = 22050
        n = int(sr * ms / 1000)
        t = np.arange(n) / sr
        env = np.minimum(1.0, np.minimum(t / 0.008, (n / sr - t) / 0.01))
        wav = (np.sin(2 * math.pi * freq * t) * env * 0.6 * 32767).astype(np.int16)
        with wave.open(path, "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(sr)
            w.writeframes(wav.tobytes())
        _beep_cache[(freq, ms)] = path
    return path


def beep(freq=880, ms=90):
    """Phat tieng bip (Windows). Loi se in ra 1 lan; neu PlaySound hong thi dung winsound.Beep."""
    if winsound is None:
        return
    try:
        winsound.PlaySound(_beep_file(freq, ms), winsound.SND_FILENAME | winsound.SND_ASYNC)
    except Exception as e:
        if not _beep_err[0]:
            _beep_err[0] = True
            print("Loi am thanh (PlaySound):", e, "-> thu winsound.Beep")
        try:
            threading.Thread(target=winsound.Beep, args=(int(freq), int(ms)), daemon=True).start()
        except Exception:
            pass


# ----------------------------------------------------------------- khuon mat: nham mat (modality thu 2)
def ensure_face_model():
    if not os.path.exists(FACE_PATH):
        print("Dang tai model face_landmarker.task (~4MB) ...")
        urllib.request.urlretrieve(FACE_URL, FACE_PATH)


class FaceTracker:
    """MediaPipe FaceLandmarker + blendshapes: do muc nham cua 2 mat (0 = mo, 1 = nham)."""

    def __init__(self):
        import mediapipe as mp
        from mediapipe.tasks import python as mpt
        from mediapipe.tasks.python import vision
        ensure_face_model()
        opts = vision.FaceLandmarkerOptions(
            base_options=mpt.BaseOptions(model_asset_path=FACE_PATH),
            running_mode=vision.RunningMode.VIDEO, num_faces=1, output_face_blendshapes=True,
            min_face_detection_confidence=0.4, min_face_presence_confidence=0.4, min_tracking_confidence=0.4)
        self.mp = mp
        self.lm = vision.FaceLandmarker.create_from_options(opts)
        self.last_ts = 0

    def process(self, bgr_mirrored):
        ts = max(int(time.time() * 1000), self.last_ts + 1)
        self.last_ts = ts
        img = self.mp.Image(image_format=self.mp.ImageFormat.SRGB, data=cv2.cvtColor(bgr_mirrored, cv2.COLOR_BGR2RGB))
        res = self.lm.detect_for_video(img, ts)
        if not res.face_blendshapes:
            return False, 0.0
        sc = {c.category_name: c.score for c in res.face_blendshapes[0]}
        return True, min(sc.get("eyeBlinkLeft", 0.0), sc.get("eyeBlinkRight", 0.0))   # ca 2 mat phai nham


class Eyes:
    def __init__(self):
        self.v, self.t, self.found, self.closed = 0.0, 0.0, False, False

    def update(self, found, blink, dt, key=False):
        self.found = found
        self.v += ((blink if found else 0.0) - self.v) * min(1.0, dt * 20)
        shut = self.v > EYE_ON or key
        self.t = self.t + dt if shut else 0.0
        self.closed = self.t >= EYE_HOLD


# ----------------------------------------------------------------- giong noi (modality thu 3, tuy chon)
def ensure_vosk_model():
    if os.path.isdir(VOSK_DIR):
        return
    zp = os.path.join(HERE, "vosk-model.zip")
    print("Dang tai model giong noi vosk (~40MB), chi can tai 1 lan ...")
    urllib.request.urlretrieve(VOSK_URL, zp)
    with zipfile.ZipFile(zp) as z:
        z.extractall(HERE)
    os.remove(zp)


class VoiceListener:
    """Nghe micro (offline bang Vosk), chi nhan dang cac tu a / b / c."""

    def __init__(self, device=None):
        import sounddevice as sd
        from vosk import Model, KaldiRecognizer, SetLogLevel
        SetLogLevel(-1)
        ensure_vosk_model()
        self.rec = KaldiRecognizer(Model(VOSK_DIR), 16000, json.dumps(list(LETTER_WORDS) + list(NATO_WORDS) + ["[unk]"]))
        self.q, self.events = queue.Queue(), queue.Queue()
        self.raw, self.raw_t, self.level, self.running = "", 0.0, 0.0, True
        self.peak, self.t0 = 0.0, time.time()
        info = sd.query_devices(device, "input")          # loi o day = may khong co micro / chua cap quyen
        self.name = info["name"]
        self.sr = 16000
        try:
            self.stream = sd.RawInputStream(samplerate=16000, blocksize=1600, dtype="int16", channels=1,
                                            device=device, callback=self._cb)
        except Exception:                                  # micro khong ho tro 16kHz -> dung toc do mac dinh roi doi ve 16kHz
            self.sr = int(info["default_samplerate"])
            self.stream = sd.RawInputStream(samplerate=self.sr, blocksize=int(self.sr * 0.1), dtype="int16", channels=1,
                                            device=device, callback=self._cb)
        self.stream.start()
        threading.Thread(target=self._run, daemon=True).start()

    def _cb(self, data, frames, tm, status):
        a = np.frombuffer(bytes(data), np.int16)
        self.level = min(1.0, float(np.abs(a).mean()) / 2500.0)
        self.peak = max(self.peak, self.level)
        if self.sr != 16000:
            n = int(len(a) * 16000 / self.sr)
            a = np.interp(np.linspace(0, len(a) - 1, n), np.arange(len(a)), a.astype(np.float32)).astype(np.int16)
        self.q.put(a.tobytes())

    def _run(self):
        while self.running:
            try:
                b = self.q.get(timeout=0.2)
            except queue.Empty:
                continue
            final = self.rec.AcceptWaveform(b)
            txt = json.loads(self.rec.Result() if final else self.rec.PartialResult()).get("text" if final else "partial", "")
            words = [w for w in txt.split() if w != "[unk]"]
            if words:
                self.raw, self.raw_t = " ".join(words), time.time()
            for w in reversed(words):
                # tu dai (alpha/bravo/charlie): nhan ngay; chu don a/b/c: chi nhan khi cau noi ket thuc (do nham)
                L = NATO_WORDS.get(w) or (LETTER_WORDS.get(w) if final else None)
                if L:
                    self.events.put(L)
                    self.rec.Reset()
                    break

    def poll(self):
        out = None
        while not self.events.empty():
            out = self.events.get()
        return out

    def heard(self):
        return self.raw if time.time() - self.raw_t < 3.0 else ""


def dist(a, b):
    return math.hypot((a[0] - b[0]) * CAM_W / CAM_H, a[1] - b[1])


class Gestures:
    """landmark -> lenh game: ly (0..1), shoot (su kien), hold (dang co tay), ult."""

    def __init__(self):
        self.ly = 0.5
        self.center = None
        self.l_gap = 9.0
        self.curl = 2.0
        self.armed = True
        self.hold = False
        self.r_prev = None
        self.r_gap = 9.0
        self.r_vy = 0.0
        self.shoot_cd = 0.0
        self.ult_t = 0.0
        self.has_l = self.has_r = False
        self.ult_sign = False
        self.l_px = self.r_px = None

    def recenter(self):
        self.center = None

    def update(self, hands, dt):
        dt = max(dt, 1e-3)
        out = {"shoot": False, "ult": False}
        L, R = hands.get("Left"), hands.get("Right")
        self.has_l, self.has_r = L is not None, R is not None
        self.l_px = self.r_px = None
        self.shoot_cd = max(0.0, self.shoot_cd - dt)
        if L is None:
            self.l_gap += dt
        else:
            y = float((L[0][1] + L[9][1]) / 2)
            if self.center is None or self.l_gap > 0.7:
                self.center = y
            self.l_gap = 0.0
            raw = 0.5 + (y - self.center) / CTRL_RANGE
            if raw > 1:
                self.center, raw = y - CTRL_RANGE / 2, 1.0
            elif raw < 0:
                self.center, raw = y + CTRL_RANGE / 2, 0.0
            self.ly += (raw - self.ly) * 0.55
            self.l_px = (int(L[9][0] * CAM_W), int(L[9][1] * CAM_H))
        self.hold = False
        if R is not None:
            y = float((R[0][1] + R[9][1]) / 2)
            if self.r_prev is None or self.r_gap > 0.7:
                self.r_prev, self.r_vy = y, 0.0
            raw_v = (y - self.r_prev) / dt
            self.r_prev = y
            self.r_vy += (raw_v - self.r_vy) * 0.6
            self.r_gap = 0.0
            self.r_px = (int(R[9][0] * CAM_W), int(R[9][1] * CAM_H))
            size = dist(R[0], R[9]) + 1e-6
            self.curl = float(np.mean([dist(R[i], R[0]) for i in (8, 12, 16, 20)]) / size)
            self.hold = self.curl < CURL_ON
            if self.armed and self.hold:
                out["shoot"] = True
                self.armed = False
            elif not self.armed and self.curl > CURL_OFF:
                self.armed = True
            if self.r_vy < -FLICK_V and self.shoot_cd <= 0:
                out["shoot"] = True
                self.shoot_cd = 0.18
        else:
            self.r_gap += dt
            self.r_vy *= 0.8
        self.ult_sign = False
        if L is not None and R is not None:
            size = (dist(L[0], L[9]) + dist(R[0], R[9])) / 2
            self.ult_sign = dist(L[8], R[8]) < 0.9 * size and dist(L[4], R[4]) < 0.9 * size
        self.ult_t = self.ult_t + dt if self.ult_sign else max(0.0, self.ult_t - dt * 2)
        if self.ult_t > 0.25:
            out["ult"] = True
            self.ult_t = -0.8
        return out


# ----------------------------------------------------------------- tai nguyen pixelfx
class Sheet:
    """Mot hieu ung pixelfx (sprite sheet RGBA) -> danh sach khung hinh, co cache theo ti le/lat."""

    def __init__(self, name):
        meta = json.load(open(os.path.join(FX_DIR, name + ".json")))
        im = cv2.imread(os.path.join(FX_DIR, name + ".png"), cv2.IMREAD_UNCHANGED)
        self.n, self.w, self.h, cols = meta["n"], meta["w"], meta["h"], meta["cols"]
        self.fps, self.loop = meta["fps"], meta["loop"]
        self.frames = [im[(i // cols) * self.h:(i // cols + 1) * self.h, (i % cols) * self.w:(i % cols + 1) * self.w]
                       for i in range(self.n)]
        self.cache = {}

    def frame(self, i, scale=1.0, flip=False):
        key = (i, scale, flip)
        f = self.cache.get(key)
        if f is None:
            f = self.frames[i]
            if flip:
                f = cv2.flip(f, 1)
            if scale != 1.0:
                f = cv2.resize(f, (max(1, int(f.shape[1] * scale)), max(1, int(f.shape[0] * scale))),
                               interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_NEAREST)
            f = np.ascontiguousarray(f)
            self.cache[key] = f
        return f


def blit(dst, spr, x, y, add=False):
    """Ve sprite BGRA len anh BGR tai goc tren-trai (x, y)."""
    h, w = spr.shape[:2]
    x, y = int(x), int(y)
    x0, y0, x1, y1 = max(x, 0), max(y, 0), min(x + w, dst.shape[1]), min(y + h, dst.shape[0])
    if x0 >= x1 or y0 >= y1:
        return
    s = spr[y0 - y:y1 - y, x0 - x:x1 - x]
    a = s[..., 3:4].astype(np.uint16)
    d = dst[y0:y1, x0:x1]
    if add:
        d[:] = np.minimum(255, d.astype(np.uint16) + (s[..., :3].astype(np.uint16) * a // 255)).astype(np.uint8)
    else:
        d[:] = ((d.astype(np.uint16) * (255 - a) + s[..., :3].astype(np.uint16) * a) // 255).astype(np.uint8)


SHIP_NAMES = ("FALCON", "PROSPECTOR", "PHOENIX", "NEBULA")
WEAPONS = (
    dict(cd=0.15, offs=[0], vys=[0], tint="cyan", pierce=0, scale=0.4),
    dict(cd=0.21, offs=[-4, 4], vys=[0, 0], tint="yellow", pierce=0, scale=0.4),
    dict(cd=0.17, offs=[0], vys=[0], tint="red", pierce=2, scale=0.52),
    dict(cd=0.19, offs=[0, 0, 0], vys=[-34, 0, 34], tint="magenta", pierce=0, scale=0.38),
)
TINTS = {
    "yellow": [[0, 0, 1], [0, 1, 0], [1, 0, 0]],
    "red": [[0, 0, 0.1], [0, 0.5, 0], [1, 0, 0]],
    "magenta": [[1, 0, 0], [0, 0.2, 0], [0.95, 0, 0]],
    "blue": [[0, 0, 1], [0, 1, 0], [1, 0, 0]],
    "violet": [[1, 0, 0], [0, 0.35, 0], [0.9, 0, 0]],
}
THRUST_TINT = ("blue", None, None, "violet")
NEEDED_FX = ("coin", "heart", "star", "collect", "bolt", "muzzle", "hitspark", "zap", "electrified", "explosion",
             "blast", "poof", "emp", "warpin", "warpout", "portal", "thrust", "warn", "slam")
ADD_FX = {"explosion", "emp", "hitflash", "hitspark", "collect", "zap", "warpin", "warpout", "portal", "muzzle",
          "thrust", "warn", "electrified", "bolt", "ebolt", "disc"}


class FxPlayer:
    def __init__(self):
        self.sheets = {}
        for name in NEEDED_FX:
            self.sheets[name] = Sheet(name)
        self.live = []

    def spawn(self, name, x, y, scale=1.0, flip=False, loop=False, dur=None, speed=1.0, vx=0.0, vy=0.0):
        if name in self.sheets:
            self.live.append(dict(name=name, x=x, y=y, t=0.0, scale=scale, flip=flip, loop=loop, dur=dur,
                                  speed=speed, vx=vx, vy=vy))

    def update(self, dt):
        for e in self.live:
            e["t"] += dt
            e["x"] += e["vx"] * dt
            e["y"] += e["vy"] * dt
        keep = []
        for e in self.live:
            sh = self.sheets[e["name"]]
            i = int(e["t"] * sh.fps * e["speed"])
            if e["dur"] is not None and e["t"] > e["dur"]:
                continue
            if i >= sh.n and not (e["loop"] or (sh.loop and e["dur"] is not None)):
                continue
            keep.append(e)
        self.live = keep

    def draw(self, f, only=None):
        for e in self.live:
            sh = self.sheets[e["name"]]
            i = int(e["t"] * sh.fps * e["speed"])
            i = i % sh.n if (e["loop"] or sh.loop) else min(i, sh.n - 1)
            spr = sh.frame(i, e["scale"], e["flip"])
            blit(f, spr, e["x"] - spr.shape[1] / 2, e["y"] - spr.shape[0] / 2, e["name"] in ADD_FX)


# ----------------------------------------------------------------- ve pixel bang code
class Paint:
    def __init__(self, w, h):
        self.img = np.zeros((h, w, 3), np.uint8)
        self.m = np.zeros((h, w), np.uint8)

    def poly(self, pts, col):
        p = np.array(pts, np.int32)
        cv2.fillPoly(self.img, [p], col)
        cv2.fillPoly(self.m, [p], 255)

    def rect(self, x0, y0, x1, y1, col):
        cv2.rectangle(self.img, (x0, y0), (x1, y1), col, -1)
        cv2.rectangle(self.m, (x0, y0), (x1, y1), 255, -1)

    def circle(self, x, y, r, col):
        cv2.circle(self.img, (x, y), r, col, -1)
        cv2.circle(self.m, (x, y), r, 255, -1)

    def ellipse(self, x, y, a, b, col, ang=0):
        cv2.ellipse(self.img, (x, y), (a, b), ang, 0, 360, col, -1)
        cv2.ellipse(self.m, (x, y), (a, b), ang, 0, 360, 255, -1)

    def line(self, a, b, col, th=1):
        cv2.line(self.img, a, b, col, th)
        cv2.line(self.m, a, b, 255, th)

    def px(self, x, y, col):
        if 0 <= y < self.img.shape[0] and 0 <= x < self.img.shape[1]:
            self.img[y, x] = col
            self.m[y, x] = 255

    def done(self, outline=(30, 16, 36)):
        h, w = self.m.shape
        ker = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], np.uint8)
        edge = (cv2.dilate(self.m, ker) > 0) & (self.m == 0)
        out = np.zeros((h, w, 4), np.uint8)
        out[..., :3] = self.img
        out[..., 3] = self.m
        out[edge, :3] = outline
        out[edge, 3] = 255
        return out


def make_ship_falcon():
    p = Paint(42, 28)
    p.rect(2, 11, 8, 18, rgb(80, 84, 110))
    p.poly([(36, 14), (30, 10), (14, 9), (8, 11), (6, 14), (8, 17), (14, 19), (30, 18)], rgb(70, 140, 235))
    p.poly([(18, 9), (10, 3), (5, 3), (9, 10)], rgb(48, 86, 170))
    p.poly([(18, 19), (10, 25), (5, 25), (9, 18)], rgb(48, 86, 170))
    p.line((6, 4), (10, 4), rgb(255, 90, 90), 1)
    p.line((6, 24), (10, 24), rgb(255, 90, 90), 1)
    p.poly([(31, 12), (26, 10), (14, 10), (10, 12)], rgb(150, 205, 255))
    p.line((10, 17), (30, 17), rgb(40, 80, 160), 1)
    p.ellipse(24, 13, 5, 3, rgb(40, 205, 235))
    p.px(22, 11, rgb(255, 255, 255))
    p.px(23, 11, rgb(210, 250, 255))
    p.rect(34, 15, 39, 16, rgb(160, 165, 185))
    p.rect(2, 12, 3, 17, rgb(255, 170, 60))
    return p.done()



def make_ship_prospector():
    p = Paint(48, 32)
    p.rect(2, 12, 8, 21, rgb(70, 72, 88))
    p.poly([(38, 17), (34, 11), (14, 10), (8, 13), (6, 17), (8, 21), (14, 24), (34, 23)], rgb(238, 142, 40))
    p.poly([(33, 13), (28, 11), (14, 11), (10, 13)], rgb(255, 208, 96))
    p.rect(12, 4, 28, 9, rgb(112, 120, 152))
    p.rect(12, 24, 28, 29, rgb(112, 120, 152))
    p.rect(14, 6, 26, 7, rgb(255, 208, 60))
    p.rect(14, 26, 26, 27, rgb(255, 208, 60))
    p.poly([(38, 14), (47, 17), (38, 20)], rgb(176, 180, 200))
    p.line((41, 14), (42, 20), rgb(90, 94, 116), 1)
    p.line((44, 15), (44, 19), rgb(90, 94, 116), 1)
    p.ellipse(25, 16, 5, 3, rgb(60, 222, 210))
    p.px(23, 14, rgb(255, 255, 255))
    p.rect(2, 14, 3, 20, rgb(255, 170, 60))
    for x in (10, 16, 22):
        p.px(x, 20, rgb(150, 80, 20))
    return p.done()


def make_ship_phoenix():
    p = Paint(48, 32)
    p.poly([(2, 14), (8, 16), (2, 18)], rgb(255, 214, 80))
    p.poly([(40, 16), (32, 12), (14, 11), (7, 14), (7, 18), (14, 21), (32, 20)], rgb(226, 62, 50))
    p.poly([(30, 11), (20, 3), (9, 0), (12, 6), (16, 11)], rgb(255, 150, 40))
    p.poly([(30, 21), (20, 29), (9, 32), (12, 26), (16, 21)], rgb(255, 150, 40))
    p.poly([(22, 10), (16, 5), (11, 3), (14, 9)], rgb(255, 214, 80))
    p.poly([(22, 22), (16, 27), (11, 29), (14, 23)], rgb(255, 214, 80))
    p.poly([(34, 13), (28, 12), (16, 12), (12, 14)], rgb(255, 130, 110))
    p.ellipse(27, 16, 5, 3, rgb(255, 214, 70))
    p.px(25, 14, rgb(255, 255, 255))
    p.poly([(40, 16), (46, 16), (40, 17)], rgb(255, 235, 150))
    return p.done()


def make_ship_nebula():
    p = Paint(48, 32)
    p.poly([(44, 16), (36, 12), (18, 11), (8, 13), (4, 16), (8, 19), (18, 21), (36, 20)], rgb(204, 194, 255))
    p.poly([(28, 11), (18, 4), (10, 1), (6, 4), (12, 7), (18, 11)], rgb(132, 82, 224))
    p.poly([(28, 21), (18, 28), (10, 31), (6, 28), (12, 25), (18, 21)], rgb(132, 82, 224))
    p.poly([(40, 14), (34, 12), (18, 12), (12, 14)], rgb(240, 232, 255))
    p.line((10, 16), (40, 16), rgb(150, 110, 230), 1)
    p.circle(20, 16, 3, rgb(255, 90, 230))
    p.px(20, 16, rgb(255, 255, 255))
    p.ellipse(31, 15, 5, 2, rgb(40, 20, 90))
    p.px(29, 14, rgb(120, 255, 255))
    p.px(30, 14, rgb(120, 255, 255))
    p.rect(2, 14, 3, 18, rgb(130, 230, 255))
    return p.done()


def make_ship(i):
    return (make_ship_falcon, make_ship_prospector, make_ship_phoenix, make_ship_nebula)[i % 4]()


def make_raider():
    p = Paint(40, 30)
    p.poly([(2, 15), (8, 9), (30, 7), (36, 11), (37, 19), (30, 23), (8, 21)], rgb(176, 104, 48))
    p.rect(6, 3, 24, 8, rgb(98, 86, 82))
    p.rect(6, 22, 24, 27, rgb(98, 86, 82))
    p.rect(0, 11, 7, 13, rgb(140, 140, 160))
    p.rect(0, 17, 7, 19, rgb(140, 140, 160))
    p.line((12, 9), (12, 21), rgb(120, 70, 30), 1)
    p.line((22, 8), (22, 22), rgb(120, 70, 30), 1)
    p.ellipse(15, 15, 4, 3, rgb(255, 230, 90))
    p.px(14, 14, rgb(255, 255, 255))
    p.rect(32, 13, 35, 17, rgb(255, 150, 60))
    return p.done()


def make_wisp(v):
    p = Paint(34, 26)
    p.poly([(16, 8), (31, 13 + v), (16, 18)], rgb(255, 120, 30))
    p.poly([(16, 10), (26, 13 + v), (16, 16)], rgb(255, 200, 70))
    p.circle(11, 13, 8, rgb(255, 110, 30))
    p.circle(11, 13, 5, rgb(255, 210, 80))
    p.circle(11, 13, 2, rgb(255, 255, 230))
    p.px(7, 10, rgb(60, 10, 10))
    p.px(7, 16, rgb(60, 10, 10))
    return p.done()


def make_wraith():
    p = Paint(34, 36)
    p.ellipse(17, 13, 13, 11, rgb(150, 100, 230))
    p.poly([(4, 14), (30, 14), (30, 31), (26, 27), (22, 33), (17, 27), (12, 33), (8, 27), (4, 31)], rgb(150, 100, 230))
    p.ellipse(17, 13, 10, 8, rgb(196, 156, 255))
    p.rect(8, 10, 13, 15, rgb(30, 10, 60))
    p.rect(20, 10, 25, 15, rgb(30, 10, 60))
    p.px(10, 12, rgb(255, 120, 255))
    p.px(22, 12, rgb(255, 120, 255))
    p.rect(12, 20, 21, 21, rgb(60, 30, 110))
    return p.done()


def make_rock(r, seed, base):
    rnd = random.Random(seed)
    n = 11
    c = r + 2
    p = Paint(2 * c, 2 * c)
    pts = [(c + r * (0.78 + 0.28 * rnd.random()) * math.cos(2 * math.pi * i / n),
            c + r * (0.78 + 0.28 * rnd.random()) * math.sin(2 * math.pi * i / n)) for i in range(n)]
    p.poly(pts, base)
    hi = [(c + (x - c) * 0.6 - r * 0.15, c + (y - c) * 0.6 - r * 0.15) for x, y in pts]
    p.poly(hi, tuple(min(255, int(v * 1.25)) for v in base))
    for _ in range(max(1, r // 4)):
        cx, cy = c + rnd.randint(-r // 2, r // 2), c + rnd.randint(-r // 2, r // 2)
        p.circle(cx, cy, max(1, r // 5), tuple(int(v * 0.7) for v in base))
    return p.done()



def make_stone_wall(seed, W=42):
    """Buc tuong da go ghe: vien rang cua, nhieu tang da khoi ghep, vet nut, reu, o khac ky tu o giua."""
    H = FLOOR_Y - CEIL_Y + 6
    rnd = random.Random(seed)
    nr = np.random.RandomState(seed)
    yy, xx = np.mgrid[0:H, 0:W]
    xl, xr = np.zeros(H, int), np.zeros(H, int)
    cl, cr, y = 5, W - 5, 0
    while y < H:
        seg = rnd.randint(3, 7)
        cl = int(np.clip(cl + rnd.randint(-3, 3), 1, 7))
        cr = int(np.clip(cr + rnd.randint(-3, 3), W - 8, W - 2))
        xl[y:y + seg], xr[y:y + seg] = cl, cr
        y += seg
    for k in range(14):                                    # chan tuong phinh ra nhu dong da vun
        xl[H - 14 + k] = max(0, xl[H - 14 + k] - int(4 * k / 13))
        xr[H - 14 + k] = min(W - 1, xr[H - 14 + k] + int(4 * k / 13))
    for k in range(8):
        xl[k] = max(0, xl[k] - int(3 * (8 - k) / 8))
        xr[k] = min(W - 1, xr[k] + int(3 * (8 - k) / 8))
    top = np.zeros(W, int)
    bot = np.zeros(W, int)
    x = 0
    while x < W:
        seg = rnd.randint(2, 5)
        top[x:x + seg], bot[x:x + seg] = rnd.randint(0, 3), rnd.randint(0, 3)
        x += seg
    mask = (xx >= xl[:, None]) & (xx <= xr[:, None]) & (yy >= top[None, :]) & (yy <= (H - 1 - bot)[None, :])
    # cac khoi da (Voronoi), moi khoi 1 mau
    n = 46
    sx_ = nr.uniform(0, W, n)
    sy_ = nr.uniform(0, H, n)
    d = (xx[..., None] - sx_) ** 2 * 1.0 + (yy[..., None] - sy_) ** 2 * 1.5
    cell = d.argmin(-1)
    pal = [rgb(122, 112, 130), rgb(104, 94, 114), rgb(134, 124, 140), rgb(94, 86, 104), rgb(114, 102, 112), rgb(142, 130, 138)]
    base = np.array([pal[rnd.randrange(len(pal))] for _ in range(n)], np.float32)
    img = base[cell].copy()
    img *= (1.12 - 0.3 * xx / W)[..., None]                       # sang ben trai, toi ben phai
    img += nr.randint(-9, 10, (H, W, 1))                          # hat da
    right = np.roll(cell, -1, axis=1) != cell
    below = np.roll(cell, -1, axis=0) != cell
    left = np.roll(cell, 1, axis=1) != cell
    above = np.roll(cell, 1, axis=0) != cell
    img[right | below] *= 0.55                                    # khe giua cac khoi
    img[(left | above) & ~(right | below)] *= 1.22               # canh sang
    # vet nut
    for _ in range(4):
        cx, cy = rnd.randint(8, W - 8), rnd.randint(4, H - 4)
        for _ in range(rnd.randint(10, 22)):
            if 0 <= cy < H and 0 <= cx < W:
                img[cy, cx] *= 0.35
            cx += rnd.choice((-1, 0, 1))
            cy += rnd.choice((0, 1, 1))
    # reu / bui xanh o chan cac khoi
    for _ in range(40):
        cx, cy = rnd.randint(0, W - 1), rnd.randint(0, H - 1)
        if mask[cy, cx] and (below[cy, cx] or cy > H - 22):
            img[cy, cx] = (0.5 * img[cy, cx] + 0.5 * np.array(rgb(78, 120, 72)))
    # vien toi + bong
    er = cv2.erode(mask.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    img[mask & ~er] = rgb(26, 20, 34)
    img[mask & (xx > xr[:, None] - 3) & er] *= 0.75
    # o khac ky tu (khoet vao tuong)
    mid = H // 2
    x0, x1, y0, y1 = W // 2 - 12, W // 2 + 12, mid - 13, mid + 13
    img[y0:y1 + 1, x0:x1 + 1] = rgb(20, 16, 30)
    img[y0:y0 + 2, x0:x1 + 1] = rgb(48, 42, 58)
    img[y0:y1 + 1, x0:x0 + 2] = rgb(48, 42, 58)
    img[y1 - 1:y1 + 1, x0:x1 + 1] = rgb(160, 150, 168)
    img[y0:y1 + 1, x1 - 1:x1 + 1] = rgb(160, 150, 168)
    out = np.zeros((H, W, 4), np.uint8)
    out[..., :3] = np.clip(img, 0, 255).astype(np.uint8)
    out[..., 3] = mask.astype(np.uint8) * 255
    return out


def make_fighter():
    p = Paint(34, 24)
    p.poly([(2, 12), (9, 8), (24, 7), (30, 10), (31, 14), (24, 17), (9, 16)], rgb(200, 60, 80))
    p.poly([(22, 7), (28, 2), (31, 2), (26, 9)], rgb(120, 30, 60))
    p.poly([(22, 17), (28, 22), (31, 22), (26, 15)], rgb(120, 30, 60))
    p.poly([(8, 10), (14, 9), (20, 9), (14, 11)], rgb(255, 150, 160))
    p.ellipse(11, 12, 4, 2, rgb(255, 220, 90))
    p.px(10, 11, rgb(255, 255, 255))
    p.rect(0, 13, 4, 13, rgb(170, 170, 190))
    p.rect(28, 11, 30, 14, rgb(255, 150, 60))
    return p.done()


def make_node():
    p = Paint(14, 14)
    p.rect(3, 2, 10, 11, rgb(96, 104, 130))
    p.rect(3, 2, 10, 3, rgb(150, 160, 190))
    p.circle(6, 6, 3, rgb(40, 30, 60))
    p.circle(6, 6, 2, rgb(255, 220, 90))
    p.px(6, 6, rgb(255, 255, 255))
    return p.done()


def make_missile():
    p = Paint(30, 12)
    p.rect(6, 3, 22, 8, rgb(190, 195, 215))
    p.rect(6, 7, 22, 8, rgb(120, 126, 150))
    p.poly([(22, 3), (28, 5), (28, 6), (22, 8)], rgb(235, 60, 70))
    p.poly([(6, 3), (2, 0), (9, 3)], rgb(235, 60, 70))
    p.poly([(6, 8), (2, 11), (9, 8)], rgb(235, 60, 70))
    p.rect(12, 4, 13, 7, rgb(255, 220, 90))
    return cv2.flip(p.done(), 1)   # mui huong sang trai


def make_orb(col, r=4):
    p = Paint(r * 2 + 4, r * 2 + 4)
    c = r + 2
    p.circle(c, c, r, col)
    p.circle(c, c, max(r - 2, 1), rgb(255, 245, 235))
    return p.done()


def boss_sentry():
    p = Paint(68, 84)
    p.rect(10, 16, 58, 68, rgb(70, 84, 120))
    p.rect(14, 20, 54, 64, rgb(96, 114, 156))
    p.rect(14, 20, 54, 22, rgb(140, 160, 205))
    for y in (30, 54):
        p.rect(16, y, 52, y, rgb(60, 72, 104))
    for (x, y) in ((17, 24), (50, 24), (17, 60), (50, 60)):
        p.px(x, y, rgb(200, 210, 235))
    p.circle(34, 42, 15, rgb(24, 26, 56))
    p.circle(34, 42, 11, rgb(255, 70, 80))
    p.circle(34, 42, 6, rgb(255, 215, 110))
    p.circle(34, 42, 2, rgb(255, 255, 255))
    p.rect(1, 26, 12, 35, rgb(120, 128, 160))
    p.rect(1, 49, 12, 58, rgb(120, 128, 160))
    p.rect(0, 29, 3, 32, rgb(255, 150, 60))
    p.rect(0, 52, 3, 55, rgb(255, 150, 60))
    p.line((34, 16), (34, 6), rgb(150, 160, 190), 1)
    p.circle(34, 5, 2, rgb(255, 80, 80))
    p.rect(18, 68, 26, 76, rgb(80, 90, 120))
    p.rect(42, 68, 50, 76, rgb(80, 90, 120))
    p.rect(19, 77, 25, 79, rgb(255, 170, 60))
    p.rect(43, 77, 49, 79, rgb(255, 170, 60))
    return p.done()


def boss_maw():
    p = Paint(80, 80)
    p.circle(40, 40, 34, rgb(118, 96, 90))
    for (x, y, r) in ((20, 22, 12), (56, 20, 11), (60, 52, 12), (30, 60, 11), (62, 36, 9)):
        p.circle(x, y, r, rgb(130, 108, 100))
    p.circle(30, 28, 15, rgb(148, 126, 116))
    for (x, y, r) in ((50, 24, 4), (54, 56, 5), (42, 66, 3)):
        p.circle(x, y, r, rgb(86, 68, 66))
    p.ellipse(24, 46, 17, 13, rgb(34, 10, 24))
    p.poly([(10, 40), (14, 32), (18, 40)], rgb(245, 240, 230))
    p.poly([(20, 37), (25, 29), (30, 37)], rgb(245, 240, 230))
    p.poly([(10, 52), (14, 60), (18, 52)], rgb(245, 240, 230))
    p.poly([(20, 56), (25, 62), (30, 56)], rgb(245, 240, 230))
    p.circle(22, 20, 4, rgb(255, 150, 40))
    p.circle(36, 18, 4, rgb(255, 150, 40))
    p.px(22, 20, rgb(255, 255, 200))
    p.px(36, 18, rgb(255, 255, 200))
    return p.done()


def boss_wyrm_head():
    p = Paint(50, 40)
    p.poly([(2, 22), (14, 10), (34, 8), (46, 14), (46, 30), (34, 34), (14, 32)], rgb(190, 70, 40))
    p.poly([(24, 8), (30, 0), (36, 2), (34, 10)], rgb(230, 190, 120))
    p.poly([(24, 34), (30, 40), (36, 38), (34, 31)], rgb(230, 190, 120))
    p.poly([(4, 24), (16, 20), (30, 24), (16, 30)], rgb(60, 14, 20))
    p.poly([(6, 24), (9, 20), (12, 24)], rgb(250, 240, 220))
    p.poly([(14, 24), (17, 20), (20, 24)], rgb(250, 240, 220))
    p.circle(30, 16, 4, rgb(255, 230, 80))
    p.px(30, 16, rgb(120, 20, 20))
    p.rect(20, 12, 36, 12, rgb(255, 150, 80))
    return p.done()


def boss_wyrm_seg():
    p = Paint(26, 26)
    p.circle(13, 13, 11, rgb(150, 50, 35))
    p.circle(13, 13, 8, rgb(190, 78, 44))
    p.circle(13, 13, 4, rgb(255, 150, 50))
    p.px(12, 12, rgb(255, 240, 150))
    return p.done()


def boss_seer():
    p = Paint(84, 68)
    p.ellipse(42, 34, 38, 24, rgb(48, 34, 92))
    p.ellipse(42, 34, 32, 18, rgb(236, 226, 255))
    p.circle(42, 34, 13, rgb(170, 80, 255))
    p.circle(42, 34, 8, rgb(70, 20, 130))
    p.ellipse(42, 34, 3, 7, rgb(255, 80, 200))
    p.px(40, 30, rgb(255, 255, 255))
    p.poly([(6, 34), (18, 12), (22, 34)], rgb(120, 70, 200))
    p.poly([(78, 34), (66, 12), (62, 34)], rgb(120, 70, 200))
    p.poly([(14, 34), (22, 56), (28, 36)], rgb(100, 60, 180))
    p.poly([(70, 34), (62, 56), (56, 36)], rgb(100, 60, 180))
    p.line((16, 22), (68, 22), rgb(160, 120, 255), 1)
    return p.done()


def tinted_white(spr):
    out = spr.copy()
    out[..., :3] = np.where(out[..., 3:4] > 0, 255, 0)
    return out


def dither_band(top, bot, h, w, levels=7):
    t = np.linspace(0, 1, h)[:, None]
    bayer = np.array([[0, 8, 2, 10], [12, 4, 14, 6], [3, 11, 1, 9], [15, 7, 13, 5]], np.float32) / 16.0
    thr = np.tile(bayer, (h // 4 + 1, w // 4 + 1))[:h, :w]
    q = np.floor(t * levels + thr[:, :1] * 0 + (thr - 0.5)) / levels
    q = np.clip(np.broadcast_to(t, (h, w)) * 0 + np.floor(np.broadcast_to(t, (h, w)) * levels + thr) / levels, 0, 1)
    top, bot = np.array(top, np.float32), np.array(bot, np.float32)
    return (top + (bot - top) * q[..., None]).astype(np.uint8)


# ----------------------------------------------------------------- man choi (nen)
STAGES = [
    dict(name="LAB-01", boss="SENTRY CORE", sky=((6, 10, 32), (28, 64, 130)), planet=(90, 150, 230), wall=(34, 46, 78),
         wall2=(48, 64, 104), light=(110, 210, 255), metal=(54, 64, 92), stripe=(240, 196, 50), accent=(60, 220, 255),
         kind="lab"),
    dict(name="ASTEROID-4", boss="ROCK MAW", sky=((18, 8, 30), (80, 46, 84)), planet=(230, 140, 90), wall=(66, 48, 52),
         wall2=(88, 64, 66), light=(255, 170, 90), metal=(78, 58, 60), stripe=(230, 130, 40), accent=(255, 150, 60),
         kind="rock"),
    dict(name="MAGMA-9", boss="MAGMA WYRM", sky=((30, 4, 6), (140, 34, 16)), planet=(255, 120, 40), wall=(52, 20, 22),
         wall2=(76, 30, 28), light=(255, 140, 40), metal=(62, 28, 28), stripe=(255, 110, 30), accent=(255, 110, 30),
         kind="lava"),
    dict(name="VOID-0", boss="VOID SEER", sky=((4, 2, 20), (40, 20, 100)), planet=(180, 110, 255), wall=(30, 20, 66),
         wall2=(48, 30, 100), light=(220, 130, 255), metal=(42, 28, 84), stripe=(200, 90, 255), accent=(230, 100, 255),
         kind="void"),
]



def add_glow(img, cx, cy, r, col, k=1.0, steps=6):
    yy, xx = np.mgrid[0:GH, 0:TW].astype(np.float32)
    d = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2) / r
    a = np.floor(np.clip(1 - d, 0, 1) ** 2 * k * steps) / steps
    out = img.astype(np.float32) + a[..., None] * np.array(col, np.float32)
    img[:] = np.clip(out, 0, 255).astype(np.uint8)


def sphere(img, cx, cy, r, base, bands=0, band_col=None, lx=-0.55, ly=-0.5, dark=0.28, spots=()):
    yy, xx = np.mgrid[0:GH, 0:TW].astype(np.float32)
    nx, ny = (xx - cx) / r, (yy - cy) / r
    d2 = nx * nx + ny * ny
    inside = d2 <= 1.0
    nz = np.sqrt(np.clip(1 - d2, 0, 1))
    sh = np.floor(np.clip(nx * lx + ny * ly + nz * 0.7, 0, 1) * 5) / 5
    col = np.empty(nx.shape + (3,), np.float32)
    col[:] = np.array(base, np.float32)
    if bands:
        m = np.sin(ny * bands + np.sin(nx * 2.5) * 0.7) > 0.15
        col[m] = np.array(band_col, np.float32)
    for (sx, sy, sr, scol) in spots:
        col[((xx - (cx + sx)) ** 2 + (yy - (cy + sy)) ** 2) <= sr * sr] = np.array(scol, np.float32)
    col *= np.clip(dark + (1 - dark) * 1.15 * sh, 0, 1.15)[..., None]
    img[inside] = np.clip(col[inside], 0, 255).astype(np.uint8)


def paint_scene(sky, kind, rnd):
    """Canh ngoai cua so rieng cho tung man."""
    if kind == "lab":           # hanh tinh khi khong lo co vanh + mat trang + tram vu tru
        for _ in range(3):
            add_glow(sky, rnd.randint(80, 640), rnd.randint(30, 110), rnd.randint(50, 80), rgb(20, 60, 120), 0.5)
        cx, cy = 230, 64
        cv2.ellipse(sky, (cx, cy), (56, 11), -18, 180, 360, rgb(170, 210, 255), 2)
        sphere(sky, cx, cy, 34, rgb(70, 130, 215), bands=9, band_col=rgb(120, 185, 245))
        cv2.ellipse(sky, (cx, cy), (56, 11), -18, 0, 180, rgb(200, 230, 255), 2)
        cv2.ellipse(sky, (cx, cy), (46, 8), -18, 0, 180, rgb(110, 160, 220), 1)
        sphere(sky, 335, 34, 7, rgb(150, 160, 175), spots=[(-2, -1, 2, rgb(110, 118, 130))])
        sx, sy = 520, 54
        cv2.rectangle(sky, (sx - 12, sy - 2), (sx + 12, sy + 2), rgb(140, 150, 175), -1)
        cv2.rectangle(sky, (sx - 3, sy - 6), (sx + 3, sy + 6), rgb(110, 120, 150), -1)
        cv2.rectangle(sky, (sx - 21, sy - 7), (sx - 15, sy + 7), rgb(70, 150, 230), -1)
        cv2.rectangle(sky, (sx + 15, sy - 7), (sx + 21, sy + 7), rgb(70, 150, 230), -1)
        sky[sy - 7, sx] = rgb(255, 80, 80)
    elif kind == "rock":        # vanh dai thien thach + hanh tinh day ho + mat troi do xa
        for _ in range(110):
            x = rnd.randrange(TW)
            y = int(100 - 55 * math.sin(x / TW * math.pi) + rnd.gauss(0, 7))
            cv2.circle(sky, (x, max(10, min(GH - 10, y))), rnd.choice((1, 1, 1, 2, 2, 3)),
                       rnd.choice((rgb(120, 98, 92), rgb(92, 76, 80), rgb(150, 124, 108))), -1)
        add_glow(sky, 585, 36, 60, rgb(150, 70, 20), 0.9)
        cv2.circle(sky, (585, 36), 6, rgb(255, 225, 170), -1)
        sphere(sky, 235, 70, 32, rgb(160, 126, 108),
               spots=[(-10, -8, 7, rgb(98, 76, 72)), (9, 6, 9, rgb(104, 82, 76)), (-4, 17, 5, rgb(92, 70, 66)),
                      (14, -14, 4, rgb(100, 80, 74)), (-19, 8, 4, rgb(96, 74, 70))])
        sphere(sky, 335, 104, 8, rgb(140, 120, 110), spots=[(-2, -2, 3, rgb(110, 92, 86))])
        sphere(sky, 130, 36, 5, rgb(150, 128, 116))
    elif kind == "lava":        # mat troi khong lo + trao nhat hoa + hanh tinh den
        cx, cy, r = 250, 78, 52
        add_glow(sky, cx, cy, 125, rgb(190, 50, 10), 1.0)
        add_glow(sky, cx, cy, 82, rgb(255, 120, 30), 0.8)
        spots = [(rnd.randint(-40, 40), rnd.randint(-40, 40), rnd.randint(4, 10),
                  rnd.choice((rgb(255, 205, 90), rgb(235, 90, 20)))) for _ in range(28)]
        sphere(sky, cx, cy, r, rgb(255, 150, 40), spots=spots, dark=0.9)
        for ang in (-160, -118, -70, -25):
            px = cx + r * math.cos(math.radians(ang))
            py = cy + r * math.sin(math.radians(ang))
            cv2.ellipse(sky, (int(px), int(py)), (11, 15), ang + 90, 180, 360, rgb(255, 205, 100), 2)
        sphere(sky, 525, 56, 13, rgb(48, 18, 20), lx=-0.9, ly=-0.1, dark=0.5)
        cv2.ellipse(sky, (525, 56), (13, 13), 0, 110, 250, rgb(255, 150, 60), 1)
    else:                       # ho den + dia boi tu + tinh van tim
        for _ in range(5):
            add_glow(sky, rnd.randint(40, 680), rnd.randint(30, 120), rnd.randint(50, 90),
                     rnd.choice((rgb(70, 20, 120), rgb(20, 50, 120), rgb(110, 20, 90))), 0.55)
        cx, cy = 245, 68
        add_glow(sky, cx, cy, 85, rgb(150, 60, 230), 0.8)
        rings = ((52, 10, rgb(110, 40, 190)), (44, 8, rgb(190, 70, 230)), (36, 6, rgb(255, 130, 230)), (28, 5, rgb(255, 220, 255)))
        for ax, ay, col in rings:
            cv2.ellipse(sky, (cx, cy), (ax, ay), -12, 180, 360, col, 2)
        cv2.circle(sky, (cx, cy), 15, (0, 0, 0), -1)
        cv2.circle(sky, (cx, cy), 16, rgb(255, 190, 255), 1)
        for ax, ay, col in rings:
            cv2.ellipse(sky, (cx, cy), (ax, ay), -12, 0, 180, col, 2)
        cv2.ellipse(sky, (cx, cy), (19, 25), 0, 200, 340, rgb(255, 210, 255), 1)


class Backdrop:
    def __init__(self, idx):
        st = STAGES[idx]
        self.st = st
        rnd = random.Random(idx * 13 + 3)
        c = {k: rgb(*v) for k, v in st.items() if isinstance(v, tuple) and len(v) == 3}
        # --- lop 0: khong gian + sao + hanh tinh
        sky = dither_band(rgb(*st["sky"][0]), rgb(*st["sky"][1]), GH, TW)
        for _ in range(110):
            x, y = rnd.randrange(TW), rnd.randrange(GH)
            sky[y, x] = (255, 255, 255) if rnd.random() < 0.4 else rgb(160, 170, 220)
        paint_scene(sky, st["kind"], rnd)
        self.sky = sky
        # --- lop 1: tuong sau (co cua so nhin ra khong gian)
        wall = np.zeros((GH, TW, 3), np.uint8)
        wall[:] = c["wall"]
        mask = np.ones((GH, TW), bool)
        cell = 120
        for k in range(TW // cell):
            x0 = k * cell + 14
            x1 = k * cell + cell - 14
            y0, y1 = CEIL_Y + 8, FLOOR_Y - 8
            if st["kind"] == "void":
                pts = np.array([(x0, y1), (x0, y0 + 26), ((x0 + x1) // 2, y0 - 4), (x1, y0 + 26), (x1, y1)], np.int32)
                cv2.fillPoly(mask.view(np.uint8), [pts], 0) if False else None
                tmp = mask.astype(np.uint8) * 255
                cv2.fillPoly(tmp, [pts], 0)
                mask = tmp > 0
            elif st["kind"] == "rock":
                pts = np.array([(x0, y1), (x0 + 6, y0 + 10), (x0 + 22, y0), (x1 - 14, y0 + 6), (x1, y0 + 20), (x1 - 4, y1)], np.int32)
                tmp = mask.astype(np.uint8) * 255
                cv2.fillPoly(tmp, [pts], 0)
                mask = tmp > 0
            else:
                mask[y0:y1, x0:x1] = False
            # khung cua so
            fr = c["wall2"]
            wall[y0 - 3:y0, x0 - 3:x1 + 3] = fr
            wall[y1:y1 + 3, x0 - 3:x1 + 3] = fr
            wall[y0:y1, x0 - 3:x0] = fr
            wall[y0:y1, x1:x1 + 3] = fr
            # tru
            px0 = k * cell + cell - 14
            wall[CEIL_Y:FLOOR_Y, px0 + 3:px0 + 11] = c["wall2"]
            wall[CEIL_Y:FLOOR_Y, px0 + 3:px0 + 4] = tuple(min(255, int(v * 1.3)) for v in c["wall2"])
            for yy in range(CEIL_Y + 10, FLOOR_Y - 6, 22):
                wall[yy:yy + 2, px0 + 5:px0 + 9] = c["light"]
        # chi tiet tuong (dong tam, den)
        if st["kind"] == "lava":
            for _ in range(36):
                x, y = rnd.randrange(TW), rnd.randrange(CEIL_Y, FLOOR_Y)
                cv2.line(wall, (x, y), (x + rnd.randint(-6, 6), y + rnd.randint(4, 12)), c["light"], 1)
        if st["kind"] in ("rock", "void"):
            for _ in range(40):
                x, y = rnd.randrange(TW), rnd.randrange(CEIL_Y, FLOOR_Y)
                cv2.circle(wall, (x, y), rnd.randint(1, 3), tuple(int(v * 0.8) for v in c["wall"]), -1)
        self.wall = wall
        self.wall_mask = mask
        # --- lop 2: ong dan + den (doc theo tran)
        mid = np.zeros((GH, TW, 3), np.uint8)
        mm = np.zeros((GH, TW), bool)
        mid[CEIL_Y + 2:CEIL_Y + 8] = c["metal"]
        mm[CEIL_Y + 2:CEIL_Y + 8] = True
        mid[CEIL_Y + 2:CEIL_Y + 3] = tuple(min(255, int(v * 1.35)) for v in c["metal"])
        for x in range(0, TW, 40):
            mid[CEIL_Y + 2:CEIL_Y + 12, x:x + 4] = tuple(int(v * 0.8) for v in c["metal"])
            mm[CEIL_Y + 2:CEIL_Y + 12, x:x + 4] = True
        for x in range(30, TW, 60):
            mid[CEIL_Y + 8:CEIL_Y + 11, x:x + 12] = c["light"]
            mm[CEIL_Y + 8:CEIL_Y + 11, x:x + 12] = True
        mid[FLOOR_Y - 8:FLOOR_Y - 2] = c["metal"]
        mm[FLOOR_Y - 8:FLOOR_Y - 2] = True
        mid[FLOOR_Y - 8:FLOOR_Y - 7] = tuple(min(255, int(v * 1.35)) for v in c["metal"])
        for x in range(20, TW, 80):
            mid[FLOOR_Y - 12:FLOOR_Y - 8, x:x + 16] = tuple(int(v * 0.9) for v in c["wall2"])
            mm[FLOOR_Y - 12:FLOOR_Y - 8, x:x + 16] = True
            mid[FLOOR_Y - 12:FLOOR_Y - 11, x:x + 16] = c["light"]
        self.mid, self.mid_mask = mid, mm
        # --- lop 3: tran + san (soc canh bao)
        near = np.zeros((GH, TW, 3), np.uint8)
        nm = np.zeros((GH, TW), bool)
        for (y0, y1) in ((0, CEIL_Y), (FLOOR_Y, GH)):
            near[y0:y1] = c["metal"]
            nm[y0:y1] = True
        near[CEIL_Y - 4:CEIL_Y] = (24, 18, 30)
        near[FLOOR_Y:FLOOR_Y + 4] = (24, 18, 30)
        for x in range(0, TW, 16):
            pts = np.array([(x, CEIL_Y - 4), (x + 8, CEIL_Y - 4), (x + 4, CEIL_Y - 1), (x - 4, CEIL_Y - 1)], np.int32)
            cv2.fillPoly(near, [pts], c["stripe"])
            pts = np.array([(x, FLOOR_Y + 3), (x + 8, FLOOR_Y + 3), (x + 4, FLOOR_Y), (x - 4, FLOOR_Y)], np.int32)
            cv2.fillPoly(near, [pts], c["stripe"])
        near[0:2] = tuple(min(255, int(v * 1.4)) for v in c["metal"])
        near[GH - 3:GH] = tuple(int(v * 0.6) for v in c["metal"])
        for x in range(8, TW, 32):
            near[6:8, x:x + 2] = tuple(min(255, int(v * 1.5)) for v in c["metal"])
            near[GH - 9:GH - 7, x:x + 2] = tuple(min(255, int(v * 1.5)) for v in c["metal"])
        if st["kind"] == "lava":   # vung dung nham duoi san
            near[FLOOR_Y + 5:GH - 4] = c["accent"]
            for x in range(0, TW, 14):
                near[FLOOR_Y + 5 + (x * 7) % 5:FLOOR_Y + 8, x:x + 7] = (40, 60, 255)
        self.near, self.near_mask = near, nm

    @staticmethod
    def take(a, off):
        off %= TW
        if off + GW <= TW:
            return a[:, off:off + GW]
        return np.concatenate([a[:, off:], a[:, :off + GW - TW]], axis=1)

    def draw(self, scroll):
        f = self.take(self.sky, int(scroll * 0.04)).copy()
        w = self.take(self.wall, int(scroll * 0.25))
        wm = self.take(self.wall_mask.astype(np.uint8), int(scroll * 0.25)) > 0
        f[wm] = w[wm]
        m = self.take(self.mid, int(scroll * 0.6))
        mm = self.take(self.mid_mask.astype(np.uint8), int(scroll * 0.6)) > 0
        f[mm] = m[mm]
        n = self.take(self.near, int(scroll))
        nm = self.take(self.near_mask.astype(np.uint8), int(scroll)) > 0
        f[nm] = n[nm]
        return f


# ----------------------------------------------------------------- game
def rect_hit(a, b):
    return a[0] < b[0] + b[2] and a[0] + a[2] > b[0] and a[1] < b[1] + b[3] and a[1] + a[3] > b[1]


def seg_dist(px, py, ax, ay, bx, by):
    dx, dy = bx - ax, by - ay
    l2 = dx * dx + dy * dy
    t = 0 if l2 == 0 else max(0, min(1, ((px - ax) * dx + (py - ay) * dy) / l2))
    return math.hypot(px - (ax + t * dx), py - (ay + t * dy))


SPAWN_TABLE = {
    0: [("zap", 0.32), ("missile", 0.22), ("laser", 0.12), ("enemy", 0.22), ("coins", 0.12)],
    1: [("rockfield", 0.26), ("meteor", 0.18), ("missile", 0.06), ("gate", 0.14), ("enemy", 0.20), ("coins", 0.16)],
    2: [("geyser", 0.34), ("missile", 0.10), ("laser", 0.10), ("enemy", 0.26), ("coins", 0.20)],
    3: [("bhole", 0.22), ("wall", 0.28), ("laser", 0.10), ("enemy", 0.24), ("coins", 0.16)],
}
COIN_SHAPES = {
    "heart": ["..X.X..", ".XXXXX.", ".XXXXX.", "..XXX..", "...X..."],
    "arrow": ["...X....", "....X...", "XXXXXXX.", "....X...", "...X...."],
    "wave": None,
    "block": ["XXXX", "XXXX", "XXXX"],
}


class Game:
    def __init__(self):
        self.fx = FxPlayer()
        self.back = [Backdrop(i) for i in range(len(STAGES))]
        self.ships = [make_ship(i) for i in range(4)]
        self.raider = make_raider()
        self.wisps = [make_wisp(0), make_wisp(2)]
        self.wraith = make_wraith()
        self.rock_cache = {}
        self.tint_cache = {}
        self.xx, self.yy = np.meshgrid(np.arange(GW, dtype=np.float32), np.arange(GH, dtype=np.float32))
        self.fighter = make_fighter()
        self.node = make_node()
        self.missile = make_missile()
        self.orbs = {k: make_orb(c) for k, c in (("red", rgb(255, 70, 80)), ("mag", rgb(255, 90, 230)),
                                                 ("org", rgb(255, 150, 40)), ("rock", rgb(190, 150, 110)))}
        self.boss_art = {"sentry": boss_sentry(), "maw": boss_maw(), "wyrm": boss_wyrm_head(),
                         "seg": boss_wyrm_seg(), "seer": boss_seer()}
        self.boss_flash = {k: tinted_white(v) for k, v in self.boss_art.items()}
        yy, xx = np.mgrid[0:VH, 0:VW].astype(np.float32)
        self.vig = (1.0 - 0.38 * (((xx - VW / 2) / (VW / 2)) ** 2 + ((yy - VH / 2) / (VH / 2)) ** 2) ** 1.4
                    ).clip(0.6, 1)[..., None]
        self.best = 0
        self.reset()

    def reset(self):
        self.t = 0.0
        self.scroll = 0.0
        self.stage = 0
        self.phase = "run"          # run | warn | boss | clear | dead
        self.phase_t = 0.0
        self.stage_end = STAGE_M
        self.sy, self.svy = GH / 2, 0.0
        self.hp, self.max_hp = 3, 5
        self.inv = 1.5
        self.coins = 0
        self.energy = 0.0
        self.kills = 0
        self.bosses_down = 0
        self.over = False
        self.star = 0.0
        self.shoot_cd = 0.0
        self.muzzle_t = 0.0
        self.bullets, self.ebul, self.hazards, self.coin_l, self.items = [], [], [], [], []
        self.enemies, self.parts, self.pops = [], [], []
        self.boss = None
        self.shake = 0.0
        self.flash = 0.0
        self.flash_col = (255, 255, 255)
        self.hit_fx = 0.0
        self.banner = ("", 0.0)
        self.next_spawn = 140.0
        self.blind, self.safe_blinks = 0.0, 0
        self.chunks, self.tscale = [], 1.0
        self.eyes_closed, self.key_eyes, self.need_eyes = False, False, False
        self.eye_val, self.eye_found = 0.0, False
        self.gate_hold, self.letter_in = False, None
        self.prompt = ("", 0.0, (255, 255, 255), "")
        self.voice_txt, self.voice_on, self.voice_level, self.voice_silent = "", False, 0.0, False
        self.dead_t = 0.0
        self.warp = 0.0
        self.fx.live.clear()
        self.amb_init()
        self.fx.spawn("warpin", SHIP_X, GH / 2 + 8, 0.55)

    # --- tien ich
    @property
    def meters(self):
        return self.scroll / 28.0

    @property
    def speed(self):
        base = 118 + min(self.meters, 900) * 0.07 + 6 * (self.stage // 4)
        return base * (0.55 if self.phase in ("boss", "warn") else 1.0) * (0.0 if self.phase == "clear" else 1.0)

    def pop(self, x, y, text, col=(255, 255, 255)):
        self.pops.append([x, y, text, col, 1.0])

    def spark(self, x, y, col, n=8, spd=90, life=0.5, g=0.0):
        for _ in range(n):
            a, v = random.uniform(0, 6.28), random.uniform(0.3, 1) * spd
            l = random.uniform(0.3, 1) * life
            self.parts.append([x, y, math.cos(a) * v, math.sin(a) * v, l, l, col, g])

    def add_energy(self, v):
        was = self.energy >= 100
        self.energy = min(100.0, self.energy + v)
        if self.energy >= 100 and not was:
            self.pop(GW // 2 - 62, 40, "ULT SAN SANG!", rgb(255, 255, 140))

    def ship_rect(self):
        return (SHIP_X - 14, self.sy - 5, 28, 10)

    # --- sinh vat the
    def spawn_section(self):
        x = GW + 24
        diff = min(1.0, self.meters / 700 + self.stage * 0.08)
        lo, hi = CEIL_Y + 8, FLOOR_Y - 8
        table = SPAWN_TABLE[self.stage % 4]
        r, acc, kind = random.random(), 0.0, "coins"
        for k, w in table:
            acc += w
            if r < acc:
                kind = k
                break
        if kind == "zap":
            zk = random.choice(("v", "h", "d", "rot", "v"))
            if zk == "v":
                L = random.randint(34, 70)
                cy = random.randint(int(lo + L / 2), int(hi - L / 2))
                self.hazards.append(dict(k="zap", x=x, cy=cy, L=L, a=math.pi / 2, w=0.0))
            elif zk == "h":
                self.hazards.append(dict(k="zap", x=x, cy=random.randint(lo + 6, hi - 6), L=random.randint(50, 90), a=0.0, w=0.0))
            elif zk == "d":
                L = random.randint(50, 76)
                cy = random.randint(int(lo + L / 2), int(hi - L / 2))
                self.hazards.append(dict(k="zap", x=x, cy=cy, L=L, a=random.choice((0.7, -0.7, 1.0, -1.0)), w=0.0))
            else:
                L = random.randint(46, 64)
                cy = random.randint(int(lo + L / 2), int(hi - L / 2))
                self.hazards.append(dict(k="zap", x=x, cy=cy, L=L, a=random.uniform(0, 3), w=random.choice((-1.6, 1.6))))
            if random.random() < 0.5:
                self.spawn_coins(x + 60)
        elif kind == "missile":
            n = 1 if random.random() < 0.55 else random.randint(2, 3 if diff > 0.3 else 2)
            for i in range(n):
                self.hazards.append(dict(k="missile", t=-i * 0.7, y=0.0, state="warn", x=GW + 12, locked=False))
        elif kind == "laser":
            self.hazards.append(dict(k="laser", t=0.0, y=random.randint(lo + 6, hi - 6), state="warn"))
            if diff > 0.45 and random.random() < 0.5:
                self.hazards.append(dict(k="laser", t=-0.45, y=random.randint(lo + 6, hi - 6), state="warn"))
        elif kind == "rockfield":
            for i in range(random.randint(3, 6)):
                r_ = random.choice((5, 6, 7, 9, 11))
                self.hazards.append(dict(k="rock", x=x + random.randint(0, 100), y=random.randint(lo + r_, hi - r_), r=r_,
                                         hp=1 if r_ < 8 else 3, vx=random.uniform(10, 55), vy=0.0, seed=random.randrange(1000)))
        elif kind == "meteor":
            for i in range(1 if diff < 0.4 else 2):
                y0 = random.randint(CEIL_Y + 6, 70)
                self.hazards.append(dict(k="meteor", t=-i * 0.6, state="warn", x=GW + 12, y=y0, y0=y0,
                                         vy=random.uniform(45, 110), hp=2))
        elif kind == "geyser":
            for i in range(1 if diff < 0.5 else 2):
                self.hazards.append(dict(k="geyser", x=x - 30 + i * random.randint(70, 110), t=-i * 0.4, state="warn",
                                         h=random.randint(58, 96)))
        elif kind == "bhole":
            self.hazards.append(dict(k="bhole", x=x + 20, y=random.randint(lo + 12, hi - 12), R=64))
        elif kind == "wall":
            gh = random.randint(40, 50) - int(diff * 6)
            self.hazards.append(dict(k="wall", x=x, gy=random.randint(lo + gh // 2 + 4, hi - gh // 2 - 4), gh=gh))
        elif kind == "flash":
            if not any(h["k"] == "flash" for h in self.hazards):
                self.hazards.append(dict(k="flash", x=GW + 12, y=random.randint(lo + 12, hi - 12), state="fly", t=0.0, beeps=0))
        elif kind == "gate":
            if not any(h["k"] == "gate" for h in self.hazards):
                self.hazards.append(dict(k="gate", x=GW + 20, letter=random.choice("ABC"), state="fly", t=0.0, wcd=0.0, shake=0.0, seed=random.randrange(12)))
        elif kind == "enemy":
            self.spawn_enemies(x, lo, hi)
        else:
            self.spawn_coins(x)
            if random.random() < 0.12:
                self.items.append(dict(k=random.choice(("heart", "star")), x=x + 100, y=random.randint(lo + 12, hi - 12)))
        self.next_spawn = self.scroll + random.uniform(150, 250) * max(0.72, 1 - diff * 0.4)

    def spawn_enemies(self, x, lo, hi):
        k = self.stage % 4
        if k == 0:
            for i in range(random.randint(1, 3)):
                y0 = random.randint(lo + 8, hi - 8)
                self.enemies.append(dict(k="fighter", x=x + i * 34, y0=y0, y=y0, hp=2, ph=random.uniform(0, 6),
                                         cd=random.uniform(0.6, 1.6), flash=0.0, t=0.0, vy=0.0))
        elif k == 1:
            for i in range(random.randint(1, 2)):
                y0 = random.randint(lo + 12, hi - 12)
                self.enemies.append(dict(k="raider", x=x + i * 46, y0=y0, y=y0, hp=4, ph=random.uniform(0, 6),
                                         cd=random.uniform(1.0, 2.0), flash=0.0, t=0.0, vy=0.0))
        elif k == 2:
            for i in range(random.randint(2, 4)):
                y0 = random.randint(lo + 8, hi - 8)
                self.enemies.append(dict(k="wisp", x=x + i * 26, y0=y0, y=y0, hp=1, ph=random.uniform(0, 6),
                                         cd=9.0, flash=0.0, t=0.0, vy=0.0))
        else:
            for i in range(random.randint(1, 2)):
                y0 = random.randint(lo + 14, hi - 14)
                self.enemies.append(dict(k="wraith", x=x + i * 40, y0=y0, y=y0, hp=3, ph=random.uniform(0, 6),
                                         cd=0.0, flash=0.0, t=random.uniform(0, 1.0), vy=0.0, shot=False))

    def spawn_coins(self, x):
        lo, hi = CEIL_Y + 12, FLOOR_Y - 12
        shape = random.choice(("heart", "arrow", "wave", "block", "line"))
        cy = random.randint(lo + 20, hi - 20)
        if shape == "wave":
            for i in range(10):
                self.coin_l.append(dict(x=x + i * 14, y=cy + 18 * math.sin(i * 0.8), ph=i * 3))
        elif shape == "line":
            for i in range(8):
                self.coin_l.append(dict(x=x + i * 14, y=cy, ph=i * 3))
        else:
            rows = COIN_SHAPES[shape]
            for j, row in enumerate(rows):
                for i, ch in enumerate(row):
                    if ch == "X":
                        self.coin_l.append(dict(x=x + i * 13, y=cy + (j - len(rows) / 2) * 13, ph=(i + j) * 3))

    # --- cap nhat
    def update(self, dt, inp):
        rdt = dt
        appr = any(h["k"] == "gate" and GATE_NEAR < h["x"] < GATE_FAR for h in self.hazards)
        self.tscale += ((0.3 if appr else 1.0) - self.tscale) * min(1.0, rdt * 6)
        dt *= self.tscale                     # bullet-time khi toi gan cua da
        self.fx.update(dt)
        self.update_chunks(dt)
        for p in self.pops:
            p[1] -= 16 * dt
            p[4] -= dt
        self.pops = [p for p in self.pops if p[4] > 0]
        for p in self.parts:
            p[0] += p[2] * dt
            p[1] += p[3] * dt
            p[3] += p[7] * dt
            p[4] -= dt
        self.parts = [p for p in self.parts if p[4] > 0]
        self.shake = max(0, self.shake - dt * 2)
        self.flash = max(0, self.flash - dt * 1.4)
        self.hit_fx = max(0, self.hit_fx - dt * 2)
        self.banner = (self.banner[0], max(0, self.banner[1] - dt))
        self.prompt = (self.prompt[0], max(0.0, self.prompt[1] - dt), self.prompt[2], self.prompt[3])
        if self.over:
            self.dead_t += dt
            if inp.get("restart") and self.dead_t > 1.0:
                self.best = max(self.best, int(self.meters))
                self.reset()
            return
        self.t += dt
        self.blind = max(0.0, self.blind - dt)
        self.eyes_closed = bool(inp.get("eyes", False))
        self.letter_in = inp.get("letter")
        if self.letter_in and inp.get("letter_src") == "voice" and not inp.get("voice_ok", True) and self.gate_hold:
            self.letter_in = None
            self.pop(SHIP_X - 6, self.sy - 26, "GIO TAY PHAI LEN!", rgb(255, 200, 80))
        self.phase_t += dt
        self.inv = max(0, self.inv - dt)
        self.star = max(0, self.star - dt)
        self.shoot_cd = max(0, self.shoot_cd - dt)
        self.muzzle_t = max(0, self.muzzle_t - dt)
        sp = self.speed
        self.scroll += sp * dt
        self.update_ambient(dt, sp)

        # ---- phi thuyen (muot: dap tat dan)
        target = CEIL_Y + 10 + inp["target_y"] * (FLOOR_Y - CEIL_Y - 20)
        prev = self.sy
        self.sy += (target - self.sy) * (1 - math.exp(-rdt * (4 if self.blind > 0 else 13)))
        self.svy = (self.sy - prev) / max(rdt, 1e-3)

        # ---- ban
        if (inp.get("shoot") or inp.get("hold")) and self.shoot_cd <= 0 and self.phase != "clear":
            self.fire()
        if inp.get("ult") and self.energy >= 100 and self.phase != "clear":
            self.do_ult()

        # ---- dieu phoi man choi
        if self.phase == "run":
            if self.scroll >= self.next_spawn:
                self.spawn_section()
            if self.meters >= self.stage_end:
                self.phase, self.phase_t = "warn", 0.0
                self.banner = ("CANH BAO! BOSS DEN GAN", 2.6)
        elif self.phase == "warn":
            if self.phase_t > 3.0 and not self.hazards and not self.enemies:
                self.spawn_boss()
            elif self.phase_t > 6.5:
                self.spawn_boss()
        elif self.phase == "clear":
            self.update_clear(dt)

        # ---- dan nguoi choi
        for b in self.bullets:
            b["x"] += b["vx"] * dt
            b["y"] += b["vy"] * dt
        self.bullets = [b for b in self.bullets if b["x"] < GW + 30 and CEIL_Y - 6 < b["y"] < FLOOR_Y + 6]

        # ---- xu & vat pham
        sr = self.ship_rect()
        near = (sr[0] - 6, sr[1] - 6, sr[2] + 12, sr[3] + 12)
        for c in self.coin_l:
            c["x"] -= sp * dt
        for c in self.coin_l[:]:
            if rect_hit(near, (c["x"] - 6, c["y"] - 6, 12, 12)):
                self.coin_l.remove(c)
                self.coins += 1
                self.add_energy(0.8)
                self.fx.spawn("collect", c["x"], c["y"], 0.35)
        self.coin_l = [c for c in self.coin_l if c["x"] > -20]
        for it in self.items:
            it["x"] -= sp * dt
            if rect_hit(near, (it["x"] - 8, it["y"] - 8, 16, 16)):
                self.items.remove(it)
                if it["k"] == "heart":
                    self.hp = min(self.max_hp, self.hp + 1)
                    self.pop(it["x"], it["y"], "+HP", rgb(255, 120, 150))
                else:
                    self.star = 7.0
                    self.inv = max(self.inv, 7.0)
                    self.pop(it["x"], it["y"], "OVERDRIVE!", rgb(255, 240, 120))
                self.fx.spawn("collect", it["x"], it["y"], 0.6)
        self.items = [i for i in self.items if i["x"] > -20]

        # ---- chuong ngai vat
        self.gate_hold = False
        self.update_hazards(dt, sp)
        self.need_eyes = any(h["k"] == "flash" for h in self.hazards)
        self.update_enemies(dt, sp)
        if self.boss:
            self.update_boss(dt)
        self.update_ebul(dt)
        self.player_bullet_hits()

        # ---- khoi dong co + dust
        if random.random() < 0.8:
            self.parts.append([SHIP_X - 17, self.sy + random.uniform(-1, 1), -60 - random.random() * 40,
                               random.uniform(-6, 6), 0.3, 0.3, rgb(255, 170 + random.randint(0, 70), 60), 0.0])

    def fire(self):
        w = WEAPONS[self.stage % 4]
        self.shoot_cd = w["cd"] * (0.65 if self.star > 0 else 1.0)
        self.muzzle_t = 0.08
        offs, vys = list(w["offs"]), list(w["vys"])
        if self.star > 0:
            offs += [-8, 8]
            vys += [-26, 26]
        for dy, vy in zip(offs, vys):
            self.bullets.append(dict(x=SHIP_X + 20, y=self.sy + 1 + dy, vx=420, vy=vy, t=random.random(),
                                     pierce=w["pierce"], hit=set(), tint=w["tint"], scale=w["scale"]))
        self.fx.spawn("muzzle", SHIP_X + 28, self.sy + 1, 0.4)

    def do_ult(self):
        self.energy = 0
        self.inv = max(self.inv, 2.4)
        self.flash, self.flash_col = 0.9, rgb(160, 220, 255)
        self.shake = 0.6
        self.fx.spawn("emp", SHIP_X + 20, self.sy, 3.0)
        self.banner = ("EMP OVERLOAD!", 1.6)
        self.ebul.clear()
        for h in self.hazards:
            if h["k"] == "zap":
                self.fx.spawn("zap", h["x"], h["cy"], 0.8)
            elif h["k"] == "missile" and h["state"] == "fly":
                self.fx.spawn("explosion", h["x"], h["y"], 0.35)
            elif h["k"] not in ("laser", "gate"):
                self.fx.spawn("poof", h.get("x", GW - 20), h.get("y", FLOOR_Y - 10), 0.45)
        self.hazards = [h for h in self.hazards if h["k"] == "gate"]
        for e in self.enemies:
            self.kill_enemy(e, silent=True)
        self.enemies.clear()
        if self.boss:
            self.hurt_boss(max(14, self.boss["max"] * 0.14))

    def damage(self, src_x=SHIP_X, src_y=None):
        if self.inv > 0 or self.over:
            return
        self.hp -= 1
        self.inv = 1.8
        self.shake = 0.6
        self.hit_fx = 1.0
        self.energy = max(0, self.energy - 8)
        self.fx.spawn("zap", SHIP_X, self.sy, 0.6)
        self.fx.spawn("electrified", SHIP_X, self.sy, 0.7, dur=0.7)
        self.spark(SHIP_X, self.sy, rgb(255, 230, 120), 14, 140)
        if self.hp <= 0:
            self.over = True
            self.phase = "dead"
            self.dead_t = 0.0
            self.best = max(self.best, int(self.meters))
            self.fx.spawn("explosion", SHIP_X, self.sy, 0.9)
            self.fx.spawn("blast", SHIP_X, self.sy + 10, 0.7)
            self.spark(SHIP_X, self.sy, rgb(255, 160, 60), 40, 220)
            self.shake = 1.0
            self.flash, self.flash_col = 0.8, (255, 255, 255)

    # --- vat can
    def update_hazards(self, dt, sp):
        sr = self.ship_rect()
        for h in self.hazards:
            k = h["k"]
            if k == "zap":
                h["x"] -= sp * dt
                h["a"] += h["w"] * dt
                if self.inv <= 0 and self.zap_hits(h, sr):
                    self.damage()
            elif k == "missile":
                h["t"] += dt
                if h["state"] == "warn":
                    if h["t"] >= 0:
                        if h["t"] < 0.9:
                            h["y"] += (self.sy - h["y"]) * min(1, dt * 7)
                        if not h.get("pinged"):
                            h["pinged"] = True
                            self.fx.spawn("warn", GW - 16, h["y"], 0.45, dur=1.3)
                    if h["t"] > 1.35:
                        h["state"], h["x"] = "fly", GW + 16
                else:
                    h["x"] -= (sp + 170) * dt
                    if random.random() < 0.9:
                        self.parts.append([h["x"] + 14, h["y"], 30 + random.random() * 20, random.uniform(-8, 8), 0.35, 0.35,
                                           rgb(255, 170 + random.randint(0, 60), 70), 0.0])
                    if self.inv <= 0 and rect_hit(sr, (h["x"] - 13, h["y"] - 3, 26, 6)):
                        self.explode_missile(h)
                        self.damage()
            elif k == "laser":
                h["t"] += dt
                if h["state"] == "warn" and h["t"] > 1.2:
                    h["state"], h["t"] = "fire", 0.0
                    self.shake = max(self.shake, 0.25)
                elif h["state"] == "fire":
                    if self.inv <= 0 and abs(self.sy - h["y"]) < 9:
                        self.damage()
                    if h["t"] > 0.85:
                        h["state"] = "done"
            elif k == "rock":
                h["x"] -= (sp + h["vx"]) * dt
                h["y"] += h["vy"] * dt
                if h["y"] < CEIL_Y + h["r"] or h["y"] > FLOOR_Y - h["r"]:
                    h["vy"] = -h["vy"]
                r = h["r"] - 1
                cx = max(sr[0], min(h["x"], sr[0] + sr[2]))
                cy = max(sr[1], min(h["y"], sr[1] + sr[3]))
                if self.inv <= 0 and (h["x"] - cx) ** 2 + (h["y"] - cy) ** 2 < r * r:
                    self.destroy_rock(h, silent=True)
                    self.damage()
            elif k == "meteor":
                h["t"] += dt
                if h["state"] == "warn":
                    if h["t"] >= 0 and not h.get("pinged"):
                        h["pinged"] = True
                        self.fx.spawn("warn", GW - 16, h["y0"], 0.45, dur=1.1)
                    if h["t"] > 1.1:
                        h["state"], h["x"], h["y"] = "fly", GW + 12, h["y0"]
                else:
                    h["x"] -= 260 * dt
                    h["y"] += h["vy"] * dt
                    self.parts.append([h["x"] + 6, h["y"] - 2, 40, -10, 0.3, 0.3, rgb(255, 190, 90), 0.0])
                    if self.inv <= 0 and rect_hit(sr, (h["x"] - 6, h["y"] - 6, 12, 12)):
                        self.fx.spawn("explosion", h["x"], h["y"], 0.35)
                        h["dead"] = True
                        self.damage()
                    elif h["y"] > FLOOR_Y - 3:
                        self.fx.spawn("explosion", h["x"], FLOOR_Y - 6, 0.3)
                        h["dead"] = True
            elif k == "geyser":
                h["x"] -= sp * dt
                h["t"] += dt
                if h["state"] == "warn":
                    if h["t"] >= 0:
                        if random.random() < 0.6:
                            self.parts.append([h["x"] + random.uniform(-6, 6), FLOOR_Y, random.uniform(-10, 10), -random.uniform(25, 60),
                                               0.45, 0.45, rgb(255, 140, 40), 90.0])
                        if not h.get("pinged"):
                            h["pinged"] = True
                            self.fx.spawn("warn", h["x"], FLOOR_Y - 22, 0.4, dur=1.0)
                    if h["t"] > 1.1:
                        h["state"], h["t"] = "erupt", 0.0
                        self.shake = max(self.shake, 0.2)
                else:
                    ease = min(1.0, h["t"] / 0.15)
                    col = (h["x"] - 7, FLOOR_Y - h["h"] * ease, 14, h["h"] * ease)
                    if random.random() < 0.8:
                        self.parts.append([h["x"] + random.uniform(-5, 5), FLOOR_Y - h["h"] * ease, random.uniform(-25, 25),
                                           -random.uniform(10, 50), 0.4, 0.4, rgb(255, 200, 80), 120.0])
                    if self.inv <= 0 and rect_hit(sr, col):
                        self.damage()
                    if h["t"] > 1.0:
                        h["state"] = "done"
            elif k == "bhole":
                h["x"] -= sp * 0.7 * dt
                d = math.hypot(h["x"] - SHIP_X, h["y"] - self.sy)
                if d < h["R"]:
                    pull = (1 - d / h["R"]) * 78
                    self.sy += (h["y"] - self.sy) / max(d, 1.0) * pull * dt
                if d < 10 and self.inv <= 0:
                    self.damage()
                if random.random() < 0.5:
                    a = random.uniform(0, 6.28)
                    rr = random.uniform(24, 52)
                    self.parts.append([h["x"] + math.cos(a) * rr, h["y"] + math.sin(a) * rr,
                                       -math.cos(a) * rr * 1.6, -math.sin(a) * rr * 1.6, 0.5, 0.5, rgb(200, 150, 255), 0.0])
            elif k == "wall":
                h["x"] -= sp * dt
                if h["x"] - 5 < SHIP_X + 14 and h["x"] + 5 > SHIP_X - 14 and self.inv <= 0:
                    top, bot = h["gy"] - h["gh"] / 2, h["gy"] + h["gh"] / 2
                    if sr[1] < top or sr[1] + sr[3] > bot:
                        self.damage()
            elif k == "flash":
                if h["state"] == "fly":
                    h["x"] -= (sp + 60) * dt
                    if "x0" in h:                                   # boss nem: bay theo vong cung
                        p = min(1.0, (h["x0"] - h["x"]) / max(1.0, h["x0"] - 210))
                        h["y"] = h["y0"] + (h["ty"] - h["y0"]) * p - 22 * math.sin(math.pi * p)
                    if h["x"] <= 210:
                        h["state"], h["t"], h["beeps"] = "fuse", 0.0, 0
                elif h["state"] == "fuse":
                    h["t"] += dt
                    while h["beeps"] < len(FLASH_BEEPS) and h["t"] >= FLASH_BEEPS[h["beeps"]]:
                        beep(1760 if h["beeps"] == len(FLASH_BEEPS) - 1 else 880, 90)
                        h["beeps"] += 1
                    if h["t"] >= FLASH_FUSE:
                        h["state"], h["t"] = "boom", 0.0
                        self.flash_boom(h)
                    else:
                        late = h["t"] > FLASH_FUSE - 0.6
                        self.prompt = ("NHAM MAT!!" if late else "BOM FLASH! CHUAN BI NHAM MAT", 0.15,
                                       rgb(255, 90, 90) if late else rgb(255, 220, 90),
                                       "nghe bip nhanh = nham mat   |   nghe 'ting' = mo mat")
                else:
                    h["t"] += dt
                    if h["t"] >= FLASH_SAFE and not h.get("ding"):
                        h["ding"] = True
                        beep(1320, 160)
                        self.prompt = ("MO MAT!", 0.8, rgb(120, 255, 160), "")
                    if h["t"] > FLASH_SAFE + 0.4:
                        h["state"] = "done"
            elif k == "gate":
                h["wcd"] = max(0.0, h["wcd"] - dt)
                h["shake"] = max(0.0, h["shake"] - dt)
                h["x"] -= sp * dt                               # tuong cu troi vao, khong dung lai
                if h["x"] < GATE_FAR:
                    self.gate_hold = True                       # (co "dang trong vung ho")
                    p = min(1.0, (GATE_FAR - h["x"]) / (GATE_FAR - GATE_NEAR))
                    h["p"] = p
                    hint = (self.voice_txt + "   |   " if self.voice_txt else "") + \
                        f"ho '{NATO_NAME[h['letter']]}' (hoac phim 1/2/3) - cang sat tuong cang nhieu diem"
                    self.prompt = (f"HO: {h['letter']}", 0.15, rgb(120, 230, 255), hint)
                    L = self.letter_in
                    if L and h["wcd"] <= 0:
                        if L == h["letter"]:
                            if p > 0.67:
                                tag, xu, en, col = "HOAN HAO!", 25, 30, rgb(255, 225, 90)
                            elif p > 0.34:
                                tag, xu, en, col = "TOT!", 12, 18, rgb(150, 255, 150)
                            else:
                                tag, xu, en, col = "OK", 5, 10, rgb(150, 230, 255)
                            self.coins += xu
                            self.add_energy(en)
                            self.pop(SHIP_X - 6, self.sy - 26, f"{tag} +{xu} xu", col)
                            self.gate_break(h)
                        else:
                            h["wcd"], h["shake"] = 0.9, 0.35
                            self.pop(SHIP_X - 6, self.sy - 26, f"SAI! nghe: {L}", rgb(255, 120, 120))
                            self.damage()
                    if h["x"] <= GATE_NEAR and not h.get("dead"):   # het gio: tuong dap vao tau
                        self.pop(SHIP_X - 6, self.sy - 26, "HET GIO!", rgb(255, 120, 120))
                        self.damage()
                        self.gate_break(h)
        self.hazards = [h for h in self.hazards if not (
            (h["k"] == "zap" and h["x"] < -60) or (h["k"] == "missile" and h.get("state") == "fly" and h["x"] < -40)
            or (h["k"] == "laser" and h["state"] == "done") or (h["k"] == "rock" and h["x"] < -30)
            or (h["k"] == "meteor" and (h["x"] < -20 or h["y"] > GH + 10 and h["state"] == "fly"))
            or (h["k"] == "geyser" and (h["state"] == "done" or h["x"] < -30)) or (h["k"] == "bhole" and h["x"] < -90)
            or (h["k"] == "wall" and h["x"] < -20) or (h["k"] == "flash" and h["state"] == "done")
            or (h["k"] == "gate" and h["x"] < -30) or h.get("dead"))]

    def gate_break(self, h):
        """Cua da no tung: hieu ung pixelfx (ground-slam) + manh da bay, nay."""
        h["dead"] = True
        x, mid = h["x"], (CEIL_Y + FLOOR_Y) / 2
        beep(150, 240)
        self.shake = max(self.shake, 0.8)
        self.flash, self.flash_col = max(self.flash, 0.3), (225, 240, 255)
        self.fx.spawn("slam", x, mid + 10, 0.6)
        self.fx.spawn("explosion", x, mid, 0.55)
        self.fx.spawn("poof", x, mid - 26, 0.55)
        self.fx.spawn("poof", x + 6, mid + 28, 0.55)
        stones = (rgb(122, 112, 130), rgb(104, 94, 114), rgb(142, 130, 138), rgb(94, 86, 104), rgb(70, 62, 80))
        for _ in range(46):
            side = random.choice((-1, 1))
            self.chunks.append(dict(
                x=x + random.uniform(-8, 8), y=random.uniform(CEIL_Y + 2, FLOOR_Y - 2),
                vx=side * random.uniform(25, 190), vy=random.uniform(-190, 10), a=random.uniform(0, 6.3),
                va=random.uniform(-10, 10), sz=random.choice((1.5, 2, 2, 2.5, 3, 3, 4, 5)), asp=random.uniform(0.6, 1.2),
                col=random.choice(stones), t=0.0, life=random.uniform(1.3, 2.2), bn=0))
        self.spark(x, mid, rgb(255, 235, 170), 22, 200, 0.6, 120.0)

    def update_chunks(self, dt):
        drift = self.speed * 0.35 * dt
        for c in self.chunks:
            c["t"] += dt
            c["vy"] += 340 * dt
            c["x"] += c["vx"] * dt - drift
            c["y"] += c["vy"] * dt
            c["a"] += c["va"] * dt
            if c["y"] > FLOOR_Y - c["sz"] and c["vy"] > 0:
                c["y"] = FLOOR_Y - c["sz"]
                c["vy"] *= -0.42
                c["vx"] *= 0.65
                c["va"] *= 0.5
                c["bn"] += 1
            if c["y"] < CEIL_Y + c["sz"]:
                c["y"], c["vy"] = CEIL_Y + c["sz"], abs(c["vy"]) * 0.3
        self.chunks = [c for c in self.chunks if c["t"] < c["life"] and -20 < c["x"] < GW + 20]

    def draw_chunks(self, f):
        for c in self.chunks:
            if c["life"] - c["t"] < 0.4 and int(self.t * 30) % 2:
                continue
            ca, sa, s_ = math.cos(c["a"]), math.sin(c["a"]), c["sz"]
            pts = []
            for ux, uy in ((-1, -1), (1, -1), (1.1, 0.9), (-0.8, 1)):
                px, py = ux * s_, uy * s_ * c["asp"]
                pts.append((c["x"] + px * ca - py * sa, c["y"] + px * sa + py * ca))
            p = np.round(np.array(pts)).astype(np.int32)
            cv2.fillPoly(f, [p], c["col"])
            if s_ >= 2.5:
                cv2.line(f, tuple(p[0]), tuple(p[1]), tuple(min(255, v + 45) for v in c["col"]), 1)

    def skip_stage(self):
        """Phim N (de test): bo qua man hien tai, sang man ke tiep."""
        self.boss = None
        self.hazards, self.enemies, self.ebul, self.coin_l, self.items, self.chunks = [], [], [], [], [], []
        self.phase, self.phase_t, self.warp = "run", 0.0, 0.0
        self.coin_burst = False
        self.gate_hold, self.tscale = False, 1.0
        self.stage += 1
        self.stage_end = self.meters + STAGE_M
        self.next_spawn = self.scroll + 220
        st = STAGES[self.stage % 4]
        self.banner = (f"MAN {self.stage + 1}: {st['name']}", 3.2)
        self.pop(SHIP_X - 20, self.sy - 30, f"TAU {SHIP_NAMES[self.stage % 4]}", rgb(255, 255, 160))
        self.fx.spawn("warpin", SHIP_X, self.sy, 0.55)
        self.amb_init()

    def skip_to_boss(self):
        """Phim B (de test): nhay thang toi boss cua man hien tai."""
        if self.phase == "run":
            self.scroll = max(self.scroll, (self.stage_end - 4) * 28)

    def flash_boom(self, h):
        beep(160, 260)
        self.fx.spawn("blast", h["x"], h["y"], 0.7)
        if self.eyes_closed:
            self.add_energy(20)
            self.safe_blinks += 1
            self.pop(SHIP_X - 10, self.sy - 26, "NHAM MAT TOT! +20", rgb(120, 255, 160))
            self.flash, self.flash_col = 0.25, (255, 255, 255)
        else:
            self.blind = 2.6
            self.flash, self.flash_col = 1.0, (255, 255, 255)
            self.shake = max(self.shake, 0.4)
            self.pop(SHIP_X - 10, self.sy - 26, "BI CHOANG!", rgb(255, 255, 255))
            self.damage()

    def destroy_rock(self, h, silent=False):
        h["dead"] = True
        self.fx.spawn("poof", h["x"], h["y"], 0.3 + h["r"] * 0.03)
        self.spark(h["x"], h["y"], rgb(180, 150, 120), 8, 90, 0.5, 120.0)
        if h["r"] >= 9:
            for sgn in (-1, 1):
                self.hazards.append(dict(k="rock", x=h["x"], y=h["y"], r=5, hp=1, vx=h["vx"] + 20, vy=sgn * 40.0,
                                         seed=random.randrange(1000)))
        if not silent:
            self.add_energy(4 + h["r"] * 0.4)
            self.kills += 1

    def zap_nodes(self, h):
        dx, dy = math.cos(h["a"]) * h["L"] / 2, math.sin(h["a"]) * h["L"] / 2
        return (h["x"] - dx, h["cy"] - dy), (h["x"] + dx, h["cy"] + dy)

    def zap_hits(self, h, sr):
        (ax, ay), (bx, by) = self.zap_nodes(h)
        cx, cy = sr[0] + sr[2] / 2, sr[1] + sr[3] / 2
        # ket qua gan dung: khoang cach tam tau -> doan tia + nua kich thuoc tau
        return seg_dist(cx, cy, ax, ay, bx, by) < 7 or (
            seg_dist(cx - 10, cy, ax, ay, bx, by) < 5) or seg_dist(cx + 10, cy, ax, ay, bx, by) < 5

    def explode_missile(self, h):
        self.fx.spawn("explosion", h["x"], h["y"], 0.38)
        self.spark(h["x"], h["y"], rgb(255, 170, 60), 14, 130)
        h["dead"] = True

    # --- may bay dich
    def enemy_rect(self, e):
        w, h = {"fighter": (26, 16), "raider": (32, 20), "wisp": (18, 16), "wraith": (24, 28)}[e["k"]]
        return (e["x"] - w / 2, e["y"] - h / 2, w, h)

    def enemy_solid(self, e):
        return not (e["k"] == "wraith" and (e["t"] % 2.7) < 1.0)

    def update_enemies(self, dt, sp):
        if self.flash_active:
            for e in self.enemies:
                e["cd"] = max(e["cd"], 0.6)
        for e in self.enemies:
            k = e["k"]
            e["t"] += dt
            e["flash"] = max(0, e["flash"] - dt)
            e["cd"] -= dt
            if k == "fighter":
                e["x"] -= (sp * 0.55 + 38) * dt
                e["y"] = e["y0"] + 16 * math.sin(self.t * 2.2 + e["ph"])
                if e["cd"] <= 0 and SHIP_X + 60 < e["x"] < GW - 10:
                    e["cd"] = random.uniform(1.4, 2.4)
                    ang = math.atan2(self.sy - e["y"], SHIP_X - e["x"])
                    self.ebul.append(dict(x=e["x"] - 12, y=e["y"], vx=math.cos(ang) * 130, vy=math.sin(ang) * 130, r=3, k="red"))
            elif k == "raider":
                e["x"] -= (sp * 0.4 + 26) * dt
                e["y"] = e["y0"] + 9 * math.sin(self.t * 1.6 + e["ph"])
                if e["cd"] <= 0 and SHIP_X + 70 < e["x"] < GW - 12:
                    e["cd"] = random.uniform(2.0, 3.0)
                    base = math.atan2(self.sy - e["y"], SHIP_X - e["x"])
                    for i in (-1, 0, 1):
                        a = base + i * 0.3
                        self.ebul.append(dict(x=e["x"] - 16, y=e["y"], vx=math.cos(a) * 120, vy=math.sin(a) * 120, r=4, k="org"))
            elif k == "wisp":
                e["x"] -= (sp * 0.55 + 55) * dt
                e["vy"] += (self.sy - e["y"]) * 3.0 * dt
                e["vy"] = max(-70, min(70, e["vy"]))
                e["y"] += e["vy"] * dt
                if random.random() < 0.8:
                    self.parts.append([e["x"] + 10, e["y"], 40 + random.random() * 20, random.uniform(-6, 6), 0.3, 0.3,
                                       rgb(255, 160 + random.randint(0, 70), 60), 0.0])
            else:   # wraith: an hien, dich chuyen
                prev = (e["t"] - dt) % 2.7
                cur = e["t"] % 2.7
                e["x"] -= (sp * 0.4 + 18) * dt
                if cur < prev:   # vua bat dau chu ky an -> dich chuyen
                    e["y0"] = max(CEIL_Y + 16, min(FLOOR_Y - 16, self.sy + random.uniform(-34, 34)))
                    self.fx.spawn("poof", e["x"], e["y"], 0.5)
                    e["shot"] = False
                e["y"] += (e["y0"] - e["y"]) * min(1, dt * 6)
                if cur >= 1.0 and not e["shot"] and cur > 1.35 and SHIP_X + 50 < e["x"] < GW - 8:
                    e["shot"] = True
                    for i in (-1, 1):
                        ang = math.atan2(self.sy - e["y"], SHIP_X - e["x"]) + i * 0.16
                        self.ebul.append(dict(x=e["x"] - 12, y=e["y"], vx=math.cos(ang) * 105, vy=math.sin(ang) * 105, r=4, k="mag"))
            if self.inv <= 0 and self.enemy_solid(e) and rect_hit(self.ship_rect(), self.enemy_rect(e)):
                self.kill_enemy(e)
                self.damage()
        self.enemies = [e for e in self.enemies if e["hp"] > 0 and e["x"] > -30]

    def kill_enemy(self, e, silent=False):
        if e["hp"] <= 0:
            return
        e["hp"] = 0
        self.kills += 1
        self.fx.spawn("poof" if e["k"] == "wraith" else "explosion", e["x"], e["y"], 0.5 if e["k"] == "wraith" else 0.32)
        self.spark(e["x"], e["y"], rgb(255, 150, 70) if e["k"] != "wraith" else rgb(200, 140, 255), 10, 120)
        if not silent:
            self.add_energy(10 if e["k"] != "raider" else 14)
            for i in range(3 if e["k"] != "raider" else 5):
                self.coin_l.append(dict(x=e["x"] + i * 12, y=e["y"] + random.uniform(-6, 6), ph=i * 3))

    # --- dan
    def update_ebul(self, dt):
        sr = self.ship_rect()
        for b in self.ebul:
            b["x"] += b["vx"] * dt
            b["y"] += b["vy"] * dt
            if self.inv <= 0 and rect_hit(sr, (b["x"] - b["r"], b["y"] - b["r"], b["r"] * 2, b["r"] * 2)):
                b["x"] = -999
                self.damage()
        self.ebul = [b for b in self.ebul if -20 < b["x"] < GW + 40 and -20 < b["y"] < GH + 20]

    def player_bullet_hits(self):
        targets = []
        for e in self.enemies:
            if e["hp"] > 0 and self.enemy_solid(e):
                targets.append(("enemy", e, self.enemy_rect(e)))
        for h in self.hazards:
            if h["k"] == "missile" and h["state"] == "fly":
                targets.append(("missile", h, (h["x"] - 13, h["y"] - 4, 26, 8)))
            elif h["k"] == "rock":
                targets.append(("rock", h, (h["x"] - h["r"], h["y"] - h["r"], h["r"] * 2, h["r"] * 2)))
            elif h["k"] == "meteor" and h["state"] == "fly":
                targets.append(("meteor", h, (h["x"] - 6, h["y"] - 6, 12, 12)))
        if self.boss and self.boss["state"] != "enter":
            targets.append(("boss", self.boss, self.boss_rect()))
        for b in self.bullets[:]:
            br = (b["x"] - 4, b["y"] - 3, 14, 6)
            for kind, obj, rc in targets:
                if id(obj) in b["hit"] or not rect_hit(br, rc):
                    continue
                b["hit"].add(id(obj))
                if kind == "enemy":
                    obj["hp"] -= 1
                    obj["flash"] = 0.07
                    if obj["hp"] <= 0:
                        self.kill_enemy(obj)
                elif kind == "missile":
                    self.explode_missile(obj)
                    self.add_energy(12)
                    self.kills += 1
                elif kind == "rock":
                    obj["hp"] -= 1
                    if obj["hp"] <= 0:
                        self.destroy_rock(obj)
                elif kind == "meteor":
                    obj["hp"] -= 1
                    if obj["hp"] <= 0:
                        obj["dead"] = True
                        self.fx.spawn("explosion", obj["x"], obj["y"], 0.35)
                        self.add_energy(6)
                        self.kills += 1
                else:
                    self.hurt_boss(1.0)
                    self.add_energy(0.6)
                self.fx.spawn("hitspark", b["x"] + 6, b["y"], 0.35)
                if b["pierce"] > 0:
                    b["pierce"] -= 1
                elif b in self.bullets:
                    self.bullets.remove(b)
                break

    # --- boss
    def spawn_boss(self):
        k = self.stage % 4
        hp = [48, 62, 76, 92][k] * (1 + 0.35 * (self.stage // 4))
        self.boss = dict(kind=["sentry", "maw", "wyrm", "seer"][k], x=GW + 60, y=GH / 2, hp=hp, max=hp, state="enter", t=0.0,
                         flash=0.0, a=0.0, b=0.0, hist=[], phase2=False, beam=None, charge=0.0)
        self.phase, self.phase_t = "boss", 0.0
        self.fx.spawn("portal", GW - 62, GH / 2, 0.7)
        self.banner = (STAGES[k]["boss"], 2.6)
        self.hazards = [h for h in self.hazards if h["k"] in ("missile", "zap")]

    def boss_rect(self):
        b = self.boss
        w, h = {"sentry": (46, 54), "maw": (58, 58), "wyrm": (38, 26), "seer": (64, 38)}[b["kind"]]
        return (b["x"] - w / 2, b["y"] - h / 2, w, h)

    def hurt_boss(self, dmg):
        b = self.boss
        if not b or b["state"] == "enter":
            return
        b["hp"] -= dmg
        b["flash"] = 0.06
        if not b["phase2"] and b["hp"] < b["max"] * 0.5:
            b["phase2"] = True
            self.shake = 0.7
            self.banner = ("BOSS NOI GIAN!", 1.6)
            self.fx.spawn("explosion", b["x"], b["y"], 0.6)
        if b["hp"] <= 0:
            self.boss_down()

    def boss_aim(self, b, n=3, spread=0.28, spd=120, k="red", r=4):
        base = math.atan2(self.sy - b["y"], SHIP_X - b["x"])
        for i in range(n):
            a = base + (i - (n - 1) / 2) * spread
            self.ebul.append(dict(x=b["x"] - 20, y=b["y"], vx=math.cos(a) * spd, vy=math.sin(a) * spd, r=r, k=k))

    def boss_ring(self, b, n=10, spd=95, k="mag", off=0.0):
        for i in range(n):
            a = off + i * 2 * math.pi / n
            self.ebul.append(dict(x=b["x"], y=b["y"], vx=math.cos(a) * spd, vy=math.sin(a) * spd, r=4, k=k))

    def update_boss(self, dt):
        b = self.boss
        b["t"] += dt
        b["flash"] = max(0, b["flash"] - dt)
        k = b["kind"]
        tx = GW - 52
        if b["state"] == "enter":
            b["x"] += (tx - b["x"]) * min(1, dt * 1.6)
            if abs(b["x"] - tx) < 3 or b["t"] > 3.0:
                b["state"], b["t"] = "fight", 0.0
                if k == "sentry":
                    self.boss_throw_flash(b)
            return
        if k == "sentry":
            if self.flash_active:                                   # dang dung bom flash: KHONG ban dan nao
                b["y"] += max(-20, min(20, (self.sy - b["y"]) * 0.6)) * dt
                b["flash_was"] = True
                return
            if b.get("flash_was"):
                b["flash_was"] = False
                b["a"], b["b"] = 1.8, 4.5                           # nghi 1 nhip roi moi ban lai
        p2 = b["phase2"]
        rate = 1.35 if p2 else 1.0
        sr = self.ship_rect()
        if k == "sentry":
            b["y"] += max(-34, min(34, (self.sy - b["y"]) * 1.1)) * dt
            b["a"] -= dt * rate
            b["b"] -= dt * rate
            if b["a"] <= 0:
                b["a"] = 1.9
                self.boss_aim(b, 5 if p2 else 3, 0.26, 125)
            if b["b"] <= 0:
                b["b"] = 5.2
                self.hazards.append(dict(k="missile", t=0.0, y=b["y"], state="fly", x=b["x"] - 26))
                if p2:
                    self.hazards.append(dict(k="missile", t=0.0, y=b["y"] + 18, state="fly", x=b["x"] - 26))
            if p2 and int(b["t"] * 10) % 40 == 0 and random.random() < 0.15:
                self.boss_ring(b, 8, 85, "mag", b["t"])
        elif k == "maw":
            if b["state"] == "fight":
                b["y"] = GH / 2 + 34 * math.sin(b["t"] * 0.9)
                b["a"] -= dt * rate
                b["b"] -= dt
                if b["a"] <= 0:
                    b["a"] = 1.7
                    self.boss_aim(b, 3 if not p2 else 5, 0.34, 115, "rock", 5)
                if b["b"] <= 0:
                    b["b"] = 6.0 / rate
                    b["state"], b["t0"] = "tele", b["t"]
                    b["ty"] = self.sy
                    self.fx.spawn("warn", GW - 18, b["ty"], 0.5, dur=1.0)
            elif b["state"] == "tele":
                b["y"] += (b["ty"] - b["y"]) * min(1, dt * 6)
                b["x"] = tx + random.uniform(-1, 1)
                if b["t"] - b["t0"] > 0.9:
                    b["state"], b["t0"] = "dash", b["t"]
            elif b["state"] == "dash":
                b["x"] -= 330 * dt
                if b["x"] < SHIP_X + 20 or b["t"] - b["t0"] > 0.9:
                    b["state"], b["t0"] = "back", b["t"]
                    self.shake = 0.5
            elif b["state"] == "back":
                b["x"] += (tx - b["x"]) * min(1, dt * 2.4)
                if abs(b["x"] - tx) < 3:
                    b["state"] = "fight"
            if b["state"] in ("dash",) and self.inv <= 0 and rect_hit(sr, self.boss_rect()):
                self.damage()
        elif k == "wyrm":
            b["x"] = tx - 28 + 34 * math.sin(b["t"] * 0.75)
            b["y"] = GH / 2 + 38 * math.sin(b["t"] * 1.25 + 1)
            b["hist"].insert(0, (b["x"], b["y"]))
            b["hist"] = b["hist"][:140]
            b["a"] -= dt * rate
            b["b"] -= dt
            if b["a"] <= 0:
                b["a"] = 1.5
                self.boss_aim(b, 3 if not p2 else 5, 0.3, 120, "org", 4)
            if b["b"] <= 0:
                b["b"] = 4.2
                for i in range(6):
                    self.ebul.append(dict(x=random.randint(120, GW - 20), y=CEIL_Y + 2, vx=-20, vy=90 + random.random() * 40,
                                          r=4, k="org"))
            for i in range(1, 7):
                idx = min(i * 16, len(b["hist"]) - 1)
                sx, sy = b["hist"][idx]
                if self.inv <= 0 and math.hypot(SHIP_X - sx, self.sy - sy) < 14:
                    self.damage()
        else:   # seer
            b["x"] = tx + 6 * math.sin(b["t"] * 0.6)
            if b["state"] == "fight":
                b["y"] += (b["ty"] if "ty" in b else GH / 2) * 0
                b["y"] = GH / 2 + 36 * math.sin(b["t"] * 0.8)
            b["a"] -= dt * rate
            b["b"] -= dt
            if b["a"] <= 0 and b["beam"] is None:
                b["a"] = 5.5 / rate
                ang = math.atan2(self.sy - b["y"], SHIP_X - b["x"])
                b["beam"] = dict(ang=ang, t=0.0)
            if b["beam"] is not None:
                bm = b["beam"]
                bm["t"] += dt
                if 1.0 <= bm["t"] < 1.7 and self.inv <= 0:
                    if seg_dist(SHIP_X, self.sy, b["x"], b["y"], b["x"] + math.cos(bm["ang"]) * 500,
                                b["y"] + math.sin(bm["ang"]) * 500) < 8:
                        self.damage()
                if bm["t"] > 1.7:
                    b["beam"] = None
            if b["b"] <= 0:
                b["b"] = 7.5 / rate
                for i in range(2):
                    y0 = random.randint(CEIL_Y + 14, FLOOR_Y - 14)
                    self.enemies.append(dict(k="fighter", x=GW + 10 + i * 30, y0=y0, y=y0, hp=2,
                                             ph=random.uniform(0, 6), cd=1.0, flash=0.0))
                self.fx.spawn("poof", b["x"], b["y"], 0.8)
            if p2 and int(b["t"] * 4) % 9 == 0 and random.random() < 0.08:
                self.boss_ring(b, 9, 80, "mag", b["t"])
        if k != "maw" and self.inv <= 0 and rect_hit(sr, self.boss_rect()):
            self.damage()

    @property
    def flash_active(self):
        return any(h["k"] == "flash" for h in self.hazards)

    def boss_throw_flash(self, b):
        """Boss SENTRY CORE ne 1 qua bom flash ngay khi xuat hien (chi 1 lan moi tran)."""
        self.ebul.clear()
        self.hazards = [h for h in self.hazards if h["k"] not in ("missile", "zap")]
        self.hazards.append(dict(k="flash", x=b["x"] - 26, y=b["y"], x0=b["x"] - 26, y0=b["y"],
                                 ty=GH / 2 + random.uniform(-18, 18), state="fly", t=0.0, beeps=0))
        self.pop(b["x"] - 70, b["y"] - 26, "NEM BOM FLASH!", rgb(255, 230, 120))
        beep(520, 120)

    def boss_down(self):
        b = self.boss
        self.boss = None
        self.bosses_down += 1
        self.phase, self.phase_t = "clear", 0.0
        self.ebul.clear()
        self.hazards = [h for h in self.hazards if h["k"] == "missile" and False]
        for e in self.enemies:
            self.kill_enemy(e, silent=True)
        self.enemies.clear()
        self.clear_pos = (b["x"], b["y"])
        self.banner = ("BOSS DA BI HA GUC!", 3.0)
        self.flash, self.flash_col = 1.0, (255, 255, 255)
        self.shake = 1.0
        self.fx.spawn("explosion", b["x"], b["y"], 1.1)
        self.fx.spawn("blast", b["x"], b["y"] + 10, 0.9)
        self.boom_t = 0.0
        self.score_bonus = 0

    def update_clear(self, dt):
        x, y = self.clear_pos
        self.boom_t += dt
        if self.boom_t > 0.18 and self.phase_t < 2.0:
            self.boom_t = 0.0
            ex, ey = x + random.uniform(-30, 30), y + random.uniform(-26, 26)
            self.fx.spawn(random.choice(("explosion", "explosion", "poof")), ex, ey, random.uniform(0.35, 0.7))
            self.spark(ex, ey, rgb(255, 190, 80), 8, 150)
            self.shake = max(self.shake, 0.3)
            self.coin_l.append(dict(x=ex, y=ey, ph=random.randint(0, 20)))
        if 0.6 < self.phase_t < 0.7 and not getattr(self, "coin_burst", False):
            self.coin_burst = True
            for i in range(24):
                self.coin_l.append(dict(x=x + random.uniform(-26, 26), y=y + random.uniform(-26, 26), ph=i * 2))
        for c in self.coin_l:
            c["x"] -= 40 * dt     # xu troi cham de nguoi choi nhat
        if self.phase_t > 2.6 and not self.warp:
            self.warp = 1.0
            self.fx.spawn("warpout", SHIP_X, self.sy, 0.7)
            self.banner = ("MAN KE TIEP...", 2.0)
        if self.phase_t > 4.4:
            self.coin_burst = False
            self.warp = 0.0
            self.stage += 1
            self.hp = min(self.max_hp, self.hp + 1)
            self.coins += 20
            self.stage_end = self.meters + STAGE_M
            self.next_spawn = self.scroll + 200
            self.phase, self.phase_t = "run", 0.0
            self.flash, self.flash_col = 1.0, (255, 255, 255)
            self.fx.spawn("warpin", SHIP_X, self.sy + 6, 0.55)
            self.inv = 2.0
            st = STAGES[self.stage % 4]
            self.banner = (f"MAN {self.stage + 1}: {st['name']}", 3.2)
            self.pop(SHIP_X - 20, self.sy - 30, f"TAU {SHIP_NAMES[self.stage % 4]}", rgb(255, 255, 160))

    # --- hieu ung moi truong rieng cho tung man
    def amb_init(self):
        rnd = random.Random(7)
        self.amb = dict(
            spark_cd=0.5, steam_cd=2.0, flicker=0.0, meteor_cd=2.0, glitch=0.0, glitch_cd=3.0,
            dust=[[rnd.uniform(0, GW), rnd.uniform(CEIL_Y, FLOOR_Y), rnd.uniform(0.3, 1.0)] for _ in range(45)],
            bgrocks=[[rnd.uniform(0, GW * 1.5), rnd.uniform(CEIL_Y + 14, FLOOR_Y - 14), rnd.uniform(4, 10), rnd.uniform(0.25, 0.6)]
                     for _ in range(7)],
            embers=[[rnd.uniform(0, GW), rnd.uniform(CEIL_Y, FLOOR_Y), rnd.uniform(14, 40), rnd.uniform(0, 6)] for _ in range(48)],
            streaks=[[rnd.uniform(0, GW), rnd.uniform(CEIL_Y + 4, FLOOR_Y - 4), rnd.uniform(14, 40), rnd.uniform(160, 420)]
                     for _ in range(22)],
            glyphs=[[rnd.uniform(0, GW), rnd.uniform(CEIL_Y + 6, FLOOR_Y - 6), rnd.uniform(0, 6), rnd.uniform(8, 20)] for _ in range(10)],
            meteors=[])

    def update_ambient(self, dt, sp):
        a, k = self.amb, self.stage % 4
        if k == 0:
            a["spark_cd"] -= dt
            if a["spark_cd"] <= 0:
                a["spark_cd"] = random.uniform(0.25, 0.8)
                x = random.uniform(40, GW)
                for _ in range(random.randint(4, 7)):
                    self.parts.append([x, CEIL_Y + 9, random.uniform(-25, 25), random.uniform(5, 35), random.uniform(0.35, 0.8), 0.8,
                                       random.choice((rgb(255, 235, 140), rgb(255, 255, 255), rgb(150, 220, 255))), 190.0])
            a["steam_cd"] -= dt
            if a["steam_cd"] <= 0:
                a["steam_cd"] = random.uniform(1.6, 3.2)
                self.fx.spawn("poof", random.uniform(110, GW - 10), FLOOR_Y - 8, 0.34, vx=-sp * 0.7, vy=-10)
            a["flicker"] = max(0.0, a["flicker"] - dt)
            if random.random() < dt * 0.3:
                a["flicker"] = 0.14
        elif k == 1:
            for d in a["dust"]:
                d[0] -= (sp * 0.5 + 60) * d[2] * dt
                if d[0] < -2:
                    d[0], d[1] = GW + 2, random.uniform(CEIL_Y, FLOOR_Y)
            for r in a["bgrocks"]:
                r[0] -= sp * r[3] * dt
                if r[0] < -20:
                    r[0], r[1], r[2] = GW + 20, random.uniform(CEIL_Y + 14, FLOOR_Y - 14), random.uniform(4, 10)
            a["meteor_cd"] -= dt
            if a["meteor_cd"] <= 0:
                a["meteor_cd"] = random.uniform(1.0, 2.6)
                a["meteors"].append([random.uniform(GW * 0.4, GW), CEIL_Y + 2, 0.0])
            for m in a["meteors"]:
                m[2] += dt
            a["meteors"] = [m for m in a["meteors"] if m[2] < 0.5]
        elif k == 2:
            for e in a["embers"]:
                e[1] -= e[2] * dt
                e[0] -= sp * 0.35 * dt + math.sin(self.t * 2 + e[3]) * 6 * dt
                if e[1] < CEIL_Y + 2 or e[0] < -2:
                    e[0], e[1] = random.uniform(0, GW), FLOOR_Y + random.uniform(0, 6)
            if random.random() < dt * 5:
                x = random.uniform(0, GW)
                self.parts.append([x, FLOOR_Y + 6, random.uniform(-8, 8), -random.uniform(40, 90), 0.6, 0.6, rgb(255, 150, 40), 140.0])
        else:
            for s_ in a["streaks"]:
                s_[0] -= (s_[3] + sp) * dt
                if s_[0] < -s_[2]:
                    s_[0], s_[1] = GW + random.uniform(0, 80), random.uniform(CEIL_Y + 4, FLOOR_Y - 4)
            for g in a["glyphs"]:
                g[0] -= sp * 0.3 * dt
                g[1] += math.sin(self.t + g[2]) * 8 * dt
                if g[0] < -8:
                    g[0] = GW + 8
            a["glitch"] = max(0.0, a["glitch"] - dt)
            a["glitch_cd"] -= dt
            if a["glitch_cd"] <= 0:
                a["glitch_cd"] = random.uniform(2.2, 5.0)
                a["glitch"] = 0.18

    def draw_ambient_back(self, f):
        a, k = self.amb, self.stage % 4
        if k == 1:
            for r in a["bgrocks"]:
                cv2.circle(f, (int(r[0]), int(r[1])), int(r[2]), rgb(52, 38, 44), -1)
                cv2.circle(f, (int(r[0]) - 1, int(r[1]) - 1), max(1, int(r[2]) - 2), rgb(70, 52, 58), -1)
            for m in a["meteors"]:
                x, y = m[0] - m[2] * 520, m[1] + m[2] * 300
                cv2.line(f, (int(x), int(y)), (int(x + 26), int(y - 15)), rgb(255, 235, 200), 1)
                cv2.line(f, (int(x + 26), int(y - 15)), (int(x + 46), int(y - 27)), rgb(255, 160, 80), 1)
            for d in a["dust"]:
                f[int(d[1]), int(d[0]) % GW] = (150, 150, 165) if d[2] > 0.6 else (100, 100, 118)
        elif k == 2:
            for e in a["embers"]:
                x, y = int(e[0]), int(e[1])
                if 0 <= x < GW and 0 <= y < GH:
                    f[y, x] = rgb(255, 200, 80) if (int(self.t * 8 + e[3] * 3) % 3) else rgb(255, 120, 40)
        elif k == 3:
            for s_ in a["streaks"]:
                x, y = int(s_[0]), int(s_[1])
                cv2.line(f, (x, y), (x + int(s_[2]), y), rgb(90, 60, 170) if s_[3] < 250 else rgb(190, 150, 255), 1)
            for g in a["glyphs"]:
                x, y = int(g[0]), int(g[1])
                col = rgb(190, 130, 255)
                cv2.line(f, (x - 2, y), (x + 2, y), col, 1)
                cv2.line(f, (x, y - 2), (x, y + 2), col, 1)

    def post_ambient(self, f):
        a, k = self.amb, self.stage % 4
        if k == 0 and a["flicker"] > 0:
            f = (f.astype(np.uint16) * (200 if int(a["flicker"] * 60) % 2 else 235) >> 8).astype(np.uint8)
        elif k == 2:
            off = (np.sin(self.yy[:, 0] * 0.4 + self.t * 7) * 1.3 * np.clip((self.yy[:, 0] - 40) / 60, 0, 1)).astype(np.float32)
            f = cv2.remap(f, self.xx + off[:, None], self.yy, cv2.INTER_NEAREST, borderMode=cv2.BORDER_REPLICATE)
            glow = np.zeros_like(f)
            glow[FLOOR_Y:] = (0, int(30 + 14 * math.sin(self.t * 3)), int(70 + 25 * math.sin(self.t * 3)))
            f = cv2.add(f, glow)
        elif k == 3 and a["glitch"] > 0:
            f = f.copy()
            for _ in range(3):
                y0 = random.randint(CEIL_Y, FLOOR_Y - 10)
                h = random.randint(3, 10)
                f[y0:y0 + h] = np.roll(f[y0:y0 + h], random.randint(-9, 9), axis=1)
            f[:, :, 2] = np.roll(f[:, :, 2], 2, axis=1)
            f[:, :, 0] = np.roll(f[:, :, 0], -2, axis=1)
        return f

    def tint_frame(self, sheet, idx, scale, tint):
        key = (id(sheet), idx, scale, tint)
        t = self.tint_cache.get(key)
        if t is None:
            fr = sheet.frame(idx, scale)
            if tint and tint != "cyan":
                bgr = cv2.transform(fr[..., :3], np.array(TINTS[tint], np.float32))
                t = np.dstack([bgr, fr[..., 3]])
            else:
                t = fr
            self.tint_cache[key] = t
        return t

    def gate_sprite(self, seed):
        key = ("gate", seed % 12)
        sp_ = self.rock_cache.get(key)
        if sp_ is None:
            sp_ = self.rock_cache[key] = make_stone_wall(seed % 12)
        return sp_

    def rock_sprite(self, r, seed):
        key = (r, seed % 6)
        s = self.rock_cache.get(key)
        if s is None:
            s = self.rock_cache[key] = make_rock(r, seed % 6, rgb(138, 112, 104))
        return s

    # --- ve
    def render(self):
        k = self.stage % 4
        bk = self.back[k]
        f = bk.draw(self.scroll)
        t = self.t
        self.draw_ambient_back(f)
        # xu, vat pham
        for c in self.coin_l:
            sh = self.fx.sheets["coin"]
            spr = sh.frame(int(t * 30 + c["ph"]) % sh.n, 0.5)
            blit(f, spr, c["x"] - spr.shape[1] / 2, c["y"] - spr.shape[0] / 2)
        for it in self.items:
            sh = self.fx.sheets[it["k"]]
            spr = sh.frame(int(t * 30) % sh.n, 0.5)
            blit(f, spr, it["x"] - spr.shape[1] / 2, it["y"] - spr.shape[0] / 2, True)
        # chuong ngai vat
        for h in self.hazards:
            self.draw_hazard(f, h, bk)
        for e in self.enemies:
            self.draw_enemy(f, e)
        self.draw_chunks(f)
        if self.boss:
            self.draw_boss(f)
        # phi thuyen (mo hinh doi theo man)
        if not self.over:
            ship = self.ships[k]
            if self.inv <= 0 or int(t * 18) % 2 == 0 or self.star > 0:
                th = self.fx.sheets["thrust"]
                tf = self.tint_frame(th, int(t * 30) % th.n, 0.5 if k != 2 else 0.6, THRUST_TINT[k])
                bob = math.sin(t * 6) * 0.6
                hh, ww = ship.shape[:2]
                blit(f, tf, SHIP_X - ww / 2 - tf.shape[1] + 10, self.sy - tf.shape[0] / 2 + 1, True)
                blit(f, ship, SHIP_X - ww / 2, self.sy - hh / 2 + bob)
                if self.star > 0:
                    cv2.circle(f, (SHIP_X, int(self.sy)), 20 + int(2 * math.sin(t * 12)), rgb(255, 230, 100), 1)
                if self.muzzle_t > 0:
                    cv2.circle(f, (SHIP_X + 22, int(self.sy) + 1), 3, (255, 255, 255), -1)
        # dan
        bsh = self.fx.sheets["bolt"]
        for b in self.bullets:
            spr = self.tint_frame(bsh, int(b["t"] * 30 + self.t * 30) % bsh.n, b["scale"], b["tint"])
            blit(f, spr, b["x"] - spr.shape[1] + 12, b["y"] - spr.shape[0] / 2, True)
        for b in self.ebul:
            spr = self.orbs[b["k"]]
            if b["r"] == 5:
                spr = cv2.resize(spr, None, fx=1.25, fy=1.25, interpolation=cv2.INTER_NEAREST)
            blit(f, spr, b["x"] - spr.shape[1] / 2, b["y"] - spr.shape[0] / 2)
        for p in self.parts:
            kk = p[4] / p[5]
            x, y = int(p[0]), int(p[1])
            if 0 <= x < GW and 0 <= y < GH:
                f[y, x] = tuple(int(c * (0.4 + 0.6 * kk)) for c in p[6])
                if kk > 0.5 and x + 1 < GW:
                    f[y, x + 1] = p[6]
        self.fx.draw(f)
        return self.post(f, bk)

    def draw_enemy(self, f, e):
        k = e["k"]
        if k == "fighter":
            spr = self.fighter
        elif k == "raider":
            spr = self.raider
        elif k == "wisp":
            spr = self.wisps[int(self.t * 14 + e["ph"]) % 2]
        else:
            spr = self.wraith
        if e["flash"] > 0:
            spr = tinted_white(spr)
        if k == "wraith" and not self.enemy_solid(e):   # dang an: mo + nhap nhay
            ghost = spr.copy()
            ghost[..., 3] = (ghost[..., 3] * (0.18 if int(self.t * 20) % 2 else 0.08)).astype(np.uint8)
            spr = ghost
        blit(f, spr, e["x"] - spr.shape[1] / 2, e["y"] - spr.shape[0] / 2, k == "wraith")

    def draw_hazard(self, f, h, bk):
        acc = rgb(*STAGES[self.stage % 4]["accent"])
        if h["k"] == "zap":
            (ax, ay), (bx, by) = self.zap_nodes(h)
            for (nx, ny) in ((ax, ay), (bx, by)):
                blit(f, self.node, nx - 7, ny - 7)
            n = max(2, int(h["L"] / 5))
            seed = int(self.t * 22) + int(h["cy"])
            rnd = random.Random(seed)
            pts = []
            for i in range(n + 1):
                tt = i / n
                x = ax + (bx - ax) * tt
                y = ay + (by - ay) * tt
                j = 0 if i in (0, n) else rnd.uniform(-3, 3)
                nx_, ny_ = -(by - ay), (bx - ax)
                l = math.hypot(nx_, ny_) or 1
                pts.append((int(x + nx_ / l * j), int(y + ny_ / l * j)))
            P = np.array(pts, np.int32)
            cv2.polylines(f, [P], False, rgb(70, 150, 255), 3)
            cv2.polylines(f, [P], False, rgb(180, 240, 255), 1)
        elif h["k"] == "missile":
            if h["state"] == "warn":
                if h["t"] >= 0 and int(h["t"] * 8) % 2 == 0:
                    cv2.line(f, (GW - 30, int(h["y"])), (GW - 8, int(h["y"])), rgb(255, 80, 80), 1)
            else:
                blit(f, self.missile, h["x"] - 15, h["y"] - 6)
        elif h["k"] == "flash":
            if h["state"] in ("fly", "fuse"):
                x, y = int(h["x"]), int(h["y"])
                tt = h["t"] if h["state"] == "fuse" else 0.0
                on = int(self.t * (4 + tt * 6) * 2) % 2 == 0
                if h["state"] == "fuse":
                    cv2.circle(f, (x, y), 7 + int(tt * 9), rgb(255, 70, 70) if on else rgb(255, 230, 120), 1)
                    cv2.ellipse(f, (x, y), (13, 13), -90, 0, int(360 * (1 - tt / FLASH_FUSE)), (255, 255, 255), 1)
                cv2.circle(f, (x, y), 5, rgb(100, 110, 130), -1)
                cv2.circle(f, (x - 1, y - 2), 2, rgb(180, 190, 210), -1)
                cv2.rectangle(f, (x - 5, y), (x + 5, y + 1), rgb(255, 80, 80), -1)
                cv2.rectangle(f, (x - 2, y - 8), (x + 2, y - 5), rgb(250, 210, 80), -1)
                if on:
                    cv2.circle(f, (x, y - 8), 2, (255, 255, 255), -1)
        elif h["k"] == "gate":
            x = int(h["x"])
            sx = int(2 * math.sin(self.t * 70)) if h["shake"] > 0 else 0
            mid = (CEIL_Y + FLOOR_Y) // 2
            spr = self.gate_sprite(h.get("seed", 0))
            blit(f, spr, x + sx - spr.shape[1] / 2, CEIL_Y - 3)
            pulse = int(150 + 90 * math.sin(self.t * 6))
            glow = (pulse, min(255, pulse + 40), 90) if h["shake"] <= 0 else rgb(255, 80, 80)
            cv2.rectangle(f, (x + sx - 11, mid - 12), (x + sx + 11, mid + 12), glow, 1)
            tw, th = cv2.getTextSize(h["letter"], cv2.FONT_HERSHEY_SIMPLEX, 0.9, 2)[0]
            cv2.putText(f, h["letter"], (x + sx - tw // 2, mid + th // 2), cv2.FONT_HERSHEY_SIMPLEX, 0.9, glow, 2)
            if h["x"] < GATE_FAR:
                p = min(1.0, (GATE_FAR - h["x"]) / (GATE_FAR - GATE_NEAR))
                rr = 14 + int(30 * (1 - p))                    # vong thu dan vao ky hieu khi tuong lai gan
                low = p > 0.9
                ring = (rgb(255, 90, 90) if int(self.t * 8) % 2 else rgb(255, 255, 255)) if low else \
                    (rgb(255, 225, 90) if p > 0.67 else (rgb(150, 255, 150) if p > 0.34 else rgb(120, 230, 255)))
                cv2.circle(f, (x + sx, mid), 14, rgb(70, 130, 170), 1, cv2.LINE_AA)
                cv2.circle(f, (x + sx, mid), rr, ring, 2 if p > 0.67 else 1, cv2.LINE_AA)
                for k in range(8):
                    a = self.t * 1.5 + k * math.pi / 4
                    px, py = int(x + sx + math.cos(a) * rr), int(mid + math.sin(a) * rr)
                    if 0 <= px < GW and 0 <= py < GH:
                        f[py, px] = (255, 255, 255)
        elif h["k"] == "rock":
            spr = self.rock_sprite(h["r"], h["seed"])
            blit(f, spr, h["x"] - spr.shape[1] / 2, h["y"] - spr.shape[0] / 2)
        elif h["k"] == "meteor":
            if h["state"] == "warn":
                if h["t"] >= 0 and int(h["t"] * 10) % 2 == 0:
                    for i in range(0, 14):
                        x = GW - 6 - i * 20
                        y = h["y0"] + (GW + 12 - x) * h["vy"] / 260
                        cv2.line(f, (int(x), int(y)), (int(x - 7), int(y + 7 * h["vy"] / 260)), rgb(255, 140, 70), 1)
            else:
                x, y = int(h["x"]), int(h["y"])
                cv2.circle(f, (x, y), 6, rgb(255, 120, 40), -1)
                cv2.circle(f, (x, y), 4, rgb(255, 210, 100), -1)
                cv2.circle(f, (x - 1, y - 1), 2, (255, 255, 255), -1)
                cv2.line(f, (x + 6, y - 3), (x + 30, y - 10), rgb(255, 150, 60), 2)
        elif h["k"] == "geyser":
            x = int(h["x"])
            if h["state"] == "warn":
                if h["t"] >= 0:
                    w = 5 + int(2 * math.sin(self.t * 20))
                    cv2.rectangle(f, (x - w, FLOOR_Y - 1), (x + w, FLOOR_Y + 3), rgb(255, 140, 40), -1)
                    cv2.rectangle(f, (x - 2, FLOOR_Y - 2), (x + 2, FLOOR_Y + 3), rgb(255, 230, 120), -1)
            else:
                ease = min(1.0, h["t"] / 0.15)
                top = int(FLOOR_Y - h["h"] * ease)
                jit = int(2 * math.sin(self.t * 40))
                pts = np.array([(x - 8, FLOOR_Y + 2), (x - 6 + jit, top + 6), (x - 3, top), (x + 3, top + jit), (x + 6, top + 6), (x + 8, FLOOR_Y + 2)], np.int32)
                cv2.fillPoly(f, [pts], rgb(255, 100, 30))
                pts2 = np.array([(x - 5, FLOOR_Y + 2), (x - 3, top + 10), (x, top + 4), (x + 3, top + 10), (x + 5, FLOOR_Y + 2)], np.int32)
                cv2.fillPoly(f, [pts2], rgb(255, 200, 80))
                cv2.rectangle(f, (x - 1, top + 10), (x + 1, FLOOR_Y + 2), rgb(255, 250, 220), -1)
        elif h["k"] == "bhole":
            x, y = int(h["x"]), int(h["y"])
            cv2.circle(f, (x, y), int(h["R"]), rgb(60, 30, 110), 1)
            for i in range(14):
                a = self.t * 3 + i * 0.45
                rr = 11 + (i % 5) * 4
                px, py = int(x + math.cos(a * (1.5 - (i % 5) * 0.12)) * rr), int(y + math.sin(a * (1.5 - (i % 5) * 0.12)) * rr * 0.55)
                f[max(0, min(GH - 1, py)), max(0, min(GW - 1, px))] = rgb(220, 170, 255) if i % 2 else rgb(150, 100, 240)
            cv2.circle(f, (x, y), 10, rgb(150, 90, 240), 1)
            cv2.circle(f, (x, y), 8, rgb(12, 4, 28), -1)
            cv2.circle(f, (x, y), 5, (0, 0, 0), -1)
        elif h["k"] == "wall":
            x = int(h["x"])
            top, bot = int(h["gy"] - h["gh"] / 2), int(h["gy"] + h["gh"] / 2)
            fl = int(self.t * 30) % 3
            for (y0, y1) in ((CEIL_Y, top), (bot, FLOOR_Y)):
                if y1 > y0:
                    cv2.rectangle(f, (x - 4, y0), (x + 4, y1), rgb(140, 70, 230), -1)
                    cv2.rectangle(f, (x - 2, y0), (x + 2, y1), rgb(220, 170, 255) if fl else rgb(255, 255, 255), -1)
                    for yy in range(y0 + (self.t * 40 % 6).__int__(), y1, 6):
                        f[yy, x - 6:x + 7] = rgb(190, 140, 255)
            for yy in (top, bot):
                cv2.rectangle(f, (x - 7, yy - 2), (x + 7, yy + 2), rgb(255, 255, 255), -1)
        elif h["k"] == "laser":
            y = int(h["y"])
            blit_rect = lambda x0, y0, x1, y1, col: cv2.rectangle(f, (x0, y0), (x1, y1), col, -1)
            if h["state"] == "warn":
                if int(h["t"] * 12) % 2 == 0:
                    for x in range(0, GW, 8):
                        cv2.line(f, (x, y), (x + 3, y), rgb(255, 80, 80), 1)
                blit_rect(GW - 8, y - 8, GW - 1, y + 8, rgb(70, 76, 100))
                cv2.rectangle(f, (GW - 8, y - 2), (GW - 4, y + 2), rgb(255, 80, 80), -1)
                if int(h["t"] * 10) % 3 == 0 and not h.get("pinged"):
                    h["pinged"] = True
                    self.fx.spawn("warn", GW - 22, y, 0.5, dur=1.2)
            else:
                th = 5 + int(2 * math.sin(self.t * 60))
                blit_rect(0, y - th, GW - 9, y + th, rgb(255, 60, 90))
                blit_rect(0, y - th + 2, GW - 9, y + th - 2, rgb(255, 200, 210))
                blit_rect(0, y - 1, GW - 9, y + 1, (255, 255, 255))
                blit_rect(GW - 8, y - 8, GW - 1, y + 8, rgb(70, 76, 100))
                cv2.rectangle(f, (GW - 8, y - 3), (GW - 4, y + 3), (255, 255, 255), -1)

    def draw_boss(self, f):
        b = self.boss
        k = b["kind"]
        art = self.boss_art[k]
        flash = b["flash"] > 0
        spr = self.boss_flash[k] if flash else art
        bx, by = b["x"], b["y"]
        if b["state"] == "enter":
            by += math.sin(self.t * 8) * 1.5
        if k == "wyrm":
            sg = self.boss_flash["seg"] if flash else self.boss_art["seg"]
            for i in range(6, 0, -1):
                idx = min(i * 16, max(len(b["hist"]) - 1, 0))
                if b["hist"]:
                    sx, sy = b["hist"][idx]
                    blit(f, sg, sx - 13 + 12, sy - 13)
        blit(f, spr, bx - spr.shape[1] / 2, by - spr.shape[0] / 2)
        if k == "maw" and b["state"] == "tele":
            cv2.line(f, (int(bx) - 40, int(by)), (SHIP_X, int(by)), rgb(255, 120, 60), 1)
        if k == "seer":
            for i in range(4):
                a = self.t * 1.4 + i * math.pi / 2
                cx, cy = bx + math.cos(a) * 46, by + math.sin(a) * 28
                pts = np.array([(cx, cy - 5), (cx + 3, cy), (cx, cy + 5), (cx - 3, cy)], np.int32)
                cv2.fillPoly(f, [pts], rgb(230, 130, 255))
                cv2.polylines(f, [pts], True, (30, 16, 36), 1)
            if b["beam"]:
                bm = b["beam"]
                ex, ey = bx + math.cos(bm["ang"]) * 500, by + math.sin(bm["ang"]) * 500
                if bm["t"] < 1.0:
                    if int(bm["t"] * 14) % 2 == 0:
                        cv2.line(f, (int(bx), int(by)), (int(ex), int(ey)), rgb(255, 120, 230), 1)
                elif bm["t"] < 1.7:
                    cv2.line(f, (int(bx), int(by)), (int(ex), int(ey)), rgb(255, 80, 220), 9)
                    cv2.line(f, (int(bx), int(by)), (int(ex), int(ey)), rgb(255, 210, 250), 5)
                    cv2.line(f, (int(bx), int(by)), (int(ex), int(ey)), (255, 255, 255), 2)

    def post(self, f, bk):
        if self.shake > 0:
            dx, dy = int(random.uniform(-1, 1) * self.shake * 5), int(random.uniform(-1, 1) * self.shake * 4)
            f = np.roll(f, (dy, dx), axis=(0, 1))
        hi = cv2.subtract(f, np.full_like(f, 135))
        hi = cv2.GaussianBlur(hi, (0, 0), 2.2)
        f = cv2.add(f, cv2.addWeighted(hi, 1.5, hi, 0, 0))
        big = cv2.resize(f, (VW, VH), interpolation=cv2.INTER_NEAREST)
        big[1::2] = (big[1::2].astype(np.uint16) * 238 >> 8).astype(np.uint8)
        big = (big.astype(np.float32) * self.vig).clip(0, 255).astype(np.uint8)
        if self.hit_fx > 0:
            red = np.zeros_like(big)
            red[:] = (0, 0, 255)
            big = cv2.addWeighted(big, 1 - 0.3 * self.hit_fx, red, 0.3 * self.hit_fx, 0)
        if self.flash > 0:
            fl = np.zeros_like(big)
            fl[:] = self.flash_col
            big = cv2.addWeighted(big, 1 - min(self.flash, 1) * 0.85, fl, min(self.flash, 1) * 0.85, 0)
        if self.blind > 0:
            a = min(1.0, self.blind / 1.3) * 0.96
            big = cv2.addWeighted(big, 1 - a, np.full_like(big, 255), a, 0)
        self.draw_hud(big)
        return big

    def draw_hud(self, big):
        st = STAGES[self.stage % 4]
        acc = rgb(*st["accent"])
        put(big, f"{int(self.meters)}m", (14, 34), 1.0, (255, 255, 255), 3)
        put(big, f"BEST {max(self.best, int(self.meters))}m", (14, 54), 0.45, (210, 215, 240), 1)
        # tim
        for i in range(self.max_hp):
            col = rgb(255, 70, 100) if i < self.hp else rgb(70, 40, 70)
            pts = heart_pts(24 + i * 24, 76, 9)
            cv2.fillPoly(big, [np.round(pts).astype(np.int32)], col, cv2.LINE_AA)
            cv2.polylines(big, [np.round(pts).astype(np.int32)], True, (20, 8, 24), 2, cv2.LINE_AA)
        # xu
        cs = self.fx.sheets["coin"]
        spr = cs.frame(int(self.t * 30) % cs.n, 0.6)
        up = cv2.resize(spr, None, fx=S, fy=S, interpolation=cv2.INTER_NEAREST)
        h, w = up.shape[:2]
        tmp = big[8:8 + h, VW - 130:VW - 130 + w]
        a = up[..., 3:4].astype(np.uint16)
        tmp[:] = ((tmp.astype(np.uint16) * (255 - a) + up[..., :3].astype(np.uint16) * a) // 255).astype(np.uint8)
        put(big, f"{self.coins}", (VW - 130 + w + 6, 38), 0.9, rgb(255, 225, 90), 2)
        # vong ULT
        cx, cy, r = 28, VH - 28, 16
        cv2.circle(big, (cx, cy), r, (36, 22, 40), -1, cv2.LINE_AA)
        full = self.energy >= 100
        col = (rgb(160, 230, 255) if int(self.t * 6) % 2 else rgb(255, 255, 255)) if full else rgb(255, 215, 80)
        cv2.ellipse(big, (cx, cy), (r, r), -90, 0, 360 * self.energy / 100, col, 4, cv2.LINE_AA)
        cv2.fillPoly(big, [np.round(star_pts(cx, cy, 7, 3)).astype(np.int32)], col if full else rgb(150, 140, 160), cv2.LINE_AA)
        put(big, "ULT", (cx + 22, cy + 5), 0.5, col, 1)
        # thanh mau boss
        if self.boss:
            b = self.boss
            w = 300
            x0 = VW // 2 - w // 2
            cv2.rectangle(big, (x0 - 2, 12), (x0 + w + 2, 28), (20, 12, 28), -1)
            cv2.rectangle(big, (x0, 14), (x0 + int(w * max(b["hp"], 0) / b["max"]), 26),
                          rgb(255, 80, 120) if not b["phase2"] else rgb(255, 160, 60), -1)
            cv2.rectangle(big, (x0 - 2, 12), (x0 + w + 2, 28), (230, 225, 240), 1)
            put(big, st["boss"], (x0, 44), 0.5, (255, 255, 255), 1)
        # tien trinh toi boss
        elif self.phase == "run":
            pr = max(0.0, min(1.0, 1 - (self.stage_end - self.meters) / STAGE_M))
            x0, w = VW // 2 - 90, 180
            cv2.rectangle(big, (x0, 14), (x0 + w, 20), (36, 22, 44), -1)
            cv2.rectangle(big, (x0, 14), (x0 + int(w * pr), 20), acc, -1)
            cv2.rectangle(big, (x0, 14), (x0 + w, 20), (225, 225, 240), 1)
            put(big, f"{st['name']}", (x0, 38), 0.45, acc, 1)
            cv2.circle(big, (x0 + w + 8, 17), 6, rgb(255, 90, 100), -1, cv2.LINE_AA)
        for p in self.pops:
            put(big, p[2], (int(p[0] * S), int(p[1] * S)), 0.6, p[3], 2)
        if self.banner[1] > 0:
            a = min(1.0, self.banner[1])
            ov = big.copy()
            txt = self.banner[0]
            put(ov, txt, (VW // 2 - len(txt) * 11, VH // 2 - 10), 1.1, (255, 255, 255), 3)
            cv2.addWeighted(ov, a, big, 1 - a, 0, big)
        if self.prompt[1] > 0 and not self.over:
            txt, _, col, sub = self.prompt
            sc = 1.5 if len(txt) < 8 else 0.95
            tw = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, sc, 3)[0][0]
            put(big, txt, (VW // 2 - tw // 2, 100), sc, col, 3)
            if sub:
                sw = cv2.getTextSize(sub, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)[0][0]
                put(big, sub, (VW // 2 - sw // 2, 126), 0.5, (255, 255, 255), 1)
        if self.t < 9 and not self.over:
            a = 1.0 if self.t < 6 else (9 - self.t) / 3
            ov = big.copy()
            put(ov, "Trai: nhich len/xuong = BAY   Phai: co ngon tay = BAN   2 ngon tro cham nhau = ULT",
                (22, VH - 44), 0.5, (255, 255, 255), 1)
            cv2.addWeighted(ov, a * 0.9, big, 1 - a * 0.9, 0, big)
        if self.over:
            a = min(1.0, self.dead_t / 1.0)
            ov = (big * 0.35).astype(np.uint8)
            big[:] = cv2.addWeighted(big, 1 - a, ov, a, 0)
            if a > 0.5:
                put(big, "GAME OVER", (VW // 2 - 150, VH // 2 - 24), 1.8, (90, 90, 255), 4)
                put(big, f"{int(self.meters)}m   XU {self.coins}   BOSS HA {self.bosses_down}   DIET {self.kills}",
                    (VW // 2 - 220, VH // 2 + 16), 0.7)
                put(big, "NHAN R hoac LAM KY HIEU 2 TAY DE CHOI LAI", (VW // 2 - 225, VH // 2 + 52), 0.55)


def heart_pts(cx, cy, s):
    t = np.linspace(0, 2 * math.pi, 36)
    x = 16 * np.sin(t) ** 3
    y = 13 * np.cos(t) - 5 * np.cos(2 * t) - 2 * np.cos(3 * t) - np.cos(4 * t)
    k = s / 17.0
    return np.stack([cx + x * k, cy - y * k], 1)


def star_pts(cx, cy, r1, r2, n=5, rot=-90):
    pts = []
    for i in range(n * 2):
        r = r1 if i % 2 == 0 else r2
        a = math.radians(rot + i * 180 / n)
        pts.append((cx + r * math.cos(a), cy + r * math.sin(a)))
    return np.array(pts, np.float32)


def put(img, text, org, scale=1.0, color=(255, 255, 255), th=1, shadow=True):
    if shadow:
        cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (12, 6, 18), th + 2, cv2.LINE_AA)
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, th, cv2.LINE_AA)


# ----------------------------------------------------------------- giao dien
def draw_panel(panel, game, gest, fps, cam_ok):
    panel[:] = (28, 18, 22)
    st = STAGES[game.stage % 4]
    col = rgb(*st["accent"])
    pw = panel.shape[1]
    put(panel, "GALAXY", (12, 28), 0.7, (255, 255, 255), 2, False)
    put(panel, "RUNNER", (12, 52), 0.6, (200, 200, 255), 1, False)
    put(panel, f"Man {game.stage + 1}: {st['name']}", (12, 78), 0.45, col, 1, False)
    cv2.rectangle(panel, (12, 92), (pw - 12, 114), (60, 40, 50), -1)
    cv2.rectangle(panel, (12, 92), (12 + int((pw - 24) * game.energy / 100), 114),
                  rgb(255, 215, 80) if game.energy < 100 else rgb(120, 230, 255), -1)
    cv2.rectangle(panel, (12, 92), (pw - 12, 114), (230, 230, 255), 1)
    put(panel, "NANG LUONG" if game.energy < 100 else "CHAM 2 TAY = ULT!", (18, 108), 0.42, (255, 255, 255), 1, False)

    def row(y, label, ok):
        cv2.circle(panel, (20, y - 5), 6, (80, 230, 100) if ok else (70, 70, 90), -1)
        put(panel, label, (34, y), 0.42, (230, 230, 240), 1, False)

    row(146, f"TRAI bay y={gest.ly:.2f}", gest.has_l)
    row(170, f"PHAI ban curl={gest.curl:.2f}", gest.has_r)
    row(194, f"ULT 2 tay {max(gest.ult_t, 0) / 0.25 * 100:.0f}%", gest.ult_sign)
    if game.eye_found or game.key_eyes:
        row(218, f"MAT {'NHAM' if game.eyes_closed else 'MO'}  {game.eye_val:.2f}" + ("  [phim X]" if game.key_eyes else ""),
            game.eyes_closed)
    else:
        row(218, "MAT: khong thay mat (hoac X)", False)
    if game.voice_on:
        row(242, "MIC KHONG CO TIENG! (--mics)" if game.voice_silent else "GIONG " + (game.voice_txt.replace("nghe: ", "") or "..."),
            game.voice_level > 0.15)
        cv2.rectangle(panel, (34, 248), (34 + int(150 * game.voice_level), 252), (120, 230, 255), -1)
    else:
        row(242, "GIONG: tat (phim 1/2/3)", False)
    tips = ["TRAI len/xuong = BAY, PHAI co ngon = BAN", "2 TAY cham ngon = ULT",
            "Boss man1: bom flash -> NHAM MAT", "Man2: tuong A/B/C -> HO ky tu",
            "Phim: X mat, 1/2/3 ABC, N qua man, B boss"]
    for i, t in enumerate(tips):
        put(panel, t, (12, 274 + i * 15), 0.34, (190, 200, 230), 1, False)
    put(panel, f"FPS {fps:0.0f}" + ("" if cam_ok else " (khong co camera)"), (12, 354), 0.4, (150, 255, 150), 1, False)


def draw_hands(cam, hands):
    for name, pts in hands.items():
        wx, wy = int(pts[0][0] * CAM_W), int(pts[0][1] * CAM_H)
        txt = "TRAI: BAY" if name == "Left" else "PHAI: BAN"
        pos = (max(wx - 40, 5), min(wy + 28, CAM_H - 8))
        cv2.putText(cam, txt, pos, cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(cam, txt, pos, cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                    (255, 255, 120) if name == "Left" else (120, 220, 255), 1, cv2.LINE_AA)
        p = (pts * [CAM_W, CAM_H]).astype(int)
        for a, b in HAND_CONNECTIONS:
            cv2.line(cam, tuple(p[a]), tuple(p[b]), (120, 255, 120), 2, cv2.LINE_AA)
        for i, q in enumerate(p):
            cv2.circle(cam, tuple(q), 4 if i in (4, 8, 12, 16, 20) else 3, (255, 255, 255), -1, cv2.LINE_AA)


def compose(cam, game, gest, hands, fps, cam_ok):
    canvas = np.zeros((WIN_H, WIN_W, 3), np.uint8)
    draw_hands(cam, hands)
    if game.eye_found or game.key_eyes:
        put(cam, "MAT: NHAM" if game.eyes_closed else "MAT: MO", (10, 26), 0.6,
            (90, 90, 255) if game.eyes_closed else (120, 255, 160), 2)
    canvas[CAM_H:] = game.render()
    canvas[:CAM_H, :CAM_W] = cam
    draw_panel(canvas[:CAM_H, CAM_W:], game, gest, fps, cam_ok)
    if not game.over:
        ship = (SHIP_X * S, CAM_H + int(game.sy * S))
        if gest.l_px is not None:
            cv2.line(canvas, gest.l_px, (ship[0], ship[1] - 20), (255, 255, 200), 1, cv2.LINE_AA)
            cv2.circle(canvas, gest.l_px, 6, (255, 255, 160), 2, cv2.LINE_AA)
        if gest.r_px is not None:
            cv2.line(canvas, gest.r_px, (ship[0] + 40, ship[1]), (200, 240, 255), 1, cv2.LINE_AA)
            cv2.circle(canvas, gest.r_px, 6, (160, 220, 255), 2, cv2.LINE_AA)
    cv2.line(canvas, (0, CAM_H), (WIN_W, CAM_H), (255, 255, 255), 1)
    return canvas


# ----------------------------------------------------------------- vong lap chinh
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cam", type=int, default=0)
    ap.add_argument("--swap", action="store_true")
    ap.add_argument("--nocam", action="store_true")
    ap.add_argument("--selftest", type=int, default=0)
    ap.add_argument("--mics", action="store_true", help="liet ke micro roi thoat")
    ap.add_argument("--mic", type=int, default=None, help="so thu tu micro (xem --mics)")
    ap.add_argument("--stage", type=int, default=1, help="bat dau o man so (1-4) de test")
    ap.add_argument("--noface", action="store_true", help="tat nhan dang nham mat (dung phim X)")
    ap.add_argument("--novoice", action="store_true", help="tat nhan dang giong noi (dung phim 1/2/3)")
    args = ap.parse_args()
    if args.mics:
        try:
            import sounddevice as sd
            for i, d in enumerate(sd.query_devices()):
                if d["max_input_channels"] > 0:
                    print(f"  [{i}] {d['name']}")
            print("Chon micro: python galaxy_runner.py --mic SO")
        except Exception as e:
            print("Chua cai sounddevice:", e)
        return
    game, gest = Game(), Gestures()
    for _ in range(max(0, args.stage - 1)):
        game.skip_stage()
    if args.selftest:
        return selftest(game, gest, args.selftest)

    cap, tracker, cam_ok, face, voice = None, None, False, None, None
    if not args.nocam:
        cap = cv2.VideoCapture(args.cam)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        cam_ok = cap.isOpened()
        if cam_ok:
            tracker = HandTracker()
            tracker.swap = args.swap
            if not args.noface:
                try:
                    face = FaceTracker()
                except Exception as e:
                    print("Khong khoi dong duoc nhan dang khuon mat:", e, "-> dung phim X de nham mat.")
        else:
            print("Khong mo duoc camera -> chuyen sang che do phim.")

    if not args.novoice:
        try:
            voice = VoiceListener(args.mic)
            print(f"Giong noi: SAN SANG, micro = {voice.name}. Hay noi thu: thanh GIONG tren bang thong tin phai nhay.")
        except Exception as e:
            print("Chua dung duoc giong noi (", e, ") -> dung phim 1/2/3. Muon bat: python -m pip install -r requirements-voice.txt")
    if winsound is not None:
        beep(660, 140)
        print("Am thanh: neu ban nghe 1 tieng bip luc nay la OK (kiem tra loa/am luong neu khong nghe).")
    cv2.namedWindow("Galaxy Runner", cv2.WINDOW_AUTOSIZE)
    key_y, key_until = 0.5, 0.0
    eyes, key_eyes, face_state, frame_i = Eyes(), False, (False, 0.0), 0
    last, fps = time.time(), 60.0
    while True:
        now = time.time()
        dt = min(now - last, 0.05)
        last = now
        fps = fps * 0.9 + (1 / max(dt, 1e-3)) * 0.1
        hands = {}
        cam = np.full((CAM_H, CAM_W, 3), (30, 25, 25), np.uint8)
        if cam_ok:
            ok, frame = cap.read()
            if ok:
                frame = cv2.flip(frame, 1)
                h, w = frame.shape[:2]
                nw = int(h * CAM_W / CAM_H)
                x0 = max((w - nw) // 2, 0)
                cam = cv2.resize(frame[:, x0:x0 + nw], (CAM_W, CAM_H))
                hands = tracker.process(cam)
                frame_i += 1
                if face and (game.need_eyes or frame_i % 4 == 0):
                    face_state = face.process(cam)
        else:
            put(cam, "KHONG CO CAMERA - dung phim", (60, CAM_H // 2), 0.8, (200, 200, 255), 2)
        out = gest.update(hands, dt)
        key = cv2.waitKey(1) & 0xFF
        if 65 <= key <= 90:
            key += 32
        inp = {"shoot": out["shoot"], "hold": gest.hold, "ult": out["ult"], "restart": False}
        if key == 27:
            break
        if key in (ord("w"), 82):
            key_y = max(0.0, key_y - 0.1)
            gest.ly = key_y
        elif key in (ord("s"), 84):
            key_y = min(1.0, key_y + 0.1)
            gest.ly = key_y
        elif key == ord(" "):
            inp["shoot"] = True
        elif key == ord("e"):
            inp["ult"] = True
        elif key == ord("r"):
            inp["restart"] = True
        elif key == ord("c"):
            gest.recenter()
        elif key == ord("n"):
            game.skip_stage()
        elif key == ord("b"):
            game.skip_to_boss()
        elif key == ord("x"):
            key_eyes = not key_eyes
        elif key in (ord("1"), ord("2"), ord("3")):
            inp["letter"], inp["letter_src"] = "ABC"[key - ord("1")], "key"
        elif key == ord("t") and tracker:
            tracker.swap = not tracker.swap
        if game.over and out["ult"]:
            inp["restart"] = True
        inp["target_y"] = gest.ly
        eyes.update(face_state[0], face_state[1], dt, key_eyes)
        inp["eyes"] = eyes.closed
        if voice and "letter" not in inp:
            L = voice.poll()
            if L:
                inp["letter"], inp["letter_src"] = L, "voice"
        inp["voice_ok"] = (not cam_ok) or gest.has_r        # hop nhat: giong noi chi tinh khi tay phai dang hien
        game.eye_val, game.eye_found, game.key_eyes = eyes.v, eyes.found, key_eyes
        game.voice_on = voice is not None
        game.voice_silent = bool(voice and time.time() - voice.t0 > 4 and voice.peak < 0.02)
        if voice:
            heard = voice.heard()
            game.voice_txt = f"nghe: {heard}" if heard else "nghe: ..."
            game.voice_level = voice.level
        game.update(dt, inp)
        cv2.imshow("Galaxy Runner", compose(cam, game, gest, hands, fps, cam_ok))
        if cv2.getWindowProperty("Galaxy Runner", cv2.WND_PROP_VISIBLE) < 1:
            break
    if voice:
        voice.running = False
    if cap:
        cap.release()
    cv2.destroyAllWindows()


def selftest(game, gest, n):
    """Mo phong khong can camera: bot bay/ban tu dong, ep qua cac boss, luu anh."""
    random.seed(11)
    dt = 1 / 30
    cam = np.full((CAM_H, CAM_W, 3), (30, 25, 25), np.uint8)
    saved, times = 0, []
    snaps = {}
    for i in range(n):
        ly = 0.5 + 0.35 * math.sin(i * 0.045)
        # bot: ne tia/ten lua gan nhat
        thr = [h for h in game.hazards if h["k"] == "missile" and h["state"] == "fly"]
        inp = {"target_y": ly, "shoot": False, "hold": True, "ult": False, "restart": game.over}
        game.hp = max(game.hp, 2)           # bot khong chet de test boss
        if game.phase == "run" and i % 300 == 150 and game.meters < game.stage_end - 50:
            pass
        if game.energy >= 100 and i % 90 == 0:
            inp["ult"] = True
        if game.phase == "run" and i == 200:
            game.scroll = (game.stage_end - 8) * 28   # nhay gan boss
        if game.boss and game.boss["state"] == "fight" and "seen" not in game.boss:
            game.boss["seen"] = i
        if game.boss and game.boss.get("seen") and i - game.boss["seen"] > 150 and game.stage < 3:
            game.hurt_boss(game.boss["max"])
        if game.boss and game.stage == 3 and game.boss.get("seen") and i - game.boss["seen"] > 200:
            game.hurt_boss(game.boss["max"])
        t0 = time.time()
        game.update(dt, inp)
        img = compose(cam.copy(), game, gest, {}, 30, False)
        times.append(time.time() - t0)
        key = (game.phase, game.stage)
        if (key not in snaps) and game.phase in ("run", "boss", "clear", "warn"):
            snaps[key] = i
            cv2.imwrite(f"selftest_{saved}_{game.phase}{game.stage}.png", img)
            saved += 1
        if game.boss and game.boss.get("seen") and i - game.boss["seen"] == 60:
            cv2.imwrite(f"selftest_boss{game.stage}.png", img)
        if game.phase == "run" and game.stage == 1 and not hasattr(game, "_stg"):
            game._stg = True
            for _ in range(5):
                game.update(dt, dict(inp, ult=False))
    print("OK frames", n, "stage", game.stage, "m", int(game.meters), "coins", game.coins, "kills", game.kills,
          "bosses", game.bosses_down, "hp", game.hp, "ms/frame", round(1000 * sum(times) / len(times), 1))


if __name__ == "__main__":
    main()
