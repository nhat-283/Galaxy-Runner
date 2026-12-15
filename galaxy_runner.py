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

EYE_ON = 0.40                            # diem nham mat (blendshape eyeBlink, 0=mo 1=nham) -> xem so tren bang thong tin
EYE_HOLD = 0.10                          # phai giu nham mat >= 0.2s moi tinh (chop mat binh thuong khong tinh)
FLASH_FUSE = 1.8                         # tu luc bom dung lai den luc no (giay)
FLASH_BEEPS = (0.0, 0.6, 1.2, 1.5)      # thoi diem keu bip
FLASH_WINDOW = 1.1                       # chi can nham mat trong 1.1s cuoi truoc khi no la tinh la an toan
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
CTRL_RANGE = 0.20                        # tay trai di chuyen ~26% chieu cao camera la quet het man hinh
STAGE_M = 260                            # do dai moi man (met) truoc khi boss xuat hien

HAND_CONNECTIONS = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (5, 9), (9, 10),
                    (10, 11), (11, 12), (9, 13), (13, 14), (14, 15), (15, 16), (13, 17), (17, 18),
                    (18, 19), (19, 20), (0, 17)]


def rgb(*c):
    return (int(c[2]), int(c[1]), int(c[0]))


# ----------------------------------------------------------------- chu tieng Viet co dau (PIL + font Fira Sans)
try:
    from PIL import Image as PImage, ImageDraw as PDraw, ImageFont as PFont
except Exception:          # chua cai pillow -> dung chu khong dau cua OpenCV
    PImage = None
FONT_DIR = os.path.join(HERE, "assets", "fonts")
_FONTS, _TXT = {}, {}


def _font(size, bold=False):
    key = (int(size), bold)
    if key not in _FONTS:
        f = None
        if PImage is not None:
            try:
                f = PFont.truetype(os.path.join(FONT_DIR, "FiraSans-Black.ttf" if bold else "FiraSans-SemiBold.ttf"), int(size))
            except Exception:
                f = None
        _FONTS[key] = f
    return _FONTS[key]


def no_accent(s):
    import unicodedata
    s = s.replace("đ", "d").replace("Đ", "D")
    return unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode()


def text_img(text, size, color, bold=False, shadow=True, outline=0):
    """Anh BGRA cua dong chu + vi tri baseline. color la BGR."""
    key = (text, int(size), tuple(color), bold, shadow, outline)
    hit = _TXT.get(key)
    if hit is not None:
        return hit
    f = _font(size, bold)
    if f is None:
        return None
    asc, desc = f.getmetrics()
    l, t, r, b = f.getbbox(text)
    pad = 2 + outline + (2 if shadow else 0)
    top = int(size * 0.32)
    W, H = max(1, r - l) + pad * 2 + 2, asc + desc + top + pad * 2
    im = PImage.new("RGBA", (W, H), (0, 0, 0, 0))
    d = PDraw.Draw(im)
    org = (pad - l, pad + top)
    fill = (int(color[2]), int(color[1]), int(color[0]), 255)
    if shadow:
        d.text((org[0] + 2, org[1] + 2), text, font=f, fill=(10, 4, 18, 200), stroke_width=outline, stroke_fill=(10, 4, 18, 200))
    d.text(org, text, font=f, fill=fill, stroke_width=outline, stroke_fill=(14, 6, 24, 255))
    a = np.array(im)
    res = (np.ascontiguousarray(a[..., [2, 1, 0, 3]]), pad + top + asc, r - l)
    if len(_TXT) > 900:
        _TXT.clear()
    _TXT[key] = res
    return res


def blit_a(dst, spr, x, y, alpha=1.0, add=False):
    """Ve anh BGRA (co the nhan them do trong suot alpha) len anh BGR, cat theo bien."""
    h, w = spr.shape[:2]
    x, y = int(round(x)), int(round(y))
    x0, y0, x1, y1 = max(x, 0), max(y, 0), min(x + w, dst.shape[1]), min(y + h, dst.shape[0])
    if x0 >= x1 or y0 >= y1 or alpha <= 0:
        return
    s = spr[y0 - y:y1 - y, x0 - x:x1 - x]
    a = s[..., 3:4].astype(np.uint16)
    if alpha < 1.0:
        a = (a * int(alpha * 256)) >> 8
    d = dst[y0:y1, x0:x1]
    if add:
        d[:] = np.minimum(255, d.astype(np.uint16) + (s[..., :3].astype(np.uint16) * a // 255)).astype(np.uint8)
    else:
        d[:] = ((d.astype(np.uint16) * (255 - a) + s[..., :3].astype(np.uint16) * a) // 255).astype(np.uint8)


def vtext(img, text, x, y, size=22, color=(255, 255, 255), bold=False, anchor="l", shadow=True, outline=0, alpha=1.0):
    """Ve chu tieng Viet. (x, y) = diem baseline; anchor l/c/r = can trai/giua/phai. Tra ve do rong."""
    r = text_img(text, size, color, bold, shadow, outline)
    if r is None:
        t = no_accent(text)
        sc = size / 30.0
        th = 2 if bold else 1
        w = cv2.getTextSize(t, cv2.FONT_HERSHEY_SIMPLEX, sc, th)[0][0]
        xx = x - (w // 2 if anchor == "c" else w if anchor == "r" else 0)
        if shadow:
            cv2.putText(img, t, (int(xx), int(y)), cv2.FONT_HERSHEY_SIMPLEX, sc, (12, 6, 18), th + 2, cv2.LINE_AA)
        cv2.putText(img, t, (int(xx), int(y)), cv2.FONT_HERSHEY_SIMPLEX, sc, color, th, cv2.LINE_AA)
        return w
    spr, base, w = r
    xx = x - (w // 2 if anchor == "c" else w if anchor == "r" else 0)
    blit_a(img, spr, xx - 2, y - base, alpha)
    return w


def text_w(text, size=22, bold=False):
    r = text_img(text, size, (255, 255, 255), bold, False)
    if r is None:
        return cv2.getTextSize(no_accent(text), cv2.FONT_HERSHEY_SIMPLEX, size / 30.0, 1)[0][0]
    return r[2]


def wrap(text, size, maxw, bold=False):
    out, line = [], ""
    for w in text.split(" "):
        t = (line + " " + w).strip()
        if text_w(t, size, bold) > maxw and line:
            out.append(line)
            line = w
        else:
            line = t
    if line:
        out.append(line)
    return out


# ----------------------------------------------------------------- sprite chi tiet (cat tu bo asset), ve o do phan giai man hinh
SPR_DIR = os.path.join(HERE, "assets", "sprites")


def load_spr(name, w=None, h=None):
    im = cv2.imread(os.path.join(SPR_DIR, name + ".png"), cv2.IMREAD_UNCHANGED)
    if im is None:
        return None
    if im.shape[2] == 3:
        im = np.dstack([im, np.full(im.shape[:2], 255, np.uint8)])
    k = (w / im.shape[1]) if w else (h / im.shape[0])
    out = sharpen_spr(cv2.resize(im, None, fx=k, fy=k, interpolation=cv2.INTER_AREA if k < 1 else cv2.INTER_CUBIC))
    if name.startswith(CRISP_PREFIX):
        out = hard_edge(out)
    return out


CRISP_PREFIX = ("ship", "m_", "ma_", "enemy_", "boss_", "ba_")


def hard_edge(spr, th=120):
    """Vien cung: alpha chi con 0 hoac 255 (khong con quang mo quanh hinh)."""
    out = spr.copy()
    out[..., 3] = np.where(spr[..., 3] > th, 255, 0).astype(np.uint8)
    return out


def sharpen_spr(spr, amount=1.0, sigma=0.8):
    """Lam net sprite BGRA (unsharp mask tren mau, giu nguyen alpha) de hinh bot mo."""
    if spr is None or spr.shape[0] < 6:
        return spr
    rgb_ = spr[..., :3].astype(np.float32)
    bl = cv2.GaussianBlur(rgb_, (0, 0), sigma)
    out = spr.copy()
    out[..., :3] = np.clip(rgb_ + amount * (rgb_ - bl), 0, 255).astype(np.uint8)
    return out


def warp_spr(spr, sx=1.0, sy=1.0, rot=0.0, shx=0.0):
    """Bien doi sprite BGRA (co gian, xoay do, xo nghieng) quanh tam, giu nen trong suot."""
    if abs(sx - 1) < 1e-3 and abs(sy - 1) < 1e-3 and abs(rot) < 0.05 and abs(shx) < 1e-3:
        return spr
    h, w = spr.shape[:2]
    D = int(math.hypot(w * max(sx, 1), h * max(sy, 1))) + 4
    c, s_ = math.cos(math.radians(rot)), math.sin(math.radians(rot))
    A = np.array([[c * sx, -s_ * sy + shx], [s_ * sx, c * sy]], np.float32)
    off = np.array([D / 2, D / 2], np.float32) - A @ np.array([w / 2, h / 2], np.float32)
    M = np.hstack([A, off[:, None]])
    return cv2.warpAffine(spr, M, (D, D), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0, 0))


_GLOW = {}


def glow_spr(r, col):
    """Quang sang tron mo dan (ve kieu cong mau)."""
    key = (int(r), tuple(col))
    if key not in _GLOW:
        r = int(r)
        n = r * 2 + 1
        yy, xx = np.mgrid[0:n, 0:n].astype(np.float32)
        d = np.sqrt((xx - r) ** 2 + (yy - r) ** 2) / max(r, 1)
        im = np.zeros((n, n, 4), np.uint8)
        im[..., :3] = col
        im[..., 3] = (np.clip(1 - d, 0, 1) ** 2 * 255).astype(np.uint8)
        _GLOW[key] = im
    return _GLOW[key]


def white_spr(spr):
    w = spr.copy()
    w[..., :3] = (spr[..., :3].astype(np.uint16) * 7 // 10 + np.array([60, 70, 85], np.uint16)).clip(0, 255).astype(np.uint8)
    return w


# ----------------------------------------------------------------- cot truyen + ULT rieng tung man
STORY_INTRO = [
    ("GALAXY RUNNER", "Hành trình khôi phục ngân hà"),
    ("", "Trong tương lai, một vụ nổ bí ẩn đã phá hủy Galaxy Core – nguồn năng lượng duy trì sự sống và kết nối các hành tinh."),
    ("", "Bạn vào vai phi công điều khiển phi thuyền Galaxy Runner, bắt đầu hành trình khám phá 4 vùng vũ trụ để tìm kiếm các mảnh năng lượng bị thất lạc."),
    ("BẢN ĐỒ HÀNH TRÌNH", ""),
    ("SỨ MỆNH", "Thu thập đủ 4 mảnh năng lượng, khôi phục Galaxy Core và cứu lấy toàn bộ ngân hà."),
]
STAGE_STORY = [
    "Khám phá trạm nghiên cứu và tìm dữ liệu định vị.",
    "Vượt vành đai thiên thạch, giải mã cổng đá.",
    "Chinh phục hành tinh dung nham và thu thập năng lượng.",
    "Đối mặt với vùng hư vô để tìm mảnh năng lượng cuối cùng.",
]
STAGE_NEW = [
    "Mới: tháp pháo laser, cửa chắn an ninh, khiên năng lượng",
    "Mới: mưa sao băng, tinh thể quặng (bắn vỡ lấy xu)",
    "Mới: sóng dung nham dâng lên, cầu lửa nảy",
    "Mới: vết nứt không gian, cổng warp thưởng năng lượng",
]
BOSS_LINE = [
    "Hệ thống phòng thủ của trạm đã kích hoạt! Coi chừng bom flash...",
    "Gã khổng lồ đá thức giấc giữa vành đai thiên thạch!",
    "Rồng dung nham trồi lên từ lòng hành tinh!",
    "Kẻ canh giữ hư vô đang chờ ngươi...",
]
STORY_END = [
    ("GALAXY CORE ĐÃ HỒI SINH", "Bốn mảnh năng lượng hợp nhất. Ánh sáng trở lại khắp ngân hà."),
    ("CẢM ƠN PHI CÔNG!", "Nhưng tín hiệu lạ vẫn vang lên từ vùng hư vô... Vòng tiếp theo, kẻ thù sẽ mạnh hơn."),
]
ULT_INFO = [
    dict(name="EMP QUÁ TẢI", desc="Sóng điện từ xóa sạch đạn, kẻ địch và bẫy",
         gesture="Hai tay chạm đầu ngón trỏ và ngón cái vào nhau", short="chạm ngón trỏ + ngón cái 2 tay", col=(90, 220, 255)),
    dict(name="MŨI KHOAN ĐỊA CHẤN", desc="Lao tới bất tử, nghiền nát đá thành xu",
         gesture="Hai tay nắm đấm, chụm sát vào nhau", short="2 nắm đấm chụm lại", col=(255, 165, 60)),
    dict(name="PHƯỢNG HOÀNG LỬA", desc="Mưa cầu lửa, bắn lửa xuyên giáp, hồi 1 tim",
         gesture="Hai bàn tay xòe, cổ tay chạm nhau như đôi cánh", short="2 tay xòe, cổ tay chạm nhau", col=(255, 110, 40)),
    dict(name="ĐIỂM KỲ DỊ HƯ VÔ", desc="Hố đen nuốt kẻ địch, đạn và xu rồi phát nổ",
         gesture="Hai tay giơ chữ V", short="2 tay giơ chữ V", col=(220, 120, 255)),
]
CINE_DUR = 1.9
# hoat anh boss theo khung hinh (20 frame/boss, tu bang anh): idle, nap, ban, trung don, no
BA_NAME = {"sentry": "sentry", "maw": "rock", "wyrm": "wyrm", "seer": "void"}
BA_TARGET_H = {"sentry": 124, "maw": 132, "wyrm": 170, "seer": 142}     # chieu cao than (pixel man hinh)
BA_TINT = {"sentry": (0.95, 1.0, 1.22), "maw": (0.8, 0.95, 1.3), "wyrm": (0.8, 1.0, 1.35), "seer": (1.12, 0.78, 1.28)}
BA_IDLE = {"sentry": [0, 1, 2, 3, 4, 3, 2, 1], "maw": [0, 1, 2, 3, 2, 1], "wyrm": [0, 1, 2, 3, 4],
           "seer": [0, 1, 2, 3, 4, 3, 2, 1]}
BA_HIT = {"sentry": [15, 16], "maw": [15, 16, 17], "wyrm": [15, 16], "seer": [15, 16]}
BA_DEAD = {"sentry": [16, 17, 18, 19], "maw": [17, 18, 19], "wyrm": [16, 17, 18, 19], "seer": [16, 17, 18, 19]}
# chieu -> (frame nap, frame ra don, thoi gian nap)
BA_ATK = {
    "burst": ([5, 6, 7, 8, 9], [10, 11, 12], 0.35), "missiles": ([5, 6], [13, 14], 0.4),
    "storm": ([5, 6, 7, 8, 9], [15, 16], 0.4), "spiral": ([8, 9], [10, 11, 12], 0.2),
    "megabeam": ([5, 6, 7, 8, 9], [10, 11, 12], 1.0),
    "boulders": ([4, 5, 6], [7, 8, 9], 0.45), "charge": ([10, 11, 12], [13, 14], 0.5),
    "spikes": ([10, 11], [12], 0.5), "meteors": ([10, 11, 12], [12, 11], 0.6), "rockwall": ([4, 5], [9, 8], 0.4),
    "breath": ([0], [0], 0.6), "pillars": ([0], [0], 0.4),
    "firerain": ([0], [0], 0.4), "dive": ([5], [7], 0.3), "tornado": ([0], [0], 0.3),
    "orbs": ([5, 6], [10, 11, 12], 0.4), "fanbeam": ([5, 6, 7], [13, 14], 0.8), "tendrils": ([5, 6], [8, 9], 0.4),
    "pull": ([5, 6, 7], [7, 6], 0.5), "riftstorm": ([8, 9], [10, 11, 12], 0.3),
}


BOSS_ATK = {   # (chieu thuong, chieu them o phase 2)
    "sentry": (["burst", "missiles", "storm"], ["spiral", "megabeam"]),
    "maw": (["boulders", "charge", "spikes"], ["meteors", "rockwall"]),
    "wyrm": (["breath", "pillars", "firerain"], ["dive", "tornado"]),
    "seer": (["orbs", "fanbeam", "tendrils"], ["pull", "riftstorm"]),
}
ATK_NAME = {"burst": "LOẠT ĐẠN LASER", "missiles": "MƯA TÊN LỬA", "storm": "BÃO SÉT", "spiral": "XOÁY ĐẠN ĐIỆN",
            "megabeam": "PHÁO PLASMA KHỔNG LỒ", "boulders": "NÉM ĐÁ TẢNG", "charge": "HÚC ĐẦU", "spikes": "GAI ĐÁ TRỒI LÊN",
            "meteors": "GỌI MƯA THIÊN THẠCH", "rockwall": "TƯỜNG ĐÁ", "breath": "HƠI THỞ DUNG NHAM",
            "pillars": "CỘT LỬA PHUN TRÀO", "firerain": "MƯA CẦU LỬA", "dive": "BỔ NHÀO RỰC LỬA", "tornado": "LỐC XOÁY LỬA",
            "orbs": "QUẢ CẦU HƯ VÔ", "fanbeam": "TIA HỦY DIỆT", "tendrils": "XÚC TU BÓNG TỐI", "pull": "LỰC HÚT CHÂN KHÔNG",
            "riftstorm": "BÃO VẾT NỨT"}
# quai nho moi man: (trinh sat, tinh nhue, hang nang). w = rong sprite (pixel man hinh), box = hitbox (pixel game)
MOBS = {
    "probe": dict(spr="m_probe", w=38, box=(16, 16), hp=2, move="sine", fire="aim", bk="zap", cd=(1.4, 2.4), bspd=140, en=10, coins=3),
    "sentry": dict(spr="m_sentry", w=56, box=(26, 20), hp=4, move="hover", fire="spread", bk="laser", n=3, cd=(1.8, 2.6), bspd=170, en=14, coins=5),
    "mech": dict(spr="m_mech", w=74, box=(32, 26), hp=9, move="heavy", fire="missile", bk="missile", cd=(2.6, 3.4), bspd=0, en=24, coins=8),
    "mite": dict(spr="m_mite", w=40, box=(18, 16), hp=2, move="walk", ground=True, fire="aim", bk="shard", cd=(1.6, 2.6), bspd=130, en=10, coins=3),
    "raider": dict(spr="m_raider", w=60, box=(28, 22), hp=4, move="plant", ground=True, fire="spread", bk="meteor", n=3, cd=(2.0, 3.0), bspd=120, en=14, coins=5),
    "crusher": dict(spr="m_crusher", w=70, box=(30, 28), hp=9, move="plant", ground=True, fire="lob", bk="boulder", cd=(2.2, 3.0), bspd=0, en=24, coins=8),
    "wisp": dict(spr="m_wisp", w=46, box=(14, 16), hp=1, move="home", fire=None, bk=None, cd=(9, 9), bspd=0, en=8, coins=2),
    "drone": dict(spr="m_drone", w=50, box=(24, 14), hp=3, move="swoop", fire="aim", bk="lava", cd=(1.6, 2.4), bspd=150, en=12, coins=4),
    "bat": dict(spr="m_bat", w=64, box=(30, 14), hp=3, move="swoop", fire="aim", bk="lava", cd=(1.6, 2.4), bspd=150, en=12, coins=4),
    "behemoth": dict(spr="m_behemoth", w=80, box=(32, 28), hp=10, move="heavy", fire="lob", bk="bomb", cd=(2.2, 3.0), bspd=0, en=26, coins=9),
    "eye": dict(spr="m_eye", w=40, box=(18, 18), hp=2, move="sine", fire="spread", bk="pellet", n=3, cd=(1.8, 2.8), bspd=110, en=10, coins=3),
    "phantom": dict(spr="m_phantom", w=58, box=(26, 20), hp=3, move="phase", fire="beam", bk="beam", cd=(9, 9), bspd=220, en=14, coins=5),
    "levi": dict(spr="m_levi", w=86, box=(38, 24), hp=11, move="heavy", fire="hole", bk="hole", cd=(2.4, 3.2), bspd=70, en=28, coins=10),
}
STAGE_MOBS = [("probe", "sentry", "mech"), ("mite", "raider", "crusher"), ("wisp", "drone", "behemoth"), ("eye", "phantom", "levi")]
# dan cua quai: (rong sprite pixel man hinh, ban kinh trung, goc dau dan cua hinh goc (do) hoac None = xoay tron)
PROJ = {"zap": (26, 3, 0), "laser": (28, 3, 0), "shard": (14, 3, None), "meteor": (22, 4, 40), "boulder": (24, 6, None),
        "lava": (24, 3, 0), "bomb": (22, 5, None), "pellet": (18, 3, 0), "beam": (32, 3, 0), "hole": (28, 6, None),
        "fire": (24, 4, 0)}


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
            min_hand_detection_confidence=0.4, min_hand_presence_confidence=0.4,
            min_tracking_confidence=0.4)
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


# ----------------------------------------------------------------- am thanh hieu ung (tu tong hop, khong can file)

def make_track(root, bpm, seed, sr=22050, bars=16, prog=(0, -4, -9, -5)):
    """Nhac nen chiptune tu tong hop: trong + bass + arpeggio + giai dieu. Tra ve mang float32 lap duoc."""
    rnd = np.random.RandomState(seed)
    beat = 60.0 / bpm
    n = int(sr * beat * 4 * bars)
    buf = np.zeros(n + sr, np.float32)
    scale = (0, 2, 3, 5, 7, 8, 10)             # gam thu tu nhien

    def hz(m):
        return 440.0 * 2 ** ((m - 69) / 12.0)

    def add(t0, dur, f, kind, vol, duty=0.5):
        i0 = int(t0 * sr)
        m = int(dur * sr)
        if m <= 0 or i0 >= n:
            return
        t = np.arange(m) / sr
        ph = (f * t) % 1.0
        if kind == "pulse":
            w = np.where(ph < duty, 1.0, -1.0)
        elif kind == "tri":
            w = 4 * np.abs(ph - 0.5) - 1
        else:
            w = np.sin(2 * np.pi * ph)
        env = np.minimum(1.0, t / 0.005) * np.exp(-t * (2.2 / max(dur, 0.05)))
        buf[i0:i0 + m] += (w * env * vol).astype(np.float32)[: len(buf) - i0]

    def drum(t0, kind):
        i0 = int(t0 * sr)
        if i0 >= n:
            return
        if kind == "kick":
            t = np.arange(int(0.18 * sr)) / sr
            w = np.sin(2 * np.pi * np.cumsum(120 * np.exp(-t * 28) + 42) / sr) * np.exp(-t * 14) * 0.9
        elif kind == "snare":
            t = np.arange(int(0.16 * sr)) / sr
            w = (rnd.uniform(-1, 1, t.size) * 0.6 + np.sin(2 * np.pi * 190 * t) * 0.3) * np.exp(-t * 22) * 0.5
        else:
            t = np.arange(int(0.04 * sr)) / sr
            x = rnd.uniform(-1, 1, t.size)
            w = (x - np.concatenate(([0], x[:-1]))) * np.exp(-t * 90) * 0.22
        buf[i0:i0 + len(w)] += w.astype(np.float32)[: len(buf) - i0]

    chords = []
    for b in range(bars):
        off = prog[(b // 2) % len(prog)] if len(prog) else 0
        chords.append(off)
    # giai dieu: chon san 2 mau 2 nhip, lap lai co bien the
    motifs = [[0, 2, 4, 2, 5, 4, 2, 0], [4, 5, 7, 5, 4, 2, 4, 1], [0, 4, 2, 5, 4, 2, 1, 0], [7, 5, 4, 2, 4, 5, 7, 9]]
    for b in range(bars):
        t_bar = b * 4 * beat
        r = root + chords[b]
        # trong
        for q in range(4):
            tq = t_bar + q * beat
            if q in (0, 2):
                drum(tq, "kick")
            else:
                drum(tq, "snare")
            drum(tq, "hat")
            drum(tq + beat / 2, "hat")
        # bass 8
        for e in range(8):
            f = hz(r - 12 + (0 if e % 4 != 3 else 7))
            add(t_bar + e * beat / 2, beat / 2 * 0.9, f, "tri", 0.34)
        # arpeggio 16
        tones = (0, 3, 7, 12) if (chords[b] not in (-4, -9)) else (0, 4, 7, 12)
        for k in range(16):
            add(t_bar + k * beat / 4, beat / 4 * 0.8, hz(r + 12 + tones[k % 4]), "pulse", 0.07, 0.25)
        # giai dieu (tu bar 4)
        if b >= 4 and b % 4 != 3:
            mt = motifs[(b // 4 + b) % len(motifs)]
            for e in range(8):
                d = mt[e]
                m = root + 24 + scale[d % 7] + 12 * (d // 7) + chords[b] * 0
                add(t_bar + e * beat / 2, beat / 2 * 0.85, hz(m), "pulse", 0.11, 0.5)
    out = buf[:n].copy()
    out[: int(0.01 * sr)] *= np.linspace(0, 1, int(0.01 * sr))
    pk = float(np.abs(out).max()) or 1.0
    return (out / pk * 0.9).astype(np.float32)


MUSIC_STAGE = [(57, 108, 11), (50, 118, 12), (52, 128, 13), (49, 138, 14)]   # (nen, bpm, seed) cho 4 man
MUSIC_FILES = ["music"]          # co the dat assets/music/stage1.wav ... stage4.wav hoac music.wav de dung nhac that

class Sfx:
    """Tron nhieu hieu ung cung luc qua sounddevice. pixelfx chi co hinh anh nen am thanh duoc tao bang code."""
    SR = 22050

    def __init__(self):
        self.ok = False
        self.voices = []
        self.music, self.mpos, self.mvol, self.mmute = None, 0, 0.0, False
        self.tracks = {}
        self.last = {}
        self.lock = threading.Lock()
        try:
            import sounddevice as sd
            self.bank = self._make()
            self.stream = sd.OutputStream(samplerate=self.SR, channels=1, dtype="float32", callback=self._cb, blocksize=512)
            self.stream.start()
            self.ok = True
        except Exception as e:
            print("Khong bat duoc am thanh hieu ung (can: pip install sounddevice):", e)

    def _make(self):
        sr = self.SR
        rnd = np.random.RandomState(7)

        def T(d):
            return np.arange(int(sr * d)) / sr

        def env(t, a=0.004, k=8.0):
            return np.minimum(1.0, t / a) * np.exp(-t * k)

        b = {}
        t = T(0.09)
        b["shoot"] = np.sin(2 * math.pi * (1500 * np.exp(-t * 28)) * t) * env(t, 0.002, 30) * 0.35
        t = T(0.55)
        n = rnd.uniform(-1, 1, t.size)
        k = np.ones(40) / 40
        b["boom"] = (np.convolve(n, k, "same") * 2.2 + np.sin(2 * math.pi * 70 * np.exp(-t * 3) * t) * 1.2) * env(t, 0.003, 6) * 0.5
        t = T(0.2)
        b["pop"] = (np.convolve(rnd.uniform(-1, 1, t.size), np.ones(12) / 12, "same") * 2.0) * env(t, 0.002, 18) * 0.45
        t = T(0.2)
        b["coin"] = (np.sin(2 * math.pi * 1175 * t) * (t < 0.07) + np.sin(2 * math.pi * 1568 * t) * (t >= 0.07)) * env(t, 0.003, 9) * 0.3
        t = T(0.12)
        b["hit"] = np.sin(2 * math.pi * 300 * np.exp(-t * 12) * t) * env(t, 0.002, 25) * 0.4 + rnd.uniform(-1, 1, t.size) * env(t, 0.001, 40) * 0.15
        t = T(0.5)
        b["hurt"] = (np.sin(2 * math.pi * (260 - 160 * t / 0.5) * t) * np.sign(np.sin(2 * math.pi * 24 * t)) * 0.5
                     + np.sin(2 * math.pi * 90 * t)) * env(t, 0.003, 4.5) * 0.55
        # ULT / EMP: nap nang (quet len) -> cu dam tram -> song xung kich quet xuong -> duoi vang kim loai
        t = T(1.6)
        hit_t = 0.22
        ch = (t < hit_t)
        f_ch = 180 + 1500 * (t / hit_t) ** 2
        phase = 2 * math.pi * np.cumsum(f_ch) / sr
        charge = np.sin(phase) * ch * (t / hit_t) ** 1.5 * 0.45
        u = np.clip(t - hit_t, 0, None)
        on = (t >= hit_t)
        f_sub = 38 + 95 * np.exp(-u * 7)
        sub = np.sin(2 * math.pi * np.cumsum(f_sub) / sr) * on * np.exp(-u * 2.6) * 1.0
        nz = rnd.uniform(-1, 1, t.size)
        lp = np.convolve(nz, np.ones(24) / 24, "same")
        crack = (nz * 0.5 + lp * 1.5) * on * np.exp(-u * 11) * 0.9
        f_sw = 2600 * np.exp(-u * 3.2) + 120
        sweep = np.sin(2 * math.pi * np.cumsum(f_sw) / sr) * on * np.exp(-u * 3.4) * 0.45
        ring = sum(np.sin(2 * math.pi * f * u) * np.exp(-u * d) for f, d in ((440, 4.0), (667, 5.0), (1109, 6.5), (1750, 8.0))) * on * 0.14
        emp = np.tanh((charge + sub + crack + sweep + ring) * 1.6) * 0.85
        b["emp"] = emp * np.minimum(1.0, (t.size / sr - t) / 0.12)
        t = T(0.6)
        b["slam"] = (np.sin(2 * math.pi * 55 * np.exp(-t * 2) * t) * 1.4 + np.convolve(rnd.uniform(-1, 1, t.size), np.ones(30) / 30, "same") * 2) * env(t, 0.003, 5) * 0.55
        t = T(0.45)
        b["power"] = (np.sin(2 * math.pi * (500 + 900 * t / 0.45) * t) * 0.5 + np.sin(2 * math.pi * (750 + 1350 * t / 0.45) * t) * 0.3) * env(t, 0.01, 4) * 0.4
        t = T(0.7)   # ULT day: 4 not len cao dan + tieng ngan
        seg = np.zeros(t.size)
        for i, f in enumerate((523, 659, 784, 1047)):
            m = (t >= i * 0.1)
            tt = np.where(m, t - i * 0.1, 0)
            seg += np.sin(2 * math.pi * f * tt) * m * np.exp(-tt * 5) * np.minimum(1, tt / 0.004) * 0.35
        seg += np.sin(2 * math.pi * 2093 * t) * (t > 0.4) * np.exp(-(t - 0.4) * 6) * 0.2
        b["ready"] = seg
        b = {k: np.clip(v, -1, 1).astype("float32") for k, v in b.items()}
        # neu co file WAV that (assets/sfx/<ten>.wav, vd tu pixelfx.io CC0) thi dung thay ban tong hop
        for key, files in SFX_FILES.items():
            for fn in files:
                p = os.path.join(HERE, "assets", "sfx", fn + ".wav")
                if os.path.exists(p):
                    try:
                        with wave.open(p, "rb") as w:
                            raw = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16).astype("float32") / 32768
                            if w.getnchannels() > 1:
                                raw = raw.reshape(-1, w.getnchannels()).mean(1)
                            src = w.getframerate()
                        n = int(len(raw) * sr / src)
                        b[key] = (np.interp(np.linspace(0, len(raw) - 1, n), np.arange(len(raw)), raw) * 0.8).astype("float32")
                        break
                    except Exception as e:
                        print("Loi doc", p, e)
        return b

    def _cb(self, out, frames, ti, status):
        out[:] = 0
        with self.lock:
            keep = []
            for v in self.voices:
                a, p = v
                seg = a[p:p + frames]
                out[:len(seg), 0] += seg
                if p + frames < len(a):
                    keep.append((a, p + frames))
            self.voices = keep[-14:]
            m = self.music
            if m is not None and not self.mmute:
                p = self.mpos
                need = frames
                o = 0
                while need > 0:
                    seg = m[p:p + need]
                    out[o:o + len(seg), 0] += seg * self.mvol
                    o += len(seg)
                    need -= len(seg)
                    p = (p + len(seg)) % len(m)
                self.mpos = p
        np.clip(out, -1, 1, out=out)

    def set_music(self, stage):
        """Doi nhac nen theo man (0..3). Tao nhac lan dau hoi mat ~1 giay; dung file assets/music/stageN.wav neu co."""
        if not self.ok:
            return
        key = stage % 4
        if key not in self.tracks:
            arr = None
            for fn in (f"stage{key + 1}", "music"):
                p = os.path.join(HERE, "assets", "music", fn + ".wav")
                if os.path.exists(p):
                    try:
                        with wave.open(p, "rb") as w:
                            raw = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16).astype("float32") / 32768
                            if w.getnchannels() > 1:
                                raw = raw.reshape(-1, w.getnchannels()).mean(1)
                            src = w.getframerate()
                        n = int(len(raw) * self.SR / src)
                        arr = np.interp(np.linspace(0, len(raw) - 1, n), np.arange(len(raw)), raw).astype("float32")
                        break
                    except Exception as e:
                        print("Loi doc nhac", p, e)
            if arr is None:
                root, bpm, seed = MUSIC_STAGE[key]
                arr = make_track(root, bpm, seed, self.SR)
            self.tracks[key] = arr
        with self.lock:
            self.music, self.mpos, self.mvol = self.tracks[key], 0, 0.22

    def toggle_music(self):
        self.mmute = not self.mmute

    def play(self, name, vol=1.0, gap=0.0):
        if not self.ok or name not in self.bank:
            return
        now = time.time()
        if now - self.last.get(name, 0) < gap:
            return
        self.last[name] = now
        with self.lock:
            self.voices.append((self.bank[name] * vol, 0))


SFX_FILES = {"shoot": ["shoot-retro", "laser", "pew"], "boom": ["explosion", "explosion-retro"], "pop": ["explosion-small"],
             "coin": ["coin-custom", "coin-soft", "coin"], "hit": ["hit", "enemy-hit"], "hurt": ["hurt"], 
             "slam": ["rock-crumble", "debris"], "power": ["powerup", "heal", "heart"],
             "fuse": ["bomb-fuse"], "ready": ["level-up", "powerup-retro", "extra-life"]}
SFX = None
FX_SOUND = {"muzzle": ("shoot", 0.07), "explosion": ("boom", 0.05), "collect": ("coin", 0.05), "hitspark": ("hit", 0.06),
            "emp": ("emp", 0.3), "slam": ("slam", 0.2), "zap": ("pop", 0.1), "heart": ("power", 0.2), "star": ("power", 0.2)}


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


def fingers_up(H):
    """[tro, giua, nhan, ut] co duoi khong (dau ngon xa co tay hon khop giua)."""
    w = H[0]
    return [dist(H[t], w) > dist(H[p], w) * 1.12 for t, p in ((8, 6), (12, 10), (16, 14), (20, 18))]


def classify_two_hands(L, R):
    """Cu chi ULT hai tay: 0 cham ngon tro+cai, 1 hai nam dam chum, 2 hai tay xoe co tay cham, 3 hai tay chu V."""
    size = (dist(L[0], L[9]) + dist(R[0], R[9])) / 2 + 1e-6
    fl, fr = fingers_up(L), fingers_up(R)
    if dist(L[8], R[8]) < 0.9 * size and dist(L[4], R[4]) < 0.9 * size:
        return 0
    if fl == [True, True, False, False] and fr == [True, True, False, False]:
        return 3
    if all(fl) and all(fr) and dist(L[0], R[0]) < 1.4 * size:
        return 2
    if not any(fl) and not any(fr) and dist(L[9], R[9]) < 2.2 * size:
        return 1
    return -1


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
        self.sign, self.sign_prev, self.sign_t = -1, -1, 0.0      # cu chi ULT: 0 kim cuong, 1 nam dam, 2 canh, 3 chu V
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
            y = float(L[8][1])   # dau ngon tro trai
            if self.center is None or self.l_gap > 0.7:
                self.center = y
            self.l_gap = 0.0
            raw = 0.5 + (y - self.center) / CTRL_RANGE
            if raw > 1:
                self.center, raw = y - CTRL_RANGE / 2, 1.0
            elif raw < 0:
                self.center, raw = y + CTRL_RANGE / 2, 0.0
            self.ly += (raw - self.ly) * 0.8
            self.l_px = (int(L[8][0] * CAM_W), int(L[8][1] * CAM_H))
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
        self.sign = -1
        if L is not None and R is not None:
            self.sign = classify_two_hands(L, R)
        self.ult_sign = self.sign >= 0
        if self.sign >= 0 and self.sign == self.sign_prev:
            self.sign_t += dt
        else:
            self.sign_t = 0.0 if self.sign_t >= 0 else min(0.0, self.sign_t + dt)
        self.sign_prev = self.sign
        self.ult_t = max(0.0, self.sign_t)
        if self.sign >= 0 and self.sign_t > 0.3:
            out["ult"] = True
            out["ult_sign"] = self.sign
            self.sign_t = -0.8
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

    def frame(self, i, scale=1.0, flip=False, vflip=False):
        key = (i, scale, flip, vflip)
        f = self.cache.get(key)
        if f is None:
            f = self.frames[i]
            if flip:
                f = cv2.flip(f, 1)
            if vflip:
                f = cv2.flip(f, 0)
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
             "blast", "poof", "emp", "warpin", "warpout", "portal", "thrust", "warn", "slam",
             "strike", "charge", "chain", "spike", "quake", "dirt", "breath", "pillar", "tornado", "fring", "bholefx",
             "tendril", "darkboom", "voidorb", "implode", "bigblast", "rune", "lball")
ADD_FX = {"explosion", "emp", "hitflash", "hitspark", "collect", "zap", "warpin", "warpout", "portal", "muzzle",
          "thrust", "warn", "electrified", "bolt", "ebolt", "disc", "strike", "charge", "chain", "lball", "breath",
          "pillar", "tornado", "fring", "implode", "rune"}


class FxPlayer:
    def __init__(self):
        self.sheets = {}
        for name in NEEDED_FX:
            self.sheets[name] = Sheet(name)
        self.live = []

    def spawn(self, name, x, y, scale=1.0, flip=False, loop=False, dur=None, speed=1.0, vx=0.0, vy=0.0, vflip=False, anchor="c"):
        if SFX is not None and name in FX_SOUND:
            snd, gap = FX_SOUND[name]
            if name == "explosion" and scale < 0.4:
                snd = "pop"
            SFX.play(snd, min(1.0, 0.6 + scale * 0.4), gap)
        if name in self.sheets:
            self.live.append(dict(name=name, x=x, y=y, t=0.0, scale=scale, flip=flip, loop=loop, dur=dur,
                                  speed=speed, vx=vx, vy=vy, vflip=vflip, anchor=anchor))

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
            spr = sh.frame(i, e["scale"], e["flip"], e.get("vflip", False))
            yy = e["y"] - spr.shape[0] / 2
            if e.get("anchor") == "b":                 # neo day hinh (cot lua, gai dat moc tu san)
                yy = e["y"] - spr.shape[0]
            elif e.get("anchor") == "t":               # neo dinh hinh (moc tu tran xuong)
                yy = e["y"]
            blit(f, spr, e["x"] - spr.shape[1] / 2, yy, e["name"] in ADD_FX)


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
    dict(name="ASTEROID-4", boss="ROCK BEHEMOTH", sky=((18, 8, 30), (80, 46, 84)), planet=(230, 140, 90), wall=(66, 48, 52),
         wall2=(88, 64, 66), light=(255, 170, 90), metal=(78, 58, 60), stripe=(230, 130, 40), accent=(255, 150, 60),
         kind="rock"),
    dict(name="MAGMA-9", boss="PYROCLASTIC WYRM", sky=((30, 4, 6), (140, 34, 16)), planet=(255, 120, 40), wall=(52, 20, 22),
         wall2=(76, 30, 28), light=(255, 140, 40), metal=(62, 28, 28), stripe=(255, 110, 30), accent=(255, 110, 30),
         kind="lava"),
    dict(name="VOID-0", boss="OBLIVION SINGULARITY", sky=((4, 2, 20), (40, 20, 100)), planet=(180, 110, 255), wall=(30, 20, 66),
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



BG_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "assets", "bg")
BG_FILES = {"lava": ["01_chuong3_magma9_scene1_volcanic_surface.jpg", "02_chuong3_magma9_scene2_lava_falls_rivers.jpg",
                     "03_chuong3_magma9_scene3_core_caldera_ruins.jpg"],
            "void": ["04_chuong4_void0_scene1_singularity_core.jpg", "05_chuong4_void0_scene2_cosmic_rift.jpg",
                     "06_chuong4_void0_scene3_void_monolith_ruins.jpg"]}


def _wrap_take(a, off, w):
    W = a.shape[1]
    off %= W
    if off + w <= W:
        return a[:, off:off + w]
    return np.concatenate([a[:, off:], a[:, :off + w - W]], axis=1)


def build_panorama(kind):
    """Ghep 3 canh nen thanh 1 dai tuan hoan do phan giai man hinh (VH), noi mem giua cac canh."""
    ims = []
    for fn in BG_FILES[kind]:
        im = cv2.imread(os.path.join(BG_DIR, fn))
        if im is None:
            return None
        h = 400
        w = int(im.shape[1] * h / im.shape[0])
        im = cv2.resize(im, (w, h), interpolation=cv2.INTER_AREA)
        y0 = 40 if kind == "lava" else 50
        ims.append(im[y0:y0 + VH].astype(np.float32))
    B = 90
    out = ims[0]
    for im in ims[1:] + [ims[0][:, :B]]:
        ramp = np.linspace(0, 1, B, dtype=np.float32)[None, :, None]
        mix = out[:, -B:] * (1 - ramp) + im[:, :B] * ramp
        out = np.concatenate([out[:, :-B], mix, im[:, B:]], axis=1)
    out = out[:, B:]                                                       # cuoi da noi vao dau -> tuan hoan
    dim = 0.66 if kind == "lava" else 0.78
    out = out * dim
    return np.clip(out, 0, 255).astype(np.uint8)




def build_rock_lava_floor(W):
    """San map 3: nen da bazan liền mạch (khong dung nham), co vach da, khe nut, soi da nho (BGRA, tuan hoan ngang)."""
    rnd = random.Random(33)
    nr = np.random.RandomState(33)
    fy = FLOOR_Y * S - 2
    H = VH - fy + 8
    top0 = fy - 6                                   # dinh cao nhat cua mo da
    HH = VH - top0

    def noise(cell, amp):                           # nhieu tuan hoan ngang
        w_, h_ = max(2, W // cell), max(2, HH // cell + 1)
        a_ = nr.rand(h_, w_).astype(np.float32)
        a3 = np.tile(a_, (1, 3))
        a3 = cv2.resize(a3, (W * 3, HH), interpolation=cv2.INTER_CUBIC)
        return (a3[:, W:2 * W] - 0.5) * amp

    tex = noise(48, 1.0) + noise(20, 0.8) + noise(9, 0.7) + noise(4, 0.5)
    base = np.zeros((HH, W, 3), np.float32)
    base[:] = (60, 62, 82)                          # bazan nau do toi (BGR)
    # --- khoi da: cac hang phien da gap ghenh
    rows = [0]
    while rows[-1] < HH:
        rows.append(rows[-1] + rnd.randint(15, 21))
    blk = np.zeros((HH, W), np.float32)
    edge = np.zeros((HH, W), np.float32)
    hl = np.zeros((HH, W), np.float32)
    for ri in range(len(rows) - 1):
        y0, y1 = rows[ri] + (0 if ri == 0 else rnd.randint(-2, 2)), rows[ri + 1]
        x = rnd.randint(0, 40)
        xs = [x]
        while xs[-1] < W + 40:
            xs.append(xs[-1] + rnd.randint(46, 120))
        xs[0] -= 60
        for xi in range(len(xs) - 1):
            xa, xb = xs[xi], xs[xi + 1]
            j = lambda: rnd.randint(-3, 3)
            poly = np.array([(xa + j(), y0 + j()), (xb + j(), y0 + j()), (xb + j(), y1 + j()), (xa + j(), y1 + j())], np.int32)
            val = rnd.uniform(-14, 12)
            for ox in (-W, 0, W):
                pp = poly + np.array([ox, 0], np.int32)
                cv2.fillPoly(blk, [pp], val, cv2.LINE_AA)
                cv2.polylines(edge, [pp], True, 1.0, 1, cv2.LINE_AA)
                # mep sang phia tren-trai, toi phia duoi-phai
                cv2.line(hl, tuple(pp[0]), tuple(pp[1]), 1.0, 1, cv2.LINE_AA)
                cv2.line(hl, tuple(pp[0]), tuple(pp[3]), 0.6, 1, cv2.LINE_AA)
                cv2.line(hl, tuple(pp[3]), tuple(pp[2]), -1.0, 1, cv2.LINE_AA)
                cv2.line(hl, tuple(pp[1]), tuple(pp[2]), -0.6, 1, cv2.LINE_AA)
    col = base + (tex * 17 + blk)[..., None] * np.array([1.0, 1.0, 1.05], np.float32)
    col += hl[..., None] * 14
    col *= (1 - 0.55 * edge[..., None])             # khe gia giua cac phien
    # --- vet nut mong
    cr = np.zeros((HH, W), np.uint8)
    for _ in range(W // 55):
        px, py = rnd.randint(0, W - 1), rnd.randint(6, HH - 6)
        pts = [(px, py)]
        for k in range(rnd.randint(3, 6)):
            pts.append((pts[-1][0] + rnd.randint(-7, 7), pts[-1][1] + rnd.randint(-4, 5)))
        cv2.polylines(cr, [np.array(pts, np.int32)], False, 255, 1, cv2.LINE_AA)
    col *= (1 - 0.5 * (cr.astype(np.float32) / 255.0))[..., None]
    # --- toi dan xuong duoi + toi nhe o hai ben khoi
    yy = np.linspace(0, 1, HH, dtype=np.float32)[:, None]
    col *= (1.05 - 0.45 * yy ** 1.3)[..., None]
    # --- bien dang mo da (gap ghenh, tron)
    rh = noise(30, 1.0)[0] * 6 + noise(11, 1.0)[0] * 4 + noise(5, 1.0)[0] * 2
    mask = np.zeros((HH, W), np.uint8)
    topline = (fy - top0 + 2 + rh).astype(np.float32)
    ys = np.arange(HH, dtype=np.float32)[:, None]
    m = np.clip((ys - topline[None, :]) * 1.0 + 0.5, 0, 1)         # antialias 1px
    # --- vien sang tren cung + bong
    d = ys - topline[None, :]
    rim = np.clip(1 - np.abs(d - 1.2) / 2.2, 0, 1)
    col += rim[..., None] * 38
    col *= np.where(d > 2.5, np.clip(0.75 + 0.25 * np.clip((d - 2.5) / 6, 0, 1), 0, 1), 1.0)[..., None]
    out = np.zeros((HH, W, 4), np.uint8)
    out[..., :3] = np.clip(col, 0, 255).astype(np.uint8)
    out[..., 3] = (m * 255).astype(np.uint8)
    # --- soi da nho nam tren mat san
    for _ in range(W // 40):
        cx = rnd.randint(0, W - 1)
        cy = int(topline[cx]) + rnd.randint(0, 2)
        rw, rh2 = rnd.randint(3, 8), rnd.randint(2, 5)
        peb = np.zeros((HH, W, 4), np.uint8)
        c0 = rnd.randint(52, 72)
        for ox in (-W, 0, W):
            cv2.ellipse(peb, (cx + ox, cy - rh2 + 2), (rw, rh2), 0, 180, 360, (c0, c0 + 2, c0 + 14, 255), -1, cv2.LINE_AA)
            cv2.ellipse(peb, (cx + ox - 1, cy - rh2 + 1), (max(1, rw - 2), max(1, rh2 - 2)), 0, 190, 300, (c0 + 38, c0 + 40, c0 + 52, 255), 1, cv2.LINE_AA)
        a_ = peb[..., 3:4].astype(np.float32) / 255
        out[..., :3] = (out[..., :3] * (1 - a_) + peb[..., :3] * a_).astype(np.uint8)
        out[..., 3] = np.maximum(out[..., 3], peb[..., 3])
    img = np.zeros((VH, W, 4), np.uint8)
    img[top0:VH] = out[:VH - top0]
    return img

def build_lava_floor(W, period=240, gap=46):
    """San map 3: cac be da/kim loai co soc vang den, khe giua la dung nham phat sang (BGRA, tuan hoan)."""
    img = np.zeros((VH, W, 4), np.uint8)
    fy = FLOOR_Y * S - 4
    rnd = random.Random(5)
    # --- ho dung nham phia duoi (thay o khe)
    for y in range(fy, VH):
        k = (y - fy) / max(1, VH - fy)
        img[y, :, :3] = (int(20 + 40 * (1 - k)), int(90 + 110 * (1 - k)), 255)
        img[y, :, 3] = 255
    for x in range(0, W, 6):                                               # gon song sang
        yy = fy + 8 + int(2 * math.sin(x * 0.09))
        cv2.line(img, (x, yy), (x + 4, yy), (150, 235, 255, 255), 1)
    for i in range(W // period):
        x0 = i * period + gap // 2
        x1 = x0 + period - gap
        # quang sang dung nham hat len thanh be
        for d in range(10):
            a_ = (10 - d) / 10
            for xe in (x0 - 1 - d, x1 + 1 + d):
                pass
        top = fy - 2
        # mat tren (kim loai sang)
        cv2.rectangle(img, (x0, top), (x1, top + 5), (128, 124, 126, 255), -1)
        cv2.line(img, (x0, top), (x1, top), (190, 188, 190, 255), 1)
        # dai soc vang den
        band0, band1 = top + 5, top + 12
        cv2.rectangle(img, (x0, band0), (x1, band1), (20, 18, 20, 255), -1)
        for xs_ in range(x0 - 12, x1 + 12, 12):
            pts = np.array([(xs_, band1), (xs_ + 6, band1), (xs_ + 13, band0), (xs_ + 7, band0)], np.int32)
            cv2.fillPoly(img, [pts], (30, 190, 245, 255), cv2.LINE_AA)
        img[band0:band1 + 1, :x0, :] = img[band0:band1 + 1, :x0, :] if x0 > 0 else img[band0:band1 + 1, :x0, :]
        # mat truoc (da toi, ghep tam)
        cv2.rectangle(img, (x0, band1 + 1), (x1, VH), (70, 66, 72, 255), -1)
        for xp in range(x0 + 40, x1 - 10, 50):
            cv2.line(img, (xp, band1 + 2), (xp, VH), (46, 42, 48, 255), 2)
        cv2.line(img, (x0, band1 + 1), (x1, band1 + 1), (100, 96, 104, 255), 1)
        # nep hai dau + bu long
        for xb in (x0, x1 - 14):
            cv2.rectangle(img, (xb, top - 2), (xb + 14, VH), (54, 50, 56, 255), -1)
            cv2.rectangle(img, (xb, top - 2), (xb + 14, VH), (30, 26, 30, 255), 1)
            for yb in (top + 4, top + 18):
                cv2.circle(img, (xb + 7, yb), 2, (150, 146, 150, 255), -1, cv2.LINE_AA)
        # anh do dung nham hat len canh be
        for d in range(14):
            k = (14 - d) / 14 * 0.55
            for xe in (x0 + d, x1 - d):
                col = img[band1 + 1:, xe, :3].astype(np.float32)
                img[band1 + 1:, xe, :3] = (col * (1 - k) + np.array([40, 120, 255]) * k).astype(np.uint8)
        # vet nut + bui
        for _ in range(4):
            cx = rnd.randint(x0 + 20, x1 - 20)
            pts = [(cx, band1 + 3)]
            for j in range(3):
                pts.append((pts[-1][0] + rnd.randint(-5, 5), pts[-1][1] + rnd.randint(3, 6)))
            cv2.polylines(img, [np.array(pts, np.int32)], False, (40, 36, 42, 255), 1, cv2.LINE_AA)
    # quang sang bay len tu khe dung nham (ban trong suot de nen van thay)
    for i in range(W // period):
        gx = i * period
        for y in range(fy - 34, fy + 2):
            k = (y - (fy - 34)) / 36.0
            a_ = int(170 * k ** 2)
            for x in range(gx - gap // 2 - 6, gx + gap // 2 + 6):
                xx = x % W
                if img[y, xx, 3] == 0:
                    dx_ = abs(x - gx) / (gap / 2 + 6)
                    aa = int(a_ * max(0.0, 1 - dx_ ** 2))
                    img[y, xx] = (40, 150, 255, aa)
        for j in range(3):                                                  # bong bong dung nham
            bx, by = gx + rnd.randint(-14, 14), fy + rnd.randint(6, 14)
            cv2.circle(img, (bx % W, by), rnd.randint(2, 4), (90, 210, 255, 255), 1, cv2.LINE_AA)
    # tia dung nham ban len o khe
    for i in range(W // period):
        gx = i * period
        for j in range(5):
            x = gx + rnd.randint(-12, 12)
            y = fy + rnd.randint(-6, 4)
            cv2.circle(img, (x, y), rnd.randint(1, 3), (120, 220, 255, 255), -1, cv2.LINE_AA)
    return img

def build_shell(kind, W):
    """Tran + san do phan giai cao (BGRA, tuan hoan) theo chu de map: da bazan nut dung nham / san da co hu vo."""
    rnd = random.Random(7 if kind == "lava" else 11)
    img = np.zeros((VH, W, 4), np.uint8)
    cy, fy = CEIL_Y * S, FLOOR_Y * S
    if kind == "lava":
        base, hi_, lo_ = (34, 34, 44), (60, 62, 78), (20, 18, 24)
        glow = (40, 120, 255)
    else:
        base, hi_, lo_ = (70, 50, 58), (110, 82, 96), (38, 26, 34)
        glow = (255, 120, 210)
    # bien rang cua (thach nhu tran / mo da san)
    top = [cy + 2]
    bot = [fy - 2]
    xs = list(range(0, W + 12, 12))
    for x in xs[1:]:
        top.append(cy + (rnd.choice((0, 2, 4, 9, 14)) if kind == "lava" else rnd.choice((0, 2, 3, 6))))
        bot.append(fy - (rnd.choice((0, 2, 4, 6)) if kind == "lava" else rnd.choice((0, 1, 2))))
    top[-1], bot[-1] = top[0], bot[0]
    ptop = [(0, 0)] + [(x, y) for x, y in zip(xs, top)] + [(W, 0)]
    pbot = [(0, VH)] + [(x, y) for x, y in zip(xs, bot)] + [(W, VH)]
    for poly in (ptop, pbot):
        cv2.fillPoly(img, [np.array(poly, np.int32)], (*base, 255), cv2.LINE_AA)
        cv2.polylines(img, [np.array(poly[1:-1], np.int32)], False, (*lo_, 255), 3, cv2.LINE_AA)
    a = img[..., 3] > 0
    # vat lieu: mang sang toi ngau nhien
    for _ in range(W // 6):
        x, y = rnd.randrange(W), rnd.choice((rnd.randrange(0, cy + 10), rnd.randrange(fy - 6, VH)))
        r = rnd.randint(4, 12)
        c = hi_ if rnd.random() < 0.5 else lo_
        pts = np.array([(x + math.cos(t_) * r * rnd.uniform(0.6, 1.2), y + math.sin(t_) * r * rnd.uniform(0.6, 1.2))
                        for t_ in np.linspace(0, 2 * math.pi, 6, endpoint=False)], np.int32)
        tmp = img.copy()
        cv2.fillPoly(tmp, [pts], (*c, 255), cv2.LINE_AA)
        img[a] = tmp[a]
    if kind == "lava":
        for _ in range(W // 40):                                           # khe nut dung nham
            x, y = rnd.randrange(W), rnd.choice((rnd.randrange(4, cy - 2), rnd.randrange(fy + 4, VH - 16)))
            pts = [(x, y)]
            for i in range(rnd.randint(3, 6)):
                x += rnd.randint(4, 12)
                y += rnd.randint(-5, 5)
                pts.append((x, y))
            tmp = img.copy()
            cv2.polylines(tmp, [np.array(pts, np.int32)], False, (*glow, 255), 2, cv2.LINE_AA)
            cv2.polylines(tmp, [np.array(pts, np.int32)], False, (120, 220, 255, 255), 1, cv2.LINE_AA)
            img[a] = tmp[a]
        img[VH - 12:, :, :3] = (30, 110, 250)                                # dong dung nham duoi day
        for x in range(0, W, 10):
            cv2.line(img, (x, VH - 12 + (x * 7) % 5), (x + 6, VH - 12 + (x * 7) % 5), (120, 220, 255, 255), 1)
    else:
        for x in range(0, W, 48):                                          # ranh gach san + cot ngan
            cv2.line(img, (x, fy + 6), (x, VH), (*lo_, 255), 2)
        cv2.line(img, (0, fy + 10), (W, fy + 10), (*lo_, 255), 1)
        for x in range(24, W, 96):                                         # ky tu run phat sang
            cx = x + rnd.randint(-6, 6)
            yy = fy + 20
            for (dx1, dy1, dx2, dy2) in ((0, -6, 0, 6), (-4, -2, 4, 2), (-4, 3, 0, 6)):
                cv2.line(img, (cx + dx1, yy + dy1), (cx + dx2, yy + dy2), (*glow, 255), 2, cv2.LINE_AA)
        for x in range(40, W, 140):                                        # tinh the tim treo tran
            L = rnd.randint(10, 20)
            pts = np.array([(x - 4, cy), (x + 4, cy), (x + 1, cy + L), (x - 1, cy + L)], np.int32)
            cv2.fillPoly(img, [pts], (230, 120, 200, 255), cv2.LINE_AA)
            cv2.line(img, (x - 1, cy + 1), (x - 1, cy + L - 2), (255, 210, 250, 255), 1, cv2.LINE_AA)
    # vien sang mat trong
    edge = (*glow, 255)
    cv2.polylines(img, [np.array([(x, y + 1) for x, y in zip(xs, top)], np.int32)], False,
                  tuple(int(v * 0.7) for v in edge[:3]) + (255,), 1, cv2.LINE_AA)
    cv2.polylines(img, [np.array([(x, y - 1) for x, y in zip(xs, bot)], np.int32)], False,
                  tuple(int(v * 0.8) for v in edge[:3]) + (255,), 1, cv2.LINE_AA)
    return img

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
        # --- map 3/4: nen tranh ve + tran/san moi (ve o do phan giai man hinh)
        self.pano = None
        if st["kind"] in ("lava", "void"):
            pano = build_panorama(st["kind"])
            if pano is not None:
                self.pano = pano
                self.pano_lo = cv2.resize(pano, (pano.shape[1] // S, GH), interpolation=cv2.INTER_AREA)
                if st["kind"] == "lava":
                    self.shell = build_rock_lava_floor(TW * S)             # chi co san: da bazan, khong dung nham
                else:
                    self.shell = build_shell(st["kind"], TW * S)
                    self.shell[..., 3] = 0                                 # map 4: khong vien
                sh_lo = cv2.resize(self.shell, (TW, GH), interpolation=cv2.INTER_AREA)
                self.shell_lo = sh_lo[..., :3]
                self.shell_lo_m = sh_lo[..., 3] > 128
                self.hi_frame = None

    @staticmethod
    def take(a, off):
        off %= TW
        if off + GW <= TW:
            return a[:, off:off + GW]
        return np.concatenate([a[:, off:], a[:, :off + GW - TW]], axis=1)

    def draw(self, scroll):
        if self.pano is not None:
            ps = int(scroll * 0.12)
            f = _wrap_take(self.pano_lo, ps, GW).copy()
            n = self.take(self.shell_lo, int(scroll))
            nm = self.take(self.shell_lo_m.astype(np.uint8), int(scroll)) > 0
            f[nm] = n[nm]
            hb = _wrap_take(self.pano, ps * S, VW).copy()
            sh = _wrap_take(self.shell, int(scroll) * S, VW)
            a = sh[..., 3:4].astype(np.uint16)
            hb[:] = ((hb.astype(np.uint16) * (255 - a) + sh[..., :3].astype(np.uint16) * a) // 255).astype(np.uint8)
            self.hi_frame = hb
            return f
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
    0: [("zap", 0.22), ("missile", 0.14), ("laser", 0.09), ("turret", 0.15), ("shutter", 0.11), ("enemy", 0.18), ("coins", 0.11)],
    1: [("rockfield", 0.18), ("meteor", 0.09), ("shower", 0.11), ("ore", 0.12), ("gate", 0.14), ("enemy", 0.20), ("coins", 0.16)],
    2: [("geyser", 0.22), ("surge", 0.10), ("fireball", 0.15), ("missile", 0.06), ("laser", 0.05), ("enemy", 0.25), ("coins", 0.17)],
    3: [("bhole", 0.15), ("pulsar", 0.18), ("rift", 0.15), ("warp", 0.10), ("laser", 0.05), ("enemy", 0.23), ("coins", 0.14)],
}
COIN_SHAPES = {
    "heart": ["..X.X..", ".XXXXX.", ".XXXXX.", "..XXX..", "...X..."],
    "arrow": ["...X....", "....X...", "XXXXXXX.", "....X...", "...X...."],
    "wave": None,
    "block": ["XXXX", "XXXX", "XXXX"],
}



def make_shutter_art(W=32, H=None):
    """Cot kim loai do phan giai cao cho chuong ngai 'cua truot' man 1: than tru + nap phat sang + ong dan nang luong."""
    H = H or VH
    x = np.linspace(-1, 1, W)
    shade = 0.45 + 0.55 * np.clip(1 - (x + 0.35) ** 2, 0, 1)             # do cong hinh tru, sang lech trai
    base = np.array([150, 128, 112], np.float32)                           # BGR xam xanh
    tex = np.zeros((H, W, 4), np.uint8)
    col = (base[None, None, :] * shade[None, :, None]).repeat(H, 0)
    for y0 in range(0, H, 26):                                             # cac tam ghep
        col[y0:y0 + 2] *= 0.45
        col[y0 + 2:y0 + 3] *= 1.25
        for rx in (5, W - 6):
            cv2.circle(col, (rx, y0 + 7), 2, (200, 190, 180), -1, cv2.LINE_AA)
            cv2.circle(col, (rx + 1, y0 + 8), 1, (60, 50, 45), -1, cv2.LINE_AA)
    col[:, W // 2 - 3:W // 2 + 3] = col[:, W // 2 - 3:W // 2 + 3] * 0.35   # ranh ong dan
    col[:, :2] *= 0.4
    col[:, -2:] *= 0.4
    tex[..., :3] = col.clip(0, 255).astype(np.uint8)
    tex[..., 3] = 255
    glow = np.zeros((H, W, 4), np.uint8)                                   # ong nang luong (ve cong)
    g = np.exp(-((np.arange(W) - W / 2 + 0.5) / 1.8) ** 2)
    glow[..., 0] = (255 * g)[None, :]
    glow[..., 1] = (220 * g)[None, :]
    glow[..., 2] = (90 * g)[None, :]
    glow[..., 3] = 255
    for y0 in range(13, H, 26):
        glow[y0:y0 + 3, :, :3] = np.maximum(glow[y0:y0 + 3, :, :3], (255 * g[:, None] ** 0.5 * np.array([1, 1, 0.8])).astype(np.uint8))
    cap = np.zeros((16, W + 10, 4), np.uint8)                              # nap mep cua: soc vang den + den xanh
    cw = W + 10
    cv2.rectangle(cap, (0, 0), (cw - 1, 15), (60, 52, 48, 255), -1)
    for i in range(-16, cw + 16, 8):
        cv2.fillPoly(cap, [np.array([(i, 2), (i + 4, 2), (i + 8, 10), (i + 4, 10)], np.int32)], (40, 200, 245, 255))
    cv2.rectangle(cap, (0, 2), (cw - 1, 10), (20, 16, 14, 255), 1)
    cv2.rectangle(cap, (4, 11), (cw - 5, 15), (255, 230, 120, 255), -1)
    cv2.rectangle(cap, (cw // 2 - 4, 11), (cw // 2 + 4, 15), (255, 255, 255, 255), -1)
    return tex, cap, glow



def draw_pulsar(big, cx, cy, a, t, flash, now):
    """Sao xung hu vo: loi trang tim + 2 tia quet doi xung (canh bao net dut truoc khi bat)."""
    ov = np.zeros_like(big)
    L = 640
    live = t > 0.9
    for sg in (1, -1):
        ex, ey = cx + math.cos(a) * L * sg, cy + math.sin(a) * L * sg
        sx_, sy_ = cx + math.cos(a) * 16 * sg, cy + math.sin(a) * 16 * sg
        if not live:                                                       # canh bao: tia mo net dut
            n = 24
            for i in range(0, n, 2):
                p0 = (int(sx_ + (ex - sx_) * i / n), int(sy_ + (ey - sy_) * i / n))
                p1 = (int(sx_ + (ex - sx_) * (i + 1) / n), int(sy_ + (ey - sy_) * (i + 1) / n))
                cv2.line(ov, p0, p1, (200, 90, 170) if int(now * 10) % 2 else (120, 50, 110), 2, cv2.LINE_AA)
        else:
            flick = 0.85 + 0.15 * math.sin(now * 40)
            for wdt, col in ((22, (120, 30, 110)), (12, (230, 80, 200)), (5, (255, 200, 255)), (2, (255, 255, 255))):
                c_ = tuple(int(v * flick) for v in col)
                cv2.line(ov, (int(sx_), int(sy_)), (int(ex), int(ey)), c_, wdt, cv2.LINE_AA)
    pul = 1 + 0.15 * math.sin(now * 12)
    cv2.circle(ov, (int(cx), int(cy)), int(26 * pul), (110, 30, 100), -1, cv2.LINE_AA)
    cv2.circle(ov, (int(cx), int(cy)), int(17 * pul), (240, 110, 220), -1, cv2.LINE_AA)
    cv2.circle(ov, (int(cx), int(cy)), 10, (255, 255, 255), -1, cv2.LINE_AA)
    for i in range(2):                                                     # vanh tu truong xoay
        cv2.ellipse(ov, (int(cx), int(cy)), (34, 12), math.degrees(a) + 90 + i * 60 + now * 90, 0, 360,
                    (255, 150, 240), 1, cv2.LINE_AA)
    if flash > 0:
        cv2.circle(ov, (int(cx), int(cy)), 20, (255, 255, 255), -1, cv2.LINE_AA)
    cv2.add(big, ov, dst=big)


def draw_laser_big(big, y, state, t, accent, now):
    """Phao laser tuong phai: than kim loai + nong sung; canh bao = nap nang luong + tia ngam; ban = tia nhieu lop gon song."""
    if t < 0:
        return
    H, W = big.shape[:2]
    yi = int(y)
    r_, g_, b_ = accent
    col = (int(b_), int(g_), int(r_))                                       # BGR theo mau man
    soft = tuple(int(v * 0.45) for v in col)
    x_tip = W - 44
    # --- than phao (ve thuong, khong cong)
    body = np.array([(W - 34, yi - 20), (W, yi - 26), (W, yi + 26), (W - 34, yi + 20)], np.int32)
    cv2.fillPoly(big, [body], (70, 60, 58), cv2.LINE_AA)
    cv2.polylines(big, [body], True, (25, 20, 22), 2, cv2.LINE_AA)
    cv2.rectangle(big, (W - 30, yi - 18), (W - 4, yi - 14), (120, 110, 104), -1)
    cv2.rectangle(big, (W - 30, yi + 14), (W - 4, yi + 18), (40, 34, 34), -1)
    for i in range(-16, 18, 8):                                             # soc canh bao
        cv2.line(big, (W - 8, yi + i), (W - 2, yi + i + 6), (40, 200, 245), 2)
    cv2.rectangle(big, (x_tip, yi - 9), (W - 34, yi + 9), (96, 86, 82), -1)                       # nong sung
    cv2.rectangle(big, (x_tip, yi - 9), (W - 34, yi + 9), (25, 20, 22), 1)
    cv2.rectangle(big, (x_tip - 6, yi - 12), (x_tip, yi + 12), (130, 120, 115), -1)                # mieng nong
    cv2.rectangle(big, (x_tip - 6, yi - 12), (x_tip, yi + 12), (25, 20, 22), 1)
    for xx in (W - 40, W - 38):                                             # khe tan nhiet
        cv2.line(big, (xx, yi - 7), (xx, yi + 7), (40, 34, 34), 1)
    ov = np.zeros_like(big)
    if state == "warn":
        p = min(1.0, t / 1.2)
        # tia ngam net dut chay vao nong
        off = int(now * 220) % 24
        a_ = 0.35 + 0.65 * (int(now * 12) % 2)
        for x0 in range(x_tip - 6 - off, -24, -24):
            cv2.line(ov, (max(0, x0 - 12), yi), (x0, yi), tuple(int(v * a_) for v in col), 2, cv2.LINE_AA)
        # hat nang luong hut vao mieng nong
        rnd = random.Random(int(now * 20))
        for i in range(int(4 + 10 * p)):
            ang = rnd.uniform(0, 2 * math.pi)
            d = rnd.uniform(10, 46) * (1 - p * 0.5)
            cv2.circle(ov, (int(x_tip - 8 + math.cos(ang) * d), int(yi + math.sin(ang) * d)), 2, col, -1, cv2.LINE_AA)
        R = int(5 + 11 * p)
        cv2.circle(ov, (x_tip - 8, yi), R + 6, soft, -1, cv2.LINE_AA)
        cv2.circle(ov, (x_tip - 8, yi), R, col, -1, cv2.LINE_AA)
        cv2.circle(ov, (x_tip - 8, yi), max(2, R // 2), (255, 255, 255), -1, cv2.LINE_AA)
    elif state == "fire":
        grow = min(1.0, t / 0.08)
        fade = 1.0 if t < 0.65 else max(0.0, 1 - (t - 0.65) / 0.2)
        x_end = int((x_tip - 8) * (1 - grow))
        th = (16 + 3 * math.sin(now * 55)) * fade
        if th > 0.5:
            for wdt, c_ in ((th * 2.2, soft), (th * 1.3, col), (th * 0.6, (255, 255, 255))):
                cv2.line(ov, (x_end, yi), (x_tip - 8, yi), c_, max(1, int(wdt)), cv2.LINE_AA)
            # loi gon song
            pts = [(x, int(yi + math.sin(x * 0.05 + now * 40) * th * 0.25)) for x in range(x_end, x_tip - 8, 8)]
            if len(pts) > 1:
                cv2.polylines(ov, [np.array(pts, np.int32)], False, (255, 255, 255), 2, cv2.LINE_AA)
            # vong nang luong chay doc tia
            for i in range(6):
                xx = int((x_tip - 8) - ((now * 900 + i * 120) % max(1, (x_tip - 8 - x_end))))
                if xx > x_end:
                    cv2.ellipse(ov, (xx, yi), (5, int(th * 1.4)), 0, 0, 360, col, 2, cv2.LINE_AA)
            cv2.circle(ov, (x_tip - 8, yi), int(18 * fade + 6), col, -1, cv2.LINE_AA)
            cv2.circle(ov, (x_tip - 8, yi), int(10 * fade + 3), (255, 255, 255), -1, cv2.LINE_AA)
    cv2.add(big, ov, dst=big)


_HEX = {}


def _hex_tile(R):
    """Luoi luc giac trong hinh tron ban kinh R (anh xam 0..255), tao 1 lan."""
    t = _HEX.get(R)
    if t is not None:
        return t
    D = 2 * R + 4
    img = np.zeros((D, D), np.uint8)
    s_ = 9.0
    hh = s_ * math.sqrt(3)
    for row in range(-2, int(D / hh) + 3):
        for colh in range(-2, int(D / (1.5 * s_)) + 3):
            cx = colh * 1.5 * s_
            cy = row * hh + (hh / 2 if colh % 2 else 0)
            pts = np.array([(cx + s_ * math.cos(math.radians(60 * k)), cy + s_ * math.sin(math.radians(60 * k))) for k in range(6)],
                           np.int32)
            cv2.polylines(img, [pts], True, 255, 1, cv2.LINE_AA)
    yy, xx = np.mgrid[0:D, 0:D].astype(np.float32)
    d = np.sqrt((xx - D / 2) ** 2 + (yy - D / 2) ** 2) / R
    mask = np.clip(1 - d, 0, 1) ** 0.15 * (d < 1)
    edge = np.clip(1 - np.abs(d - 0.97) / 0.08, 0, 1)                      # vanh sang (fresnel)
    t = ((img.astype(np.float32) * (0.25 + 0.75 * d ** 2) * mask), edge * 255)
    _HEX[R] = t
    return t


def draw_shield_big(big, cx, cy, now, hit=0.0, broken=False):
    """Khien nang luong: bong bong luoi luc giac, vanh sang, vet quet xoay; khi do don thi loe sang roi vo tan."""
    R = 46 if not broken else int(46 + (0.45 - hit) * 60)
    grid, edge = _hex_tile(R)
    D = grid.shape[0]
    x0, y0 = int(cx - D / 2), int(cy - D / 2)
    if x0 < 0 or y0 < 0 or x0 + D > big.shape[1] or y0 + D > big.shape[0]:
        sx0, sy0 = max(0, -x0), max(0, -y0)
        ex, ey = min(D, big.shape[1] - x0), min(D, big.shape[0] - y0)
    else:
        sx0, sy0, ex, ey = 0, 0, D, D
    if ex <= sx0 or ey <= sy0:
        return
    pul = 0.75 + 0.25 * math.sin(now * 4)
    yy, xx = np.mgrid[0:D, 0:D].astype(np.float32)
    ang = np.arctan2(yy - D / 2, xx - D / 2)
    sweep = np.clip(np.cos(ang - now * 2.5), 0, 1) ** 6                    # vet sang xoay vong
    inten = grid * (0.55 * pul + 0.9 * sweep) + edge * (0.8 + 0.2 * pul) + hit * 255 * (grid > 20)
    if broken:                                                             # vo: nhap nhay va mo dan
        inten = inten * (hit / 0.45) * (0.4 + 0.6 * (int(now * 30) % 2))
    inten = np.clip(inten, 0, 255)
    col = np.array([255, 210, 90], np.float32) / 255.0                     # BGR xanh lam
    layer = (inten[..., None] * col).astype(np.uint8)
    reg = big[y0 + sy0:y0 + ey, x0 + sx0:x0 + ex]
    cv2.add(reg, layer[sy0:ey, sx0:ex], dst=reg)

def draw_flash_burst(big, cx, cy, t):
    """No bom flash (theo bang hinh): loe sang -> dinh no hinh sao -> song EMP co tia dien -> tan, hat vang."""
    ov = np.zeros_like(big)
    c = (int(cx), int(cy))
    cyan, white, gold = (255, 235, 140), (255, 255, 255), (80, 200, 255)
    if t < 0.55:                                                           # F05-F07: sao 8 canh
        p = min(1.0, t / 0.3)
        R = int(30 + 110 * p)
        rot = t * 0.8
        for i in range(8):
            a = rot + i * math.pi / 4
            L = R * (1.25 if i % 2 == 0 else 0.75)
            tip = (int(cx + math.cos(a) * L), int(cy + math.sin(a) * L))
            sideA = (int(cx + math.cos(a + 0.09) * R * 0.22), int(cy + math.sin(a + 0.09) * R * 0.22))
            sideB = (int(cx + math.cos(a - 0.09) * R * 0.22), int(cy + math.sin(a - 0.09) * R * 0.22))
            cv2.fillPoly(ov, [np.array([sideA, tip, sideB, c], np.int32)], cyan, cv2.LINE_AA)
        core = int(R * 0.42 * (1.0 if t < 0.35 else max(0.2, 1 - (t - 0.35) / 0.25)))
        cv2.circle(ov, c, core + 10, cyan, -1, cv2.LINE_AA)
        cv2.circle(ov, c, core, white, -1, cv2.LINE_AA)
        if t > 0.15:
            cv2.circle(ov, c, int(R * 0.9), cyan, 3, cv2.LINE_AA)
    if 0.3 < t < 1.1:                                                      # F08: vong song EMP + tia dien
        p = (t - 0.3) / 0.8
        R = int(60 + 160 * p)
        a_ = max(0.0, 1 - p)
        col = tuple(int(v * a_) for v in cyan)
        cv2.circle(ov, c, R, col, max(2, int(14 * a_)), cv2.LINE_AA)
        cv2.circle(ov, c, int(R * 0.78), tuple(int(v * a_ * 0.6) for v in white), 2, cv2.LINE_AA)
        rnd = random.Random(int(t * 30))
        for i in range(6):
            a = i * math.pi / 3 + rnd.uniform(-0.3, 0.3)
            pts = []
            for j in range(5):
                rr = R - 10 + j * 6
                pts.append((int(cx + math.cos(a + rnd.uniform(-0.06, 0.06)) * rr), int(cy + math.sin(a + rnd.uniform(-0.06, 0.06)) * rr)))
            cv2.polylines(ov, [np.array(pts, np.int32)], False, tuple(int(v * a_) for v in white), 2, cv2.LINE_AA)
    if t > 0.7:                                                            # F09-F10: tan, hat vang
        p = min(1.0, (t - 0.7) / 0.9)
        a_ = max(0.0, 1 - p)
        rnd = random.Random(7)
        for i in range(26):
            ang = rnd.uniform(0, 2 * math.pi)
            dist = rnd.uniform(40, 150) * (0.6 + p)
            pt = (int(cx + math.cos(ang) * dist), int(cy + math.sin(ang) * dist - p * 20))
            cv2.circle(ov, pt, rnd.randint(2, 4), tuple(int(v * a_) for v in gold), -1, cv2.LINE_AA)
        for i in range(3):
            cv2.ellipse(ov, c, (int(120 + 40 * i + 60 * p), int(110 + 40 * i + 60 * p)), 0, 200 + i * 40, 330 + i * 40,
                        tuple(int(v * a_ * 0.5) for v in white), 2, cv2.LINE_AA)
    cv2.add(big, ov, dst=big)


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
        self.vig = (1.0 - 0.26 * (((xx - VW / 2) / (VW / 2)) ** 2 + ((yy - VH / 2) / (VH / 2)) ** 2) ** 1.4
                    ).clip(0.72, 1)[..., None]
        # sprite chi tiet (pixel man hinh, S lan logic). Thieu file -> dung hinh ve tay cu.
        self.hi_ships = [load_spr(f"ship{i}", w=w) for i, w in enumerate((60, 62, 74, 64))]
        self.hi_enemy = {"fighter": load_spr("enemy_dark", w=60), "raider": load_spr("enemy_green", w=72),
                         "wisp": load_spr("enemy_red", w=46), "wraith": load_spr("enemy_void", w=62)}
        self.hi_boss = {"sentry": load_spr("boss_core", h=124), "maw": load_spr("boss_rock", h=140),
                        "wyrm": load_spr("boss_wyrm", h=132), "wyrm2": load_spr("boss_wyrm2", h=132),
                        "seer": load_spr("boss_void", h=132), "seer2": load_spr("boss_void2", h=124)}
        self.bfr = {}
        for k_, nm_ in BA_NAME.items():
            raw = [cv2.imread(os.path.join(SPR_DIR, f"ba_{nm_}_{i:02d}.png"), cv2.IMREAD_UNCHANGED) for i in range(20)]
            if any(r_ is None for r_ in raw):
                continue
            ys_, xs_ = (raw[0][..., 3] > 128).nonzero()
            sc_ = BA_TARGET_H[k_] / float(ys_.max() - ys_.min() + 1)
            cx_, cy_ = (xs_.min() + xs_.max()) / 2.0, (ys_.min() + ys_.max()) / 2.0
            fr_, wh_, p2_, p2w_ = [], [], [], []
            for r_ in raw:
                r2_ = hard_edge(sharpen_spr(cv2.resize(r_, None, fx=sc_, fy=sc_, interpolation=cv2.INTER_AREA if sc_ < 1 else cv2.INTER_CUBIC)))
                t_ = r2_.copy()
                t_[..., :3] = (t_[..., :3].astype(np.float32) * np.array(BA_TINT[k_], np.float32)).clip(0, 255).astype(np.uint8)
                fr_.append(r2_)
                wh_.append(white_spr(r2_))
                p2_.append(t_)
                p2w_.append(white_spr(t_))
            h_, w_ = fr_[0].shape[:2]
            off_ = ((w_ / 2.0 - cx_ * sc_) / S, (h_ / 2.0 - cy_ * sc_) / S)
            ramoff_ = off_
            ram_ = [cv2.imread(os.path.join(SPR_DIR, f"ba_{nm_}_{20 + i}.png"), cv2.IMREAD_UNCHANGED)
                    for i in range(10)] if os.path.exists(os.path.join(SPR_DIR, f"ba_{nm_}_20.png")) else [None]
            if all(r_ is not None for r_ in ram_):          # hoat anh chieu HUC / LAO (10 frame)
                for r_ in ram_:
                    r2_ = hard_edge(sharpen_spr(cv2.resize(r_, None, fx=sc_, fy=sc_, interpolation=cv2.INTER_AREA if sc_ < 1 else cv2.INTER_CUBIC)))
                    t_ = r2_.copy()
                    t_[..., :3] = (t_[..., :3].astype(np.float32) * np.array(BA_TINT[k_], np.float32)).clip(0, 255).astype(np.uint8)
                    fr_.append(r2_)
                    wh_.append(white_spr(r2_))
                    p2_.append(t_)
                    p2w_.append(white_spr(t_))
                yy_, xx_ = (ram_[9][..., 3] > 128).nonzero()
                ramoff_ = ((fr_[29].shape[1] / 2.0 - (xx_.min() + xx_.max()) / 2.0 * sc_) / S,
                           (fr_[29].shape[0] / 2.0 - (yy_.min() + yy_.max()) / 2.0 * sc_) / S)
            self.bfr[k_] = dict(fr=fr_, w=wh_, p2=p2_, p2w=p2w_, off=off_, ramoff=ramoff_)
        self.dying = None
        self.hi_proj = {"org": load_spr("proj_magma", w=22), "mag": load_spr("proj_vortex", w=20)}
        for k_, d_ in MOBS.items():
            self.hi_enemy[k_] = load_spr(d_["spr"], w=int(d_["w"] * 1.2))
        for k_, (w_, r_, a_) in PROJ.items():
            self.hi_proj[k_] = load_spr("p_" + k_, w=w_)
        self.hi_missile = load_spr("p_missile", w=30)
        self.mob_fr = {}
        for k_, d_ in MOBS.items():
            if not d_.get("ground"):
                continue
            fr_ = [load_spr(f"ma_{k_}_{i}", w=int(d_["w"] * 1.2)) for i in range(3)]
            if any(x_ is None for x_ in fr_):
                continue
            self.mob_fr[k_] = fr_
            ys_ = (fr_[0][..., 3] > 110).nonzero()[0]
            d_["foot"] = (ys_.max() + 1 - fr_[0].shape[0] / 2.0) / S        # khoang cach tu tam sprite toi chan (logic)
        self.hi_white = {}
        for fl_ in self.mob_fr.values():
            for x_ in fl_:
                self.hi_white[id(x_)] = white_spr(x_)
        for dct in (self.hi_enemy, self.hi_boss):
            for k_, v_ in dct.items():
                if v_ is not None:
                    self.hi_white[id(v_)] = white_spr(v_)
        self.cine_spr = [load_spr(f"cine{i}", h=h_) for i, h_ in enumerate((150, 150, 150, 120))]
        self.ult_fire = load_spr("ult_fire", w=170)                 # tau Phoenix luc ULT (canh lua + 2 tia)
        b0_ = cv2.imread(os.path.join(SPR_DIR, "bomb_0.png"), cv2.IMREAD_UNCHANGED)
        self.bomb_spr = []
        if b0_ is not None:
            kb_ = 46.0 / b0_.shape[1]
            for i_ in range(5):
                im_ = cv2.imread(os.path.join(SPR_DIR, f"bomb_{i_}.png"), cv2.IMREAD_UNCHANGED)
                self.bomb_spr.append(sharpen_spr(cv2.resize(im_, None, fx=kb_, fy=kb_, interpolation=cv2.INTER_AREA)))
        self.big_fx = []
        self.hi_drone = load_spr("drone_red", w=54)
        if self.hi_drone is not None:
            self.hi_drone = hard_edge(self.hi_drone)
            self.hi_white[id(self.hi_drone)] = white_spr(self.hi_drone)
        self.shutter_tex, self.shutter_cap, self.shutter_glow = make_shutter_art()
        self.hi = []
        rs = np.random.RandomState(3)
        self.stars = [(rs.randint(0, VW), rs.randint(0, VH), rs.uniform(0.2, 1.0)) for _ in range(160)]
        self.best = 0
        self.last_dt = 1 / 30
        self.scene = None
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
        self.shield = 0
        self.cine = None                 # doan phim ULT: dict(k, t)
        self.ult_fx = []                 # vong song / hieu ung sau ULT
        self.drill_t = self.phoenix_t = 0.0
        self.sing = None                 # hoi den ULT man 4
        self.pfire = []                  # cau lua cua nguoi choi (ULT man 3)
        self.shards = 0                  # manh nang luong da thu (moi vong 4 manh)
        self.card_t = 4.5                # the gioi thieu man
        self.subtitle = ("", 0.0, (255, 255, 255))
        self.surge = None                # song dung nham (man 3)
        self.lanes, self.bands = [], []  # don danh cua boss: lan ngang / cot dung (co canh bao truoc)
        self.dmg_acc, self.dmg_t = 0.0, 0.0
        self.hint_cd = 0.0
        self.hi = []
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
        return (base * (0.55 if self.phase in ("boss", "warn") else 1.0) * (0.0 if self.phase == "clear" else 1.0)
                * (1.6 if self.drill_t > 0 and self.phase == "run" else 1.0))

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
            self.pop(GW // 2 - 62, 40, "ULT SẴN SÀNG!", rgb(255, 255, 140))
            if SFX is not None:
                SFX.play("ready")

    def ship_rect(self):
        return (SHIP_X - 12, self.sy - 4, 24, 9)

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
        elif kind == "turret":
            top = random.random() < 0.5
            self.hazards.append(dict(k="turret", x=x, top=top, y=CEIL_Y + 6 if top else FLOOR_Y - 6, hp=3, cd=random.uniform(0.6, 1.2),
                                     t=0.0, aim=math.pi, tele=0.0, flash=0.0))
            if random.random() < 0.5:
                self.spawn_coins(x + 70)
        elif kind == "shutter":
            self.hazards.append(dict(k="shutter", x=x, ph=random.uniform(0, 6), gh=random.randint(46, 54) - int(diff * 5),
                                     amp=random.uniform(14, 26), w=random.uniform(1.3, 2.1)))
        elif kind == "shower":
            for i, xx in enumerate(sorted(random.sample(range(SHIP_X + 60, GW + 120, 16), 6))):
                self.hazards.append(dict(k="fall", x=float(xx), y=float(CEIL_Y + 2), t=-0.22 * i, state="warn",
                                         vx=-random.uniform(40, 80), vy=random.uniform(130, 170), hp=1, flash=0.0))
        elif kind == "ore":
            for i in range(random.randint(1, 3)):
                top = random.random() < 0.5
                r_ = random.randint(7, 10)
                self.hazards.append(dict(k="ore", x=x + i * random.randint(40, 70), top=top, r=r_, hp=3, flash=0.0,
                                         y=CEIL_Y + r_ if top else FLOOR_Y - r_, seed=random.randrange(99)))
        elif kind == "surge":
            if self.surge is None:
                self.surge = dict(t=0.0, h=0.0, top=random.randint(44, 56))
            else:
                self.spawn_coins(x)
        elif kind == "fireball":
            for i in range(1 if diff < 0.4 else 2):
                self.hazards.append(dict(k="fireball", x=x + i * 56, y=random.uniform(CEIL_Y + 20, FLOOR_Y - 34), r=6,
                                         vx=random.uniform(25, 60), vy=random.uniform(-60, 40), hp=2, flash=0.0))
        elif kind == "pulsar":                                   # sao xung: 2 tia quet xoay vong
            self.hazards.append(dict(k="pulsar", x=x + 30, y=random.uniform(CEIL_Y + 40, FLOOR_Y - 40), t=0.0,
                                     a=random.uniform(0, math.pi), w=random.choice((-1, 1)) * random.uniform(0.75, 1.05),
                                     hp=16, flash=0.0))
        elif kind == "rift":
            self.hazards.append(dict(k="rift", t=0.0, state="warn", a=(-10, random.randint(lo + 2, hi - 2)),
                                     b=(GW + 10, random.randint(lo + 2, hi - 2)), seed=random.randrange(999)))
        elif kind == "warp":
            self.hazards.append(dict(k="warp", x=x + 30, y=random.randint(lo + 16, hi - 16), got=False))
            self.spawn_coins(x + 90)
        elif kind == "enemy":
            self.spawn_enemies(x, lo, hi)
        else:
            self.spawn_coins(x)
            if random.random() < (0.2 if self.stage % 4 == 0 else 0.13):
                self.items.append(dict(k=random.choice(("heart", "star", "shield", "shield")), x=x + 100,
                                       y=random.randint(lo + 12, hi - 12)))
        self.next_spawn = self.scroll + random.uniform(150, 250) * max(0.72, 1 - diff * 0.4)

    def spawn_enemies(self, x, lo, hi):
        k = self.stage % 4
        if self.hi_enemy.get(STAGE_MOBS[k][0]) is not None:
            r = random.random()
            heavy = sum(1 for e in self.enemies if MOBS.get(e["k"], {}).get("move") == "heavy"
                        or e["k"] == STAGE_MOBS[k][2])
            if r < 0.2 and heavy == 0:
                self.add_mob(STAGE_MOBS[k][2], x + 10, random.randint(lo + 18, hi - 18))
            elif r < 0.55:
                for i in range(random.randint(1, 2)):
                    self.add_mob(STAGE_MOBS[k][1], x + i * 48, random.randint(lo + 14, hi - 14))
            else:
                for i in range(random.randint(2, 3)):
                    self.add_mob(STAGE_MOBS[k][0], x + i * 30, random.randint(lo + 10, hi - 10))
            return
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

    def add_mob(self, kind, x, y):
        d = MOBS[kind]
        hp = d["hp"] * (1 + 0.3 * (self.stage // 4))
        self.enemies.append(dict(k=kind, x=x, y0=y, y=y, hp=hp, max=hp, ph=random.uniform(0, 6), cd=random.uniform(*d["cd"]) * 0.7,
                                 flash=0.0, t=random.uniform(0, 1.0) if d["move"] == "phase" else 0.0, vy=0.0, shot=False,
                                 hold=random.uniform(GW - 95, GW - 55), stay=0.0, dz=random.choice((-1, 1))))

    def mob_fire(self, e, d):
        bk, sp_ = d["bk"], d["bspd"]
        e["atk_t"] = 0.4
        r = PROJ.get(bk, (0, 3, 0))[1]
        base = math.atan2(self.sy - e["y"], SHIP_X - e["x"])
        x0 = e["x"] - d["box"][0] / 2
        f = d["fire"]
        if f == "aim":
            self.ebul.append(dict(x=x0, y=e["y"], vx=math.cos(base) * sp_, vy=math.sin(base) * sp_, r=r, k=bk))
        elif f == "spread":
            n = d.get("n", 3)
            for i in range(n):
                a = base + (i - (n - 1) / 2) * 0.3
                self.ebul.append(dict(x=x0, y=e["y"], vx=math.cos(a) * sp_, vy=math.sin(a) * sp_, r=r, k=bk))
        elif f == "missile":
            self.hazards.append(dict(k="missile", t=0.0, y=e["y"] + 6, state="fly", x=x0))
            self.fx.spawn("muzzle", x0, e["y"] + 6, 0.4)
        elif f == "lob":
            T, g = 1.3, 160.0
            self.ebul.append(dict(x=x0, y=e["y"] - 6, vx=(SHIP_X - x0) / T, vy=(self.sy - e["y"]) / T - 0.5 * g * T, g=g, r=r, k=bk))
        elif f == "hole":
            self.ebul.append(dict(x=x0, y=e["y"], vx=math.cos(base) * sp_, vy=math.sin(base) * sp_, r=r, k=bk, pull=True))
        elif f == "beam":
            for i in (-1, 1):
                a = base + i * 0.12
                self.ebul.append(dict(x=x0, y=e["y"], vx=math.cos(a) * sp_, vy=math.sin(a) * sp_, r=r, k=bk))

    def update_mob(self, e, d, dt, sp):
        m = d["move"]
        lo, hi = CEIL_Y + 10, FLOOR_Y - 10
        if d.get("ground"):
            e["atk_t"] = max(0.0, e.get("atk_t", 0.0) - dt)
        if m == "plant":                                      # dung yen mot cho tren mat dat (troi theo nen)
            e["x"] -= sp * dt
        elif m == "walk":                                       # chay bo tren san
            e["x"] -= (sp * 0.5 + (62 if d["w"] < 50 else 34)) * dt
        elif m == "sine":
            e["x"] -= (sp * 0.5 + 34) * dt
            e["y"] = e["y0"] + 16 * math.sin(self.t * 2.2 + e["ph"])
        elif m == "zig":
            e["x"] -= (sp * 0.6 + 46) * dt
            e["y"] += e["dz"] * 70 * dt
            if e["y"] < lo or e["y"] > hi or random.random() < dt * 0.9:
                e["dz"] = -e["dz"]
                e["y"] = max(lo, min(hi, e["y"]))
        elif m == "swoop":
            e["x"] -= (sp * 0.5 + 60) * dt
            e["y"] = max(lo, min(hi, e["y0"] + 30 * math.sin(self.t * 3 + e["ph"])))
        elif m in ("hover", "heavy"):
            if e["x"] > e["hold"] and e["stay"] == 0:
                e["x"] -= (sp * (0.5 if m == "hover" else 0.3) + 20) * dt
            else:
                e["stay"] += dt
                if e["stay"] > (6.0 if m == "hover" else 9.0):
                    e["x"] -= (sp * 0.7 + 30) * dt
            if m == "heavy":
                e["y"] += max(-24, min(24, (self.sy - e["y"]) * 0.8)) * dt
                e["y"] = max(lo + 6, min(hi - 6, e["y"]))
            else:
                e["y"] = e["y0"] + 8 * math.sin(self.t * 1.8 + e["ph"])
        elif m == "home":
            e["x"] -= (sp * 0.55 + 55) * dt
            e["vy"] += (self.sy - e["y"]) * 3.0 * dt
            e["vy"] = max(-70, min(70, e["vy"]))
            e["y"] += e["vy"] * dt
            if random.random() < 0.8:
                self.parts.append([e["x"] + 8, e["y"], 40 + random.random() * 20, random.uniform(-6, 6), 0.3, 0.3,
                                   rgb(255, 160 + random.randint(0, 70), 60), 0.0])
        elif m == "phase":
            prev = (e["t"] - dt) % 2.7
            cur = e["t"] % 2.7
            e["x"] -= (sp * 0.4 + 18) * dt
            if cur < prev:
                e["y0"] = max(lo + 6, min(hi - 6, self.sy + random.uniform(-34, 34)))
                self.fx.spawn("poof", e["x"], e["y"], 0.5)
                e["shot"] = False
            e["y"] += (e["y0"] - e["y"]) * min(1, dt * 6)
            if cur > 1.35 and not e["shot"] and SHIP_X + 50 < e["x"] < GW - 8:
                e["shot"] = True
                self.mob_fire(e, d)
        if d.get("ground") and "foot" in d:                   # luon dung tren mat dat
            hop = abs(math.sin(self.t * 11 + e["ph"])) * 1.6 if m == "walk" else 0.0
            e["y"] = FLOOR_Y - 1 - d["foot"] - hop
        if d["fire"] and m != "phase" and e["cd"] <= 0 and SHIP_X + 50 < e["x"] < GW - 8 and not self.flash_active:
            e["cd"] = random.uniform(*d["cd"])
            self.mob_fire(e, d)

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
        self.last_dt = max(dt * self.tscale, 1e-3)
        if self.scene is not None:
            self.update_scene(rdt, inp)
            return
        if self.cine is not None:                       # doan phim ULT: game dung hinh
            self.cine["t"] += rdt
            if self.cine["t"] >= CINE_DUR:
                k = self.cine["k"]
                self.cine = None
                self.apply_ult(k)
            return
        self.card_t = max(0.0, self.card_t - rdt)
        self.subtitle = (self.subtitle[0], max(0.0, self.subtitle[1] - rdt), self.subtitle[2])
        self.hint_cd = max(0.0, self.hint_cd - rdt)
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
            self.pop(SHIP_X - 6, self.sy - 26, "GIƠ TAY PHẢI LÊN!", rgb(255, 200, 80))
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
        self.sy += (target - self.sy) * (1 - math.exp(-rdt * (4 if self.blind > 0 else 24)))
        self.svy = (self.sy - prev) / max(rdt, 1e-3)

        # ---- ban
        if (inp.get("shoot") or inp.get("hold")) and self.shoot_cd <= 0 and self.phase != "clear":
            self.fire()
        if inp.get("ult") and self.phase != "clear":
            sg, need = inp.get("ult_sign"), self.stage % 4
            if sg is None or sg == need:
                if self.energy >= 100:
                    self.do_ult()
            elif self.energy >= 100 and self.hint_cd <= 0:
                self.hint_cd = 2.5
                self.pop(SHIP_X - 20, self.sy - 30, "Sai cử chỉ! Màn này: " + ULT_INFO[need]["short"], rgb(255, 200, 120))

        # ---- dieu phoi man choi
        if self.phase == "run":
            if self.scroll >= self.next_spawn:
                self.spawn_section()
            if self.meters >= self.stage_end:
                self.phase, self.phase_t = "warn", 0.0
                self.banner = ("CẢNH BÁO! BOSS ĐẾN GẦN", 2.6)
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
                    self.pop(it["x"], it["y"], "+1 TIM", rgb(255, 120, 150))
                elif it["k"] == "shield":
                    self.shield = 1
                    self.pop(it["x"] - 20, it["y"], "KHIÊN NĂNG LƯỢNG!", rgb(140, 220, 255))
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
        self.update_attacks(dt)
        self.update_ebul(dt)
        self.player_bullet_hits()
        self.update_ult(dt, sp)
        self.dmg_t -= dt
        if self.dmg_t <= 0 and self.dmg_acc > 0:
            if self.boss:
                self.pop(self.boss["x"] - 48 + random.uniform(-6, 6), self.boss["y"] + random.uniform(-10, 6), f"-{int(round(self.dmg_acc * 10))}",
                         rgb(255, 240, 140))
            self.dmg_acc, self.dmg_t = 0.0, 0.3

        # ---- khoi dong co + dust
        if random.random() < 0.8:
            self.parts.append([SHIP_X - 17, self.sy + random.uniform(-1, 1), -60 - random.random() * 40,
                               random.uniform(-6, 6), 0.3, 0.3, rgb(255, 170 + random.randint(0, 70), 60), 0.0])

    def fire(self):
        w = WEAPONS[self.stage % 4]
        self.shoot_cd = w["cd"] * (0.65 if self.star > 0 else 1.0) * (0.45 if self.phoenix_t > 0 else 1.0)
        self.muzzle_t = 0.08
        offs, vys = list(w["offs"]), list(w["vys"])
        if self.star > 0:
            offs += [-8, 8]
            vys += [-26, 26]
        for dy, vy in zip(offs, vys):
            self.bullets.append(dict(x=SHIP_X + 16, y=self.sy + 1 + dy, vx=420, vy=vy, t=random.random(),
                                     pierce=w["pierce"] + (3 if self.phoenix_t > 0 else 0), hit=set(),
                                     tint="red" if self.phoenix_t > 0 else w["tint"],
                                     scale=w["scale"] * (1.3 if self.phoenix_t > 0 else 1.0)))
        self.fx.spawn("muzzle", SHIP_X + 22, self.sy + 1, 0.4)

    def do_ult(self):
        """Kich hoat ULT cua man hien tai: chieu doan phim ngan roi moi tung chieu (apply_ult)."""
        self.energy = 0
        self.cine = dict(k=self.stage % 4, t=0.0)
        self.banner = ("", 0.0)
        if SFX is not None:
            SFX.play("ready")

    def apply_ult(self, k):
        self.inv = max(self.inv, 2.4)
        self.shake = 0.7
        if SFX is not None:
            SFX.play("emp")
        info = ULT_INFO[k]
        self.banner = (info["name"] + "!", 1.3)
        if k == 1:
            self.ult_drill()
        elif k == 2:
            self.ult_phoenix()
        elif k == 3:
            self.ult_void()
        else:
            self.ult_emp()

    def ult_drill(self):
        self.drill_t = 4.0
        self.inv = max(self.inv, 4.3)
        self.flash, self.flash_col = 0.6, rgb(255, 190, 110)
        self.ult_fx.append(dict(k="quake", t=0.0))
        self.ebul.clear()
        for h in self.hazards:
            if h["k"] == "gate" and not h.get("dead"):
                self.coins += 25
                self.add_energy(10)
                self.gate_break(h)
            elif h["k"] in ("rock", "meteor", "fall", "ore", "fireball", "turret") or (h["k"] == "missile" and h["state"] == "fly"):
                self.destroy_misc(h, reward=True)
        for e in self.enemies:
            self.kill_enemy(e)
        if self.boss:
            self.hurt_boss(max(12, self.boss["max"] * 0.16))

    def ult_phoenix(self):
        self.phoenix_t = 6.0
        self.flash, self.flash_col = 0.7, rgb(255, 150, 60)
        if self.hp < self.max_hp:
            self.hp += 1
            self.pop(SHIP_X - 20, self.sy - 34, "TÁI SINH +1 TIM", rgb(255, 150, 170))
        self.ebul.clear()
        for i in range(18):
            self.pfire.append(dict(x=random.uniform(SHIP_X + 40, GW + 60), y=CEIL_Y - random.uniform(4, 140),
                                   vx=-random.uniform(30, 70), vy=random.uniform(150, 230)))
        if self.boss:
            self.hurt_boss(max(8, self.boss["max"] * 0.1))

    def ult_void(self):
        self.flash, self.flash_col = 0.6, rgb(200, 120, 255)
        self.sing = dict(x=GW * 0.62, y=(CEIL_Y + FLOOR_Y) / 2, t=0.0, dur=3.0, eaten=0)
        self.inv = max(self.inv, 3.4)

    def ult_emp(self):
        self.ult_fx.append(dict(k="ring", t=0.0))
        self.inv = max(self.inv, 2.4)
        self.flash, self.flash_col = 0.9, rgb(160, 220, 255)
        self.shake = 0.6
        self.fx.spawn("emp", SHIP_X + 20, self.sy, 3.0)
        self.ebul.clear()
        for h in self.hazards:
            if h["k"] == "zap":
                self.fx.spawn("zap", h["x"], h["cy"], 0.8)
            elif h["k"] == "missile" and h["state"] == "fly":
                self.fx.spawn("explosion", h["x"], h["y"], 0.35)
            elif h["k"] not in ("laser", "gate", "shutter", "warp", "rift"):
                self.fx.spawn("poof", h.get("x", GW - 20), h.get("y", FLOOR_Y - 10), 0.45)
        self.hazards = [h for h in self.hazards if h["k"] in ("gate", "shutter", "warp")]
        self.lanes, self.bands = [], []
        for e in self.enemies:
            self.kill_enemy(e, silent=True)
        self.enemies.clear()
        if self.boss:
            self.hurt_boss(max(14, self.boss["max"] * 0.14))

    def destroy_misc(self, h, reward=True):
        """Pha huy 1 vat can co the ban vo (dung cho dan va ULT)."""
        k = h["k"]
        if h.get("dead"):
            return
        h["dead"] = True
        x, y = h.get("x", GW / 2), h.get("y", GH / 2)
        if k == "rock":
            self.fx.spawn("poof", x, y, 0.3 + h["r"] * 0.03)
            self.spark(x, y, rgb(180, 150, 120), 8, 90, 0.5, 120.0)
        elif k == "ore":
            self.fx.spawn("collect", x, y, 0.7)
            self.spark(x, y, rgb(140, 240, 255), 16, 140, 0.6, 80.0)
            for i in range(8):
                self.coin_l.append(dict(x=x + random.uniform(-14, 14), y=y + random.uniform(-14, 14), ph=i * 3))
            self.add_energy(8)
        elif k == "missile":
            self.explode_missile(h)
        else:
            self.fx.spawn("explosion", x, y, 0.35 if k != "turret" else 0.5)
            self.spark(x, y, rgb(255, 170, 70), 8, 100)
        if reward:
            self.kills += 1
            self.add_energy({"turret": 10, "fireball": 5, "fall": 3, "pulsar": 14}.get(k, 4))
            if k == "pulsar":
                self.fx.spawn("implode", x, y, 0.8) if "implode" in self.fx.sheets else None
                self.pop(x - 20, y - 16, "TẮT SAO XUNG +14", rgb(200, 170, 255))
            for i in range(2 if k != "turret" else 4):
                self.coin_l.append(dict(x=x + i * 10, y=y + random.uniform(-6, 6), ph=i * 3))

    def update_ult(self, dt, sp):
        for u in self.ult_fx:
            u["t"] += dt
        self.ult_fx = [u for u in self.ult_fx if u["t"] < 1.1]
        sr = self.ship_rect()
        if self.drill_t > 0:                          # mui khoan: nghien moi thu truoc mui tau
            self.drill_t -= dt
            self.inv = max(self.inv, 0.15)
            zone = (SHIP_X, self.sy - 14, 46, 28)
            for h in self.hazards:
                if h["k"] in ("rock", "meteor", "fall", "ore", "fireball", "turret", "missile") and not h.get("dead"):
                    if rect_hit(zone, (h.get("x", -99) - 6, h.get("y", -99) - 6, 12, 12)):
                        self.destroy_misc(h)
                        self.shake = max(self.shake, 0.25)
            for e in self.enemies:
                if e["hp"] > 0 and rect_hit(zone, self.enemy_rect(e)):
                    self.kill_enemy(e)
            if self.boss and rect_hit(zone, self.boss_rect()):
                self.hurt_boss(5 * dt)
            if random.random() < 0.9:
                self.spark(SHIP_X + 22, self.sy, rgb(255, 210, 120), 2, 140, 0.3)
        self.shield_hit = max(0.0, getattr(self, "shield_hit", 0.0) - dt)
        if self.phoenix_t > 0:
            self.phoenix_t -= dt
            for _ in range(3):
                side = random.choice((-1, 1))
                self.parts.append([SHIP_X + random.uniform(-14, 6), self.sy + side * random.uniform(4, 14),
                                   -random.uniform(40, 90), side * random.uniform(5, 30), 0.4, 0.4,
                                   rgb(255, random.randint(110, 220), 40), 0.0])
        for p in self.pfire:                           # cau lua roi tu tren xuong
            p["x"] += (p["vx"] - sp * 0.2) * dt
            p["y"] += p["vy"] * dt
            if p["y"] > CEIL_Y and random.random() < 0.8:
                self.parts.append([p["x"], p["y"] - 3, random.uniform(-10, 10), -20, 0.35, 0.35, rgb(255, 180, 60), 0.0])
            hit = False
            for e in self.enemies:
                if e["hp"] > 0 and math.hypot(e["x"] - p["x"], e["y"] - p["y"]) < 16:
                    self.kill_enemy(e)
                    hit = True
            for h in self.hazards:
                if h["k"] in ("rock", "meteor", "fall", "ore", "fireball", "turret", "missile") and not h.get("dead"):
                    if math.hypot(h.get("x", -99) - p["x"], h.get("y", -99) - p["y"]) < 14:
                        self.destroy_misc(h)
                        hit = True
            if self.boss and rect_hit((p["x"] - 5, p["y"] - 5, 10, 10), self.boss_rect()):
                self.hurt_boss(3.0)
                hit = True
            if hit or p["y"] > FLOOR_Y - 4:
                p["dead"] = True
                self.fx.spawn("explosion", p["x"], min(p["y"], FLOOR_Y - 6), 0.4)
                self.shake = max(self.shake, 0.2)
        self.pfire = [p for p in self.pfire if not p.get("dead") and p["x"] > -20]
        sg = self.sing
        if sg:                                         # hoi den hut moi thu
            sg["t"] += dt
            cx, cy = sg["x"], sg["y"]
            pull = 120 + 260 * min(1.0, sg["t"] / 1.2)

            def suck(o, k_=1.0):
                d = math.hypot(cx - o["x"], cy - o["y"]) + 1e-3
                v = min(d / max(dt, 1e-3), pull * k_)
                o["x"] += (cx - o["x"]) / d * v * dt
                o["y"] += (cy - o["y"]) / d * v * dt
                return d
            for e in self.enemies:
                if e["hp"] > 0:
                    e["y0"] = e["y"]
                    if suck(e) < 10:
                        self.kill_enemy(e, silent=True)
                        self.add_energy(4)
                        sg["eaten"] += 1
            for b in self.ebul:
                if suck(b, 1.5) < 8:
                    b["x"] = -999
            for h in self.hazards:
                if h["k"] in ("rock", "meteor", "fall", "fireball", "ore") or (h["k"] == "missile" and h["state"] == "fly"):
                    if suck(h) < 10:
                        self.destroy_misc(h, reward=False)
                        sg["eaten"] += 1
            for c in self.coin_l[:]:
                if suck(c, 1.3) < 8:
                    self.coin_l.remove(c)
                    self.coins += 1
            if self.boss:
                self.hurt_boss(self.boss["max"] * 0.05 * dt)
            if sg["t"] >= sg["dur"]:                   # suy sup -> no
                self.sing = None
                self.fx.spawn("explosion", cx, cy, 1.0)
                self.fx.spawn("blast", cx, cy + 6, 0.8)
                self.spark(cx, cy, rgb(220, 150, 255), 40, 240)
                self.flash, self.flash_col = 0.8, rgb(220, 160, 255)
                self.shake = 0.9
                self.ebul.clear()
                for e in self.enemies:
                    self.kill_enemy(e)
                if self.boss:
                    self.hurt_boss(max(8, self.boss["max"] * 0.1))
                self.pop(cx - 30, cy - 30, f"NUỐT {sg['eaten']} MỤC TIÊU!", rgb(230, 180, 255))

    def draw_ult_aura(self, f):
        t = self.t
        if self.drill_t > 0:
            L = 22 + 4 * math.sin(t * 40)
            pts = np.array([(SHIP_X + 13, self.sy - 7), (SHIP_X + 13 + L, self.sy), (SHIP_X + 13, self.sy + 7)], np.int32)
            cv2.fillPoly(f, [pts], rgb(255, 150, 50))
            pts2 = np.array([(SHIP_X + 14, self.sy - 3), (SHIP_X + 10 + L, self.sy), (SHIP_X + 14, self.sy + 3)], np.int32)
            cv2.fillPoly(f, [pts2], rgb(255, 240, 180))
            for i in range(4):
                xx = SHIP_X + 14 + ((t * 120 + i * 7) % L)
                cv2.line(f, (int(xx), int(self.sy) - 6), (int(xx) + 3, int(self.sy) + 6), rgb(255, 255, 255), 1)
        if self.phoenix_t > 0 and self.ult_fire is None:
            flap = math.sin(t * 9) * 5
            for sgn in (-1, 1):
                pts = [(SHIP_X + 4, self.sy + sgn * 3)]
                for i in range(1, 7):
                    pts.append((SHIP_X + 4 - i * 4, self.sy + sgn * (3 + i * 3.2 + flap * i / 6)))
                P = np.array(pts, np.int32)
                cv2.polylines(f, [P], False, rgb(255, 120, 30), 3)
                cv2.polylines(f, [P], False, rgb(255, 230, 120), 1)
        for p in self.pfire:
            x, y = int(p["x"]), int(p["y"])
            cv2.circle(f, (x, y), 5, rgb(255, 110, 30), -1)
            cv2.circle(f, (x, y), 3, rgb(255, 230, 120), -1)
            cv2.line(f, (x, y), (int(x - p["vx"] * 0.06), int(y - p["vy"] * 0.06)), rgb(255, 160, 50), 2)

    def draw_ult_big(self, big, dx, dy):
        """Hieu ung ULT ve o do phan giai man hinh (min hon)."""
        for u in self.ult_fx:
            if u["k"] == "ring":
                r = int(u["t"] * 900)
                th = max(1, int(10 * (1 - u["t"])))
                cv2.circle(big, ((SHIP_X + dx) * S, int((self.sy + dy) * S)), r, rgb(120, 230, 255), th, cv2.LINE_AA)
                cv2.circle(big, ((SHIP_X + dx) * S, int((self.sy + dy) * S)), max(1, r - 18), rgb(230, 250, 255), 1, cv2.LINE_AA)
            elif u["k"] == "quake":
                for i in range(6):
                    y = int((CEIL_Y + (FLOOR_Y - CEIL_Y) * (i + 0.5) / 6) * S)
                    x = int(u["t"] * 1100) - i * 40
                    cv2.line(big, (x - 120, y), (x, y), rgb(255, 200, 120), 3, cv2.LINE_AA)
        sg = self.sing
        if sg:
            cx, cy = int((sg["x"] + dx) * S), int((sg["y"] + dy) * S)
            grow = min(1.0, sg["t"] / 0.4) * (1.0 if sg["t"] < sg["dur"] - 0.3 else max(0.2, (sg["dur"] - sg["t"]) / 0.3))
            R = int(46 * grow)
            ov = big.copy()
            cv2.circle(ov, (cx, cy), int(R * 2.4), rgb(120, 40, 200), -1, cv2.LINE_AA)
            cv2.addWeighted(ov, 0.25, big, 0.75, 0, big)
            for i in range(5):
                a0 = sg["t"] * (3 + i) * 60 + i * 70
                cv2.ellipse(big, (cx, cy), (int(R * (1.2 + i * 0.28)), int(R * (0.45 + i * 0.1))), -18,
                            a0 % 360, a0 % 360 + 250, rgb(230, 150 - i * 15, 255), 2, cv2.LINE_AA)
            cv2.circle(big, (cx, cy), R, rgb(255, 210, 255), 2, cv2.LINE_AA)
            cv2.circle(big, (cx, cy), max(1, R - 3), (8, 2, 10), -1, cv2.LINE_AA)

    def draw_cine(self, big):
        """Doan phim ngan khi kich hoat ULT (ve truc tiep tren khung hinh, khoang 1.9 giay)."""
        c = self.cine
        t, k = c["t"], c["k"]
        info = ULT_INFO[k]
        col = rgb(*info["col"])
        H, W = big.shape[:2]
        a = min(1.0, t / 0.15)
        tint = np.full_like(big, (col[0] // 7, col[1] // 7, col[2] // 7))
        cv2.addWeighted(big, 1 - 0.78 * a, tint, 0.78 * a, 0, big)
        rnd = random.Random(k * 7 + 1)
        for i in range(52):                                       # vet toc do
            y = rnd.randint(0, H)
            L = rnd.randint(40, 180)
            sp_ = rnd.uniform(900, 1700)
            x = int((rnd.uniform(0, W + 400) - t * sp_) % (W + 400)) - 200
            cv2.line(big, (x, y), (x + L, y), col if i % 3 else (255, 255, 255), rnd.choice((1, 1, 2, 3)), cv2.LINE_AA)
        cx, cy = int(W * 0.3), int(H * 0.6)
        rr = 40 + 320 * min(1.0, t / 0.5)
        for i in range(20):                                       # tia toa tron
            ang = i * 2 * math.pi / 20 + t * 0.9
            p0 = (int(cx + math.cos(ang) * 40), int(cy + math.sin(ang) * 40))
            p1 = (int(cx + math.cos(ang) * rr), int(cy + math.sin(ang) * rr))
            cv2.line(big, p0, p1, col, 2, cv2.LINE_AA)
        if k == 0:                                                # tia dien
            for i in range(6):
                pts, x, y = [], rnd.randint(0, W), 0
                rj = random.Random(int(t * 30) * 13 + i)
                while y < H:
                    pts.append((x, y))
                    x += rj.randint(-26, 26)
                    y += rj.randint(16, 40)
                cv2.polylines(big, [np.array(pts, np.int32)], False, (255, 255, 240), 2, cv2.LINE_AA)
        elif k == 1:                                              # da vang
            for i in range(26):
                x = int((rnd.uniform(0, W) + t * rnd.uniform(-500, 500)) % W)
                y = int((rnd.uniform(0, H) + t * rnd.uniform(150, 400)) % H)
                s_ = rnd.randint(4, 12)
                pts = np.array([(x, y - s_), (x + s_, y), (x, y + s_ * 0.8), (x - s_ * 0.9, y)], np.int32)
                cv2.fillPoly(big, [pts], rgb(150, 120, 100))
                cv2.polylines(big, [pts], True, rgb(255, 170, 80), 1, cv2.LINE_AA)
        elif k == 2:                                              # than lua
            for i in range(60):
                x = int(rnd.uniform(0, W))
                y = int((rnd.uniform(0, H) - t * rnd.uniform(120, 320)) % H)
                cv2.circle(big, (x, y), rnd.randint(1, 4), rgb(255, rnd.randint(120, 230), 60), -1, cv2.LINE_AA)
        else:                                                     # vong xoay hu vo
            for i in range(6):
                rad = int(40 + i * 34 + (t * 120) % 34)
                cv2.ellipse(big, (cx, cy), (rad, int(rad * 0.45)), -15, (t * 200 + i * 60) % 360,
                            (t * 200 + i * 60) % 360 + 220, rgb(220, 140, 255), 2, cv2.LINE_AA)
        spr = self.cine_spr[k]
        if spr is not None:
            h, w = spr.shape[:2]
            if t < 0.55:
                p = 1 - (1 - t / 0.55) ** 3
                x = -w + p * (cx + w)
            elif t < 1.5:
                x = cx + (t - 0.55) * 26
            else:
                x = cx + 25 + ((t - 1.5) / 0.4) ** 2 * 900
            y = cy + math.sin(t * 28) * 2
            for g, ga in ((60, 0.18), (30, 0.35)):
                blit_a(big, spr, x - w / 2 - g * (1.2 if t < 0.55 or t > 1.5 else 0.3), y - h / 2, ga)
            blit_a(big, spr, x - w / 2, y - h / 2)
        bar = int(34 * min(1.0, t / 0.2))
        big[:bar] = (8, 4, 10)
        big[H - bar:] = (8, 4, 10)
        if t > 0.3:
            al = min(1.0, (t - 0.3) / 0.15)
            vtext(big, f"KÍCH HOẠT ULT  ·  TÀU {SHIP_NAMES[k]}", W - 22, 66, 15, (235, 235, 245), anchor="r", alpha=al)
            sz = 38 if t > 0.5 else int(38 + (0.5 - t) / 0.2 * 26)
            vtext(big, info["name"], W - 22, 112, sz, col, bold=True, anchor="r", outline=2, alpha=al)
            vtext(big, info["desc"], W - 22, 140, 16, (255, 255, 255), anchor="r", alpha=al)
            vtext(big, "Cử chỉ: " + info["gesture"], W - 22, H - 44, 14, (210, 215, 240), anchor="r", alpha=al)
        if t < 0.12:
            cv2.addWeighted(big, 1 - (1 - t / 0.12) * 0.8, np.full_like(big, 255), (1 - t / 0.12) * 0.8, 0, big)
        if t > CINE_DUR - 0.25:
            q = min(1.0, (t - (CINE_DUR - 0.25)) / 0.25)
            cv2.addWeighted(big, 1 - q * 0.9, np.full_like(big, 255), q * 0.9, 0, big)

    def damage(self, src_x=SHIP_X, src_y=None):
        if self.inv > 0 or self.over:
            return
        if self.shield > 0:
            self.shield -= 1
            self.shield_hit = 0.45
            self.inv = 1.0
            self.shake = max(self.shake, 0.3)
            self.pop(SHIP_X - 20, self.sy - 26, "KHIÊN ĐỠ ĐÒN!", rgb(140, 220, 255))
            self.fx.spawn("zap", SHIP_X, self.sy, 0.5)
            self.spark(SHIP_X, self.sy, rgb(140, 220, 255), 16, 130)
            return
        self.hp -= 1
        if SFX is not None:
            SFX.play("hurt")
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
            elif k == "turret":
                h["x"] -= sp * dt
                h["flash"] = max(0.0, h["flash"] - dt)
                tgt = math.atan2(self.sy - h["y"], SHIP_X - h["x"])
                if h["tele"] <= 0:
                    da = (tgt - h["aim"] + math.pi) % (2 * math.pi) - math.pi
                    h["aim"] += da * min(1.0, dt * 4)
                h["cd"] -= dt
                if h["cd"] <= 0 and h["tele"] <= 0 and SHIP_X + 40 < h["x"] < GW - 6:
                    h["tele"] = 0.55
                if h["tele"] > 0:
                    h["tele"] -= dt
                    if h["tele"] <= 0:
                        h["cd"] = random.uniform(1.3, 2.0)
                        ca, sa = math.cos(h["aim"]), math.sin(h["aim"])
                        self.ebul.append(dict(x=h["x"] + ca * 9, y=h["y"] + sa * 9, vx=ca * 190, vy=sa * 190, r=3, k="red"))
                        self.fx.spawn("muzzle", h["x"] + ca * 10, h["y"] + sa * 10, 0.3)
            elif k == "shutter":
                h["x"] -= sp * dt
                mid = (CEIL_Y + FLOOR_Y) / 2
                h["gy"] = mid + h["amp"] * math.sin(self.t * h["w"] + h["ph"])
                if h["x"] - 6 < SHIP_X + 12 and h["x"] + 6 > SHIP_X - 12 and self.inv <= 0:
                    top, bot = h["gy"] - h["gh"] / 2, h["gy"] + h["gh"] / 2
                    if sr[1] < top or sr[1] + sr[3] > bot:
                        self.damage()
            elif k == "fall":
                h["t"] += dt
                h["flash"] = max(0.0, h["flash"] - dt)
                if h["state"] == "warn":
                    h["x"] -= sp * dt
                    if h["t"] > 0.8:
                        h["state"] = "fly"
                else:
                    h["x"] += (h["vx"] - sp * 0.4) * dt
                    h["y"] += h["vy"] * dt
                    self.parts.append([h["x"] + 3, h["y"] - 3, 30, -30, 0.25, 0.25, rgb(255, 190, 90), 0.0])
                    if self.inv <= 0 and rect_hit(sr, (h["x"] - 4, h["y"] - 4, 8, 8)):
                        self.fx.spawn("explosion", h["x"], h["y"], 0.3)
                        h["dead"] = True
                        self.damage()
                    elif h["y"] > FLOOR_Y - 3:
                        self.fx.spawn("explosion", h["x"], FLOOR_Y - 5, 0.25)
                        h["dead"] = True
            elif k == "ore":
                h["x"] -= sp * dt
                h["flash"] = max(0.0, h["flash"] - dt)
                cx = max(sr[0], min(h["x"], sr[0] + sr[2]))
                cy = max(sr[1], min(h["y"], sr[1] + sr[3]))
                if self.inv <= 0 and (h["x"] - cx) ** 2 + (h["y"] - cy) ** 2 < (h["r"] - 1) ** 2:
                    self.damage()
            elif k == "fireball" and h.get("drone"):
                h["flash"] = max(0.0, h["flash"] - dt)
                h["x"] -= (sp * 0.4 + h["vx"]) * dt
                if (h["vy"] > 0 and h["y"] > h["ty"]) or (h["vy"] < 0 and h["y"] < h["ty"]):
                    h["vy"] -= h["vy"] * min(1.0, 3.0 * dt)              # keo len, bay ngang
                    h["vx"] = min(140.0, h["vx"] + 90 * dt)
                h["y"] += h["vy"] * dt
                if random.random() < 0.6:
                    self.parts.append([h["x"] + 7, h["y"] - 2, 30, random.uniform(-8, 8), 0.25, 0.25, rgb(255, 80, 50), 0.0])
                if self.inv <= 0 and math.hypot(h["x"] - SHIP_X, h["y"] - self.sy) < 12:
                    self.fx.spawn("explosion", h["x"], h["y"], 0.35)
                    h["dead"] = True
                    self.damage()
                if h["x"] < -20:
                    h["dead"] = True
            elif k == "fireball":
                h["flash"] = max(0.0, h["flash"] - dt)
                h["x"] -= (sp + h["vx"]) * dt
                h["vy"] += 170 * dt
                h["y"] += h["vy"] * dt
                if h["y"] > FLOOR_Y - h["r"]:
                    h["y"], h["vy"] = FLOOR_Y - h["r"], -random.uniform(160, 200)
                    self.spark(h["x"], FLOOR_Y - 2, rgb(255, 170, 60), 5, 60, 0.4, 100.0)
                if h["y"] < CEIL_Y + h["r"]:
                    h["y"], h["vy"] = CEIL_Y + h["r"], abs(h["vy"])
                if random.random() < 0.9:
                    self.parts.append([h["x"] + 4, h["y"] + random.uniform(-3, 3), 30, random.uniform(-10, 10), 0.3, 0.3,
                                       rgb(255, random.randint(120, 210), 40), 0.0])
                if self.inv <= 0 and math.hypot(h["x"] - SHIP_X, h["y"] - self.sy) < h["r"] + 5:
                    self.fx.spawn("explosion", h["x"], h["y"], 0.35)
                    h["dead"] = True
                    self.damage()
            elif k == "pulsar":
                h["t"] += dt
                h["flash"] = max(0.0, h["flash"] - dt)
                h["x"] -= sp * 0.75 * dt
                h["a"] += h["w"] * dt * (1.0 if h["t"] > 0.9 else 0.3)
                if h["t"] > 0.9 and self.inv <= 0 and not h.get("dead"):
                    dxs, dys = SHIP_X - h["x"], self.sy - h["y"]
                    for sg in (1, -1):
                        ux, uy = math.cos(h["a"]) * sg, math.sin(h["a"]) * sg
                        along = dxs * ux + dys * uy
                        if 8 < along < 320 and abs(-dxs * uy + dys * ux) < 4.5:
                            self.damage()
                            break
                    if math.hypot(dxs, dys) < 9:
                        self.damage()
            elif k == "rift":
                h["t"] += dt
                if h["state"] == "warn" and h["t"] > 1.15:
                    h["state"], h["t"] = "open", 0.0
                    self.shake = max(self.shake, 0.35)
                elif h["state"] == "open":
                    if self.inv <= 0 and seg_dist(SHIP_X, self.sy, h["a"][0], h["a"][1], h["b"][0], h["b"][1]) < 6:
                        self.damage()
                    if h["t"] > 0.7:
                        h["state"] = "done"
            elif k == "tornado":
                h["t"] += dt
                h["x"] -= (sp + 45) * dt
                h["y"] += math.sin(h["t"] * 2.4 + h["ph"]) * 40 * dt
                if random.random() < 0.5:
                    self.parts.append([h["x"] + random.uniform(-6, 6), h["y"] + 20, random.uniform(-20, 20), -40, 0.4, 0.4,
                                       rgb(255, 170, 60), 0.0])
                if self.inv <= 0 and abs(h["x"] - SHIP_X) < 11 and abs(h["y"] - self.sy) < 22:
                    self.damage()
            elif k == "warp":
                h["x"] -= sp * dt
                if not h["got"] and abs(h["x"] - SHIP_X) < 9 and abs(h["y"] - self.sy) < 10:
                    h["got"] = True
                    self.add_energy(22)
                    self.coins += 10
                    self.fx.spawn("portal", h["x"], h["y"], 0.5)
                    self.flash, self.flash_col = 0.35, rgb(200, 140, 255)
                    self.pop(SHIP_X - 20, self.sy - 28, "WARP! +22 năng lượng", rgb(220, 170, 255))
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
                    if h["t"] >= FLASH_FUSE - FLASH_WINDOW and self.eyes_closed:
                        h["shut"] = True                            # nham mat trong cua so cuoi la du (khong can nham dung luc no)
                    while h["beeps"] < len(FLASH_BEEPS) and h["t"] >= FLASH_BEEPS[h["beeps"]]:
                        beep(1760 if h["beeps"] == len(FLASH_BEEPS) - 1 else 880, 90)
                        h["beeps"] += 1
                    if h["t"] >= FLASH_FUSE:
                        h["state"], h["t"] = "boom", 0.0
                        self.flash_boom(h)
                    else:
                        late = h["t"] > FLASH_FUSE - FLASH_WINDOW
                        if h.get("shut"):
                            self.prompt = ("ĐÃ NHẮM MẮT! GIỮ YÊN", 0.15, rgb(120, 255, 160), "đợi tiếng 'ting' rồi mở mắt")
                        else:
                            self.prompt = ("NHẮM MẮT!!" if late else "BOM FLASH! CHUẨN BỊ NHẮM MẮT", 0.15,
                                           rgb(255, 90, 90) if late else rgb(255, 220, 90),
                                           "nghe bíp nhanh = nhắm mắt   |   nghe 'ting' = mở mắt")
                else:
                    h["t"] += dt
                    if h["t"] >= FLASH_SAFE and not h.get("ding"):
                        h["ding"] = True
                        beep(1320, 160)
                        self.prompt = ("MỞ MẮT!", 0.8, rgb(120, 255, 160), "")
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
                        f"hô '{NATO_NAME[h['letter']]}' (hoặc phím 1/2/3) - càng sát tường càng nhiều điểm"
                    self.prompt = (f"HÔ: {h['letter']}", 0.15, rgb(120, 230, 255), hint)
                    L = self.letter_in
                    if L and h["wcd"] <= 0:
                        if L == h["letter"]:
                            if p > 0.67:
                                tag, xu, en, col = "HOÀN HẢO!", 25, 30, rgb(255, 225, 90)
                            elif p > 0.34:
                                tag, xu, en, col = "TỐT!", 12, 18, rgb(150, 255, 150)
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
                        self.pop(SHIP_X - 6, self.sy - 26, "HẾT GIỜ!", rgb(255, 120, 120))
                        self.damage()
                        self.gate_break(h)
        self.hazards = [h for h in self.hazards if not (
            (h["k"] == "zap" and h["x"] < -60) or (h["k"] == "missile" and h.get("state") == "fly" and h["x"] < -40)
            or (h["k"] == "laser" and h["state"] == "done") or (h["k"] == "rock" and h["x"] < -30)
            or (h["k"] == "meteor" and (h["x"] < -20 or h["y"] > GH + 10 and h["state"] == "fly"))
            or (h["k"] == "geyser" and (h["state"] == "done" or h["x"] < -30)) or (h["k"] == "bhole" and h["x"] < -90)
            or (h["k"] == "wall" and h["x"] < -20) or (h["k"] == "flash" and h["state"] == "done")
            or (h["k"] == "gate" and h["x"] < -30) or h.get("dead")
            or (h["k"] in ("turret", "shutter", "ore", "warp", "fireball", "fall", "tornado", "pulsar") and h.get("x", 0) < -30)
            or (h["k"] == "rift" and h["state"] == "done"))]
        sg = self.surge
        if sg:                                              # song dung nham dang len
            sg["t"] += dt
            T = sg["t"]
            lv = 0.0 if T < 1.4 else min(1.0, (T - 1.4) / 0.5) if T < 4.1 else max(0.0, 1 - (T - 4.1) / 0.5)
            sg["h"] = lv * sg["top"]
            if T < 1.4:
                self.prompt = ("SÓNG DUNG NHAM!", 0.15, rgb(255, 120, 60), "bay lên cao, nham thạch sắp dâng lên")
            if sg["h"] > 2 and self.inv <= 0 and self.sy + 4 > FLOOR_Y - sg["h"]:
                self.damage()
            if T > 4.7:
                self.surge = None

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
        self.dying = None
        self.hazards, self.enemies, self.ebul, self.coin_l, self.items, self.chunks = [], [], [], [], [], []
        self.phase, self.phase_t, self.warp = "run", 0.0, 0.0
        self.coin_burst = False
        self.gate_hold, self.tscale = False, 1.0
        self.stage += 1
        self.stage_end = self.meters + STAGE_M
        self.next_spawn = self.scroll + 330
        self.card_t = 4.5
        self.surge, self.sing, self.pfire = None, None, []
        self.lanes, self.bands = [], []
        self.drill_t = self.phoenix_t = 0.0
        self.fx.spawn("warpin", SHIP_X, self.sy, 0.55)
        self.amb_init()

    def skip_to_boss(self):
        """Phim B (de test): nhay thang toi boss cua man hien tai."""
        if self.phase == "run":
            self.scroll = max(self.scroll, (self.stage_end - 4) * 28)

    def flash_boom(self, h):
        beep(160, 260)
        if not self.bomb_spr:
            self.fx.spawn("blast", h["x"], h["y"], 0.7)
        if self.eyes_closed or h.get("shut"):
            self.add_energy(20)
            self.safe_blinks += 1
            self.pop(SHIP_X - 10, self.sy - 26, "NHẮM MẮT TỐT! +20", rgb(120, 255, 160))
            self.flash, self.flash_col = 0.25, (255, 255, 255)
        else:
            self.blind = 2.6
            self.flash, self.flash_col = 1.0, (255, 255, 255)
            self.shake = max(self.shake, 0.4)
            self.pop(SHIP_X - 10, self.sy - 26, "BỊ CHOÁNG!", rgb(255, 255, 255))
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
        if e["k"] in MOBS and (e["k"] not in ("raider", "wisp") or "max" in e):
            w, h = MOBS[e["k"]]["box"]
            return (e["x"] - w / 2, e["y"] - h / 2, w, h)
        w, h = {"fighter": (26, 12), "raider": (32, 18), "wisp": (20, 12), "wraith": (26, 16)}[e["k"]]
        return (e["x"] - w / 2, e["y"] - h / 2, w, h)

    def enemy_solid(self, e):
        return not (e["k"] in ("wraith", "phantom") and (e["t"] % 2.7) < 1.0)

    def update_enemies(self, dt, sp):
        if self.flash_active:
            for e in self.enemies:
                e["cd"] = max(e["cd"], 0.6)
        for e in self.enemies:
            k = e["k"]
            e["t"] += dt
            e["flash"] = max(0, e["flash"] - dt)
            e["cd"] -= dt
            if "max" in e and k in MOBS:
                self.update_mob(e, MOBS[k], dt, sp)
            elif k == "fighter":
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
        d = MOBS.get(e["k"]) if "max" in e else None
        if d is not None:
            big_ = d["move"] == "heavy" or e["k"] == "crusher"
            ghost = e["k"] in ("phantom", "eye", "levi")
            self.fx.spawn("poof" if ghost else "explosion", e["x"], e["y"], 0.7 if big_ else 0.4)
            if big_:
                self.fx.spawn("blast", e["x"], e["y"] + 6, 0.5)
                self.shake = max(self.shake, 0.4)
            self.spark(e["x"], e["y"], rgb(200, 140, 255) if ghost else rgb(255, 150, 70), 18 if big_ else 10, 140)
            if not silent:
                self.add_energy(d["en"])
                for i in range(d["coins"]):
                    self.coin_l.append(dict(x=e["x"] + (i % 4) * 11, y=e["y"] + random.uniform(-10, 10), ph=i * 3))
            return
        self.fx.spawn("poof" if e["k"] == "wraith" else "explosion", e["x"], e["y"], 0.5 if e["k"] == "wraith" else 0.32)
        self.spark(e["x"], e["y"], rgb(255, 150, 70) if e["k"] != "wraith" else rgb(200, 140, 255), 10, 120)
        if not silent:
            self.add_energy(10 if e["k"] != "raider" else 14)
            for i in range(3 if e["k"] != "raider" else 5):
                self.coin_l.append(dict(x=e["x"] + i * 12, y=e["y"] + random.uniform(-6, 6), ph=i * 3))

    # --- dan
    def update_ebul(self, dt):
        sr = self.ship_rect()
        for b in self.ebul[:]:
            if "life" in b:
                b["life"] -= dt
                if b["life"] <= 0:
                    b["x"] = -999
                    self.fx.spawn("darkboom", b["x0"] if "x0" in b else b.get("lx", 0), b.get("ly", 0), 0.35)
                    self.ring(b["lx"], b["ly"], b.get("burst", 8), 95, "pellet", random.uniform(0, 1))
                    continue
            if b.get("shatter") and b["y"] > FLOOR_Y - 6 and b["vy"] > 0:
                b["x"] = -999
                self.fx.spawn("dirt", b["lx"], FLOOR_Y - 10, 0.4)
                for i in range(5):
                    ang = -math.pi * (0.15 + 0.7 * i / 4)
                    self.ebul.append(dict(x=b["lx"], y=FLOOR_Y - 8, vx=math.cos(ang) * 110 - 30, vy=math.sin(ang) * 110,
                                          r=3, k="shard", g=150.0))
                continue
            b["lx"], b["ly"] = b["x"], b["y"]
            b["vy"] += b.get("g", 0.0) * dt
            b["x"] += b["vx"] * dt
            b["y"] += b["vy"] * dt
            if b.get("pull") and self.inv <= 0:
                d_ = math.hypot(b["x"] - SHIP_X, b["y"] - self.sy)
                if d_ < 46:
                    self.sy += (b["y"] - self.sy) / max(d_, 1) * 30 * dt
            if self.inv <= 0 and rect_hit(sr, (b["x"] - b["r"], b["y"] - b["r"], b["r"] * 2, b["r"] * 2)):
                b["x"] = -999
                self.damage()
        self.ebul = [b for b in self.ebul if -20 < b["x"] < GW + 60 and -60 < b["y"] < GH + 20]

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
            elif h["k"] == "turret":
                targets.append(("misc", h, (h["x"] - 7, h["y"] - 7, 14, 14)))
            elif h["k"] == "ore":
                targets.append(("misc", h, (h["x"] - h["r"], h["y"] - h["r"], h["r"] * 2, h["r"] * 2)))
            elif h["k"] == "fall" and h["state"] == "fly":
                targets.append(("misc", h, (h["x"] - 5, h["y"] - 5, 10, 10)))
            elif h["k"] == "fireball":
                targets.append(("misc", h, (h["x"] - 7, h["y"] - 7, 14, 14)))
            elif h["k"] == "pulsar" and not h.get("dead"):
                targets.append(("misc", h, (h["x"] - 7, h["y"] - 7, 14, 14)))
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
                elif kind == "misc":
                    obj["hp"] -= 1
                    obj["flash"] = 0.07
                    if obj["hp"] <= 0:
                        self.destroy_misc(obj)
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
        self.subtitle = (f"{STAGES[k]['boss']}: {BOSS_LINE[k]}", 4.5, rgb(*STAGES[k]["accent"]))
        self.hazards = [h for h in self.hazards if h["k"] in ("missile", "zap")]

    def boss_rect(self):
        b = self.boss
        w, h = {"sentry": (58, 56), "maw": (70, 62), "wyrm": (52, 50), "seer": (62, 54)}[b["kind"]]
        return (b["x"] - w / 2, b["y"] - h / 2, w, h)

    def hurt_boss(self, dmg):
        b = self.boss
        if not b or b["state"] == "enter":
            return
        b["hp"] -= dmg
        b["flash"] = 0.06
        if b.get("hitcd", 0) <= 0:
            b["hitanim"], b["hitcd"] = 0.28, 2.2
        self.dmg_acc += dmg
        if not b["phase2"] and b["hp"] < b["max"] * 0.5:
            b["phase2"] = True
            self.shake = 0.7
            self.banner = ("BOSS NỔI GIẬN!", 1.6)
            self.fx.spawn("implode", b["x"], b["y"], 1.4)
            self.fx.spawn("darkboom" if b["kind"] == "seer" else "bigblast", b["x"], b["y"], 0.9)
            self.fx.spawn("rune", b["x"], b["y"] + 30, 2.0)
            self.ebul.clear()
            self.flash, self.flash_col = 0.6, rgb(255, 200, 150)
            b["atk"], b["cool"] = None, 1.2
            b["hitanim"] = 0.9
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
        b["hitcd"] = b.get("hitcd", 0) - dt
        b["hitanim"] = max(0.0, b.get("hitanim", 0) - dt)
        k = b["kind"]
        tx = GW - 68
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
        sr = self.ship_rect()
        b["gong"] = max(0.0, b.get("gong", 0.0) - dt * 2)
        if b["kind"] == "wyrm":
            b["hist"].insert(0, (b["x"], b["y"]))
            b["hist"] = b["hist"][:140]
        self.boss_move(b, dt)
        self.boss_attack(b, dt)
        a = b.get("atk")
        if self.inv <= 0 and rect_hit(sr, self.boss_rect()) and (k != "maw" or (a and a["n"] == "charge" and a.get("ph") == "dash")):
            self.damage()

    # ================================================================ chieu thuc boss
    def boss_move(self, b, dt):
        a = b.get("atk")
        if a and a.get("lock"):
            return
        k, t, tx = b["kind"], b["t"], GW - 68
        if k == "sentry":
            ty = self.sy
            sp_ = 34
        elif k == "maw":
            ty, sp_ = GH / 2 + 34 * math.sin(t * 0.9), 60
        elif k == "wyrm":
            tx, ty, sp_ = GW - 112 + 30 * math.sin(t * 0.75), GH / 2 + 38 * math.sin(t * 1.25 + 1), 90
        else:
            tx, ty, sp_ = GW - 68 + 6 * math.sin(t * 0.6), GH / 2 + 36 * math.sin(t * 0.8), 60
        b["x"] += max(-120, min(120, (tx - b["x"]) * 2.0)) * dt
        b["y"] += max(-sp_, min(sp_, (ty - b["y"]) * 1.6)) * dt

    def boss_attack(self, b, dt):
        k, p2 = b["kind"], b["phase2"]
        rate = 1.3 if p2 else 1.0
        a = b.get("atk")
        if a is None:
            b["cool"] = b.get("cool", 1.0) - dt * rate
            if b["cool"] <= 0:
                base, extra = BOSS_ATK[k]
                pool = base + (extra * 2 if p2 else [])
                name = random.choice([n for n in pool if n != b.get("last")])
                b["atk"], b["last"] = dict(n=name, t=0.0, step=0), name
                self.pop(min(b["x"] - 70, GW - 130), max(44, b["y"] - 42), ATK_NAME[name] + "!", rgb(255, 230, 140))
            elif random.random() < dt * (0.9 if p2 else 0.5):     # dan le giua hai chieu
                self.boss_aim(b, 1, 0, 120, {"sentry": "laser", "maw": "shard", "wyrm": "fire", "seer": "pellet"}[k], 3)
            return
        a["t"] += dt * (1.12 if p2 else 1.0)
        if getattr(self, "atk_" + a["n"])(b, a, dt):
            b["atk"] = None
            b["cool"] = random.uniform(0.8, 1.4)

    def at(self, a, tt):
        """True dung 1 lan khi thoi gian chieu vuot qua tt."""
        key = "_" + str(tt)
        if a["t"] >= tt and key not in a:
            a[key] = True
            return True
        return False

    def lane(self, y, warn, dur, kind, h=8, x0=None, ang=None, ox=0.0, oy=0.0):
        self.lanes.append(dict(y=y, t=0.0, warn=warn, dur=dur, kind=kind, h=h, x0=x0 if x0 is not None else GW, ang=ang,
                               ox=ox, oy=oy, fired=False))

    def band(self, x, top, h, warn, dur, kind):
        self.bands.append(dict(x=x, top=top, h=h, t=0.0, warn=warn, dur=dur, kind=kind, fired=False))

    def ring(self, x, y, n, spd, k, off=0.0, r=3):
        for i in range(n):
            ang = off + i * 2 * math.pi / n
            self.ebul.append(dict(x=x, y=y, vx=math.cos(ang) * spd, vy=math.sin(ang) * spd, r=r, k=k))

    # ---- SENTRY CORE
    def atk_burst(self, b, a, dt):
        for tt in (0.35, 0.7, 1.05, 1.4):
            if self.at(a, tt):
                self.boss_aim(b, 5 if b["phase2"] else 3, 0.2, 150, "laser", 3)
                self.fx.spawn("muzzle", b["x"] - 30, b["y"], 0.8)
                b["gong"] = 1.0
        return a["t"] > 1.8

    def atk_missiles(self, b, a, dt):
        if self.at(a, 0.0):
            self.fx.spawn("charge", b["x"], b["y"], 0.8)
            b["gong"] = 1.0
        if self.at(a, 0.6):
            for i in range(4 if b["phase2"] else 3):
                self.hazards.append(dict(k="missile", t=-i * 0.38, y=self.sy, state="warn", x=GW + 12, locked=False))
        return a["t"] > 1.2

    def atk_storm(self, b, a, dt):
        if self.at(a, 0.0):
            self.fx.spawn("charge", b["x"], b["y"], 1.0)
            slots = [CEIL_Y + 14 + i * (FLOOR_Y - CEIL_Y - 28) / 4 for i in range(5)]
            safe = random.randrange(5)
            hit = [y for i, y in enumerate(slots) if i != safe]
            random.shuffle(hit)
            for n, y in enumerate(hit[:4 if b["phase2"] else 3]):
                self.lane(y, 1.0 + n * 0.12, 0.55, "chain", 7, x0=b["x"] - 30)
            self.prompt = ("BÃO SÉT!", 1.2, rgb(150, 230, 255), "tránh các làn sáng đỏ")
        return a["t"] > 2.0

    def atk_spiral(self, b, a, dt):
        a["lock"] = True
        b["gong"] = 0.6
        a["e"] = a.get("e", 0.0) + dt
        while a["e"] > 0.1:
            a["e"] -= 0.1
            for o in (0, math.pi):
                ang = a["t"] * 3.2 + o
                self.ebul.append(dict(x=b["x"], y=b["y"], vx=math.cos(ang) * 105, vy=math.sin(ang) * 105, r=3, k="zap"))
        if self.at(a, 0.0):
            self.fx.spawn("lball", b["x"], b["y"], 1.4, dur=2.6, loop=True)
        return a["t"] > 2.6

    def atk_megabeam(self, b, a, dt):
        if a["t"] < 1.1:
            b["y"] += max(-50, min(50, (self.sy - b["y"]) * 2.5)) * dt
            b["gong"] = a["t"]
            if self.at(a, 0.0):
                self.fx.spawn("charge", b["x"] - 20, b["y"], 1.3)
                self.prompt = ("PHÁO PLASMA!", 1.0, rgb(255, 120, 120), "né khỏi đường ngắm")
        else:
            a["lock"] = True
        if self.at(a, 1.1):
            self.lane(b["y"], 0.0, 0.9, "beam", 11, x0=b["x"] - 30)
            self.shake = max(self.shake, 0.6)
            for x in range(int(b["x"]) - 40, 0, -50):
                self.fx.spawn("lball", x, b["y"], 0.8)
        if a["t"] < 1.1 and int(a["t"] * 16) % 2 == 0:
            a["aimy"] = b["y"]
        return a["t"] > 2.2

    # ---- ROCK BEHEMOTH
    def atk_boulders(self, b, a, dt):
        for n, tt in enumerate((0.4, 0.9, 1.4) + ((1.9,) if b["phase2"] else ())):
            if self.at(a, tt):
                T, g = 1.25, 170.0
                tx = SHIP_X + random.uniform(-10, 40)
                ty = self.sy + random.uniform(-14, 14)
                x0, y0 = b["x"] - 30, b["y"] - 20
                self.ebul.append(dict(x=x0, y=y0, vx=(tx - x0) / T, vy=(ty - y0) / T - 0.5 * g * T, g=g, r=6, k="boulder",
                                      shatter=True))
                b["gong"] = 1.0
        return a["t"] > 2.2

    def atk_charge(self, b, a, dt):
        a["lock"] = True
        tx = GW - 52
        ph = a.get("ph", "tele")
        if ph == "tele":
            if self.at(a, 0.0):
                a["ty"] = self.sy
                self.fx.spawn("warn", GW - 18, a["ty"], 0.5, dur=1.0)
                self.fx.spawn("dirt", b["x"] + 20, b["y"] + 20, 0.6)
            b["y"] += (a["ty"] - b["y"]) * min(1, dt * 6)
            b["x"] = tx + random.uniform(-1.5, 1.5)
            b["gong"] = 1.0
            if a["t"] > 0.9:
                a["ph"], a["t0"] = "dash", a["t"]
        elif ph == "dash":
            b["x"] -= 400 * dt
            if random.random() < 0.7:
                self.spark(b["x"] + 30, b["y"] + random.uniform(-20, 20), rgb(200, 160, 120), 2, 80, 0.4)
            if b["x"] < SHIP_X + 30 or a["t"] - a["t0"] > 0.95:
                a["ph"], a["t1"] = "hit", a["t"]
                self.shake = 0.9
                self.fx.spawn("quake", b["x"], FLOOR_Y - 6, 1.0)
                self.fx.spawn("dirt", b["x"], b["y"], 0.7)
                self.fx.spawn("blast", b["x"] - 14, b["y"], 0.8)
                self.ring(b["x"], b["y"], 10 if b["phase2"] else 7, 90, "shard")
        elif ph == "hit":                                   # va cham: dung lai
            if a["t"] - a["t1"] > 0.45:
                a["ph"], a["t1"] = "back", a["t"]
        else:
            b["x"] += (tx - b["x"]) * min(1, dt * 2.0)
            if abs(b["x"] - tx) < 3:
                return True
        return False

    def atk_spikes(self, b, a, dt):
        if self.at(a, 0.0):
            self.fx.spawn("quake", b["x"], FLOOR_Y - 6, 1.2)
            self.shake = max(self.shake, 0.6)
            b["gong"] = 1.0
            xs = list(range(int(b["x"]) - 34, 20, -26))
            for n, x in enumerate(xs):
                self.band(x, False, 46, 0.45 + n * 0.13, 0.55, "spike")
                if b["phase2"]:
                    self.band(x - 13, True, 40, 0.75 + n * 0.13, 0.55, "spike")
            self.prompt = ("GAI ĐÁ!", 1.0, rgb(255, 190, 120), "bay ra giữa màn hình")
        return a["t"] > 2.0

    def atk_meteors(self, b, a, dt):
        if self.at(a, 0.0):
            self.fx.spawn("quake", GW / 2, CEIL_Y + 4, 1.4, vflip=True)
            self.shake = max(self.shake, 0.5)
            for i, xx in enumerate(sorted(random.sample(range(SHIP_X - 10, GW - 30, 14), 9))):
                fire = b["kind"] == "wyrm"
                self.hazards.append(dict(k="fall", x=float(xx), y=float(CEIL_Y + 2), t=-0.16 * i, state="warn",
                                         vx=-random.uniform(20, 60), vy=random.uniform(140, 180), hp=1, flash=0.0,
                                         spr="fire" if fire else "meteor"))
        return a["t"] > 1.8

    def atk_rockwall(self, b, a, dt):
        if self.at(a, 0.0):
            n = 7
            gap = random.randrange(1, n - 2)
            for i in range(n):
                if i in (gap, gap + 1):
                    continue
                y = CEIL_Y + 8 + i * (FLOOR_Y - CEIL_Y - 16) / (n - 1)
                self.hazards.append(dict(k="rock", x=b["x"] - 30, y=y, r=8, hp=3, vx=70, vy=0.0, seed=random.randrange(1000)))
            self.fx.spawn("dirt", b["x"] - 30, GH / 2, 0.9)
            self.shake = 0.5
        return a["t"] > 1.0

    # ---- PYROCLASTIC WYRM
    def mouth(self, b):
        return b["x"] - 28, b["y"] - 8

    def atk_breath(self, b, a, dt):
        a["lock"] = True
        mx, my = self.mouth(b)
        if a["t"] < 0.7:
            b["y"] += max(-60, min(60, (self.sy + 8 - b["y"]) * 3)) * dt
            b["gong"] = 1.0
            if self.at(a, 0.0):
                self.fx.spawn("charge", mx, my, 0.7)
        else:
            a["e"] = a.get("e", 0.0) + dt
            base = math.atan2(self.sy - my, SHIP_X - mx)
            while a["e"] > 0.045:
                a["e"] -= 0.045
                ang = base + math.sin(a["t"] * 5) * 0.38
                self.ebul.append(dict(x=mx, y=my, vx=math.cos(ang) * 175, vy=math.sin(ang) * 175, r=4, k="fire"))
            if int(a["t"] * 4) != a.get("bf"):
                a["bf"] = int(a["t"] * 4)
                self.fx.spawn("breath", mx - 34, my, 1.3, flip=True)
            self.shake = max(self.shake, 0.15)
        return a["t"] > (2.3 if b["phase2"] else 2.0)

    def atk_pillars(self, b, a, dt):
        if self.at(a, 0.0):
            b["gong"] = 1.0
            xs = list(range(int(b["x"]) - 40, 16, -24))
            for n, x in enumerate(xs):
                self.band(x, False, 64, 0.5 + n * 0.14, 0.7, "pillar")
                if b["phase2"] and n % 2 == 0:
                    self.band(x - 12, True, 44, 0.9 + n * 0.14, 0.7, "pillar")
            self.prompt = ("CỘT LỬA!", 1.0, rgb(255, 150, 60), "bay lên cao né lửa phun từ sàn")
        return a["t"] > 2.4

    def atk_firerain(self, b, a, dt):
        return self.atk_meteors(b, a, dt)

    def atk_dive(self, b, a, dt):
        a["lock"] = True
        ph = a.get("ph", "tele")
        if ph == "tele":
            if self.at(a, 0.0):
                a["ty"] = self.sy
                self.fx.spawn("warn", GW - 18, a["ty"], 0.5, dur=0.9)
            b["y"] += (a["ty"] - b["y"]) * min(1, dt * 5)
            b["gong"] = 1.0
            if a["t"] > 0.9:
                a["ph"] = "dive"
                self.shake = 0.4
        elif ph == "dive":
            b["x"] -= 420 * dt
            for _ in range(3):
                self.parts.append([b["x"] + random.uniform(0, 30), b["y"] + random.uniform(-20, 20), 60, random.uniform(-20, 20),
                                   0.5, 0.5, rgb(255, random.randint(100, 220), 40), 0.0])
            if random.random() < 0.25:
                self.ebul.append(dict(x=b["x"], y=b["y"], vx=-30, vy=random.choice((-1, 1)) * 90, r=4, k="fire"))
            if b["x"] < SHIP_X + 34 or a["t"] > 2.4:
                a["ph"], a["t1"] = "hit", a["t"]
                self.shake = 0.9
                self.fx.spawn("blast", b["x"] - 14, b["y"], 0.9)
                self.fx.spawn("fring", b["x"], b["y"], 0.9)
                self.ring(b["x"], b["y"], 10 if b["phase2"] else 7, 95, "fire")
        elif ph == "hit":                                   # dam trung roi khung lai
            if a["t"] - a["t1"] > 0.4:
                a["ph"], a["t1"] = "back", a["t"]
        else:
            b["x"] += (GW - 112 - b["x"]) * min(1, dt * 2.0)
            if abs(b["x"] - (GW - 112)) < 4:
                return True
        return False

    def atk_tornado(self, b, a, dt):
        if self.at(a, 0.0):
            for i in range(2):
                self.hazards.append(dict(k="tornado", x=GW + 20 + i * 90, y=random.uniform(CEIL_Y + 30, FLOOR_Y - 30),
                                         ph=random.uniform(0, 6), t=0.0))
            self.ring(b["x"], b["y"], 12, 85, "fire")
            self.fx.spawn("fring", b["x"], b["y"] + 10, 1.0)
        return a["t"] > 1.2

    # ---- OBLIVION SINGULARITY
    def atk_orbs(self, b, a, dt):
        for tt in (0.2, 0.75, 1.3):
            if self.at(a, tt):
                ang = math.atan2(self.sy - b["y"], SHIP_X - b["x"]) + random.uniform(-0.3, 0.3)
                self.ebul.append(dict(x=b["x"] - 20, y=b["y"], vx=math.cos(ang) * 85, vy=math.sin(ang) * 85, r=6, k="hole",
                                      life=1.6, burst=10 if b["phase2"] else 8))
                b["gong"] = 1.0
        return a["t"] > 1.8

    def atk_fanbeam(self, b, a, dt):
        if self.at(a, 0.0):
            base = math.atan2(self.sy - b["y"], SHIP_X - b["x"])
            n = 5 if b["phase2"] else 3
            for i in range(n):
                off = (i - (n - 1) / 2) * 0.22
                self.lane(0, 0.9 + abs(i - (n - 1) / 2) * 0.25, 0.55, "vbeam", 6, ang=base + off, ox=b["x"], oy=b["y"])
            self.fx.spawn("rune", b["x"], b["y"] + 26, 1.4)
            b["gong"] = 1.0
        return a["t"] > 2.2

    def atk_tendrils(self, b, a, dt):
        if self.at(a, 0.0):
            xs = [SHIP_X + random.uniform(-30, 30) for _ in range(2)] + [SHIP_X + random.uniform(40, 200) for _ in range(3)]
            for n, x in enumerate(xs):
                top = n % 2 == 1
                self.band(x, top, 52, 0.8 + n * 0.12, 0.8, "tendril")
            self.prompt = ("XÚC TU!", 1.0, rgb(220, 150, 255), "né vòng ma thuật dưới sàn / trên trần")
        return a["t"] > 2.4

    def atk_pull(self, b, a, dt):
        a["lock"] = True
        if self.at(a, 0.0):
            self.fx.spawn("bholefx", b["x"], b["y"], 1.4, dur=2.6, loop=True)
        if a["t"] < 2.6:
            self.sy += (b["y"] - self.sy) * 1.3 * dt
            self.prompt = ("LỰC HÚT!", 0.15, rgb(220, 150, 255), "bay ngược lại để thoát")
            a["e"] = a.get("e", 0.0) + dt
            while a["e"] > 0.22:
                a["e"] -= 0.22
                self.ring(b["x"], b["y"], 6, 80, "pellet", a["t"] * 2)
            b["gong"] = 0.8
        return a["t"] > 2.8

    def atk_riftstorm(self, b, a, dt):
        for n, tt in enumerate((0.0, 0.5, 1.0)):
            if self.at(a, tt):
                lo, hi = CEIL_Y + 6, FLOOR_Y - 6
                self.hazards.append(dict(k="rift", t=-0.0, state="warn", a=(-10, random.randint(lo, hi)),
                                         b=(GW + 10, random.randint(lo, hi)), seed=random.randrange(999)))
        if self.at(a, 0.0):
            self.fx.spawn("darkboom", b["x"], b["y"], 0.7)
        return a["t"] > 2.6

    # ---- cap nhat / ve don danh
    def update_attacks(self, dt):
        for L in self.lanes:
            L["t"] += dt
            act = L["warn"] <= L["t"] < L["warn"] + L["dur"]
            if act and not L["fired"]:
                L["fired"] = True
                self.shake = max(self.shake, 0.3)
                if L["kind"] == "chain":
                    for x in range(int(L["x0"]) - 50, -40, -100):
                        self.fx.spawn("chain", x, L["y"], 1.0)
            if act and self.inv <= 0:
                if L["ang"] is None:
                    if abs(self.sy - L["y"]) < L["h"] and SHIP_X < L["x0"]:
                        self.damage()
                elif seg_dist(SHIP_X, self.sy, L["ox"], L["oy"], L["ox"] + math.cos(L["ang"]) * 500,
                              L["oy"] + math.sin(L["ang"]) * 500) < L["h"]:
                    self.damage()
        self.lanes = [L for L in self.lanes if L["t"] < L["warn"] + L["dur"]]
        for B in self.bands:
            B["t"] += dt
            if B["t"] < B["warn"] and random.random() < 0.5:
                yb = CEIL_Y if B["top"] else FLOOR_Y
                c = {"spike": rgb(200, 160, 110), "pillar": rgb(255, 150, 50), "tendril": rgb(200, 120, 255)}[B["kind"]]
                self.parts.append([B["x"] + random.uniform(-6, 6), yb, random.uniform(-10, 10),
                                   (30 if B["top"] else -30) * random.uniform(0.5, 1.5), 0.4, 0.4, c, 0.0])
            act = B["warn"] <= B["t"] < B["warn"] + B["dur"]
            if act and not B["fired"]:
                B["fired"] = True
                sc = {"spike": 0.95, "pillar": 0.62, "tendril": 1.2}[B["kind"]]
                self.fx.spawn(B["kind"], B["x"], CEIL_Y if B["top"] else FLOOR_Y + 2, sc, vflip=B["top"],
                              anchor="t" if B["top"] else "b")
                if B["kind"] == "spike":
                    self.spark(B["x"], CEIL_Y if B["top"] else FLOOR_Y, rgb(190, 150, 110), 5, 70, 0.4, 100.0)
            if act and self.inv <= 0 and abs(SHIP_X - B["x"]) < 11:
                if (B["top"] and self.sy - 4 < CEIL_Y + B["h"]) or (not B["top"] and self.sy + 4 > FLOOR_Y - B["h"]):
                    self.damage()
        self.bands = [B for B in self.bands if B["t"] < B["warn"] + B["dur"]]

    def draw_attacks(self, f):
        t = self.t
        for B in self.bands:
            base = CEIL_Y if B["top"] else FLOOR_Y
            sg = 1 if B["top"] else -1
            x = int(B["x"])
            if B["t"] < B["warn"]:
                if int(B["t"] * 10) % 2 == 0:
                    pts = np.array([(x - 6, base), (x + 6, base), (x, base - sg * -1 * 0 + sg * 6)], np.int32)
                    cv2.fillPoly(f, [pts], rgb(255, 70, 60))
                    cv2.line(f, (x - 9, base + sg * 1), (x + 9, base + sg * 1), rgb(255, 120, 80), 1)
            elif B["kind"] == "spike":
                q = min(1.0, (B["t"] - B["warn"]) / 0.12) * min(1.0, (B["warn"] + B["dur"] - B["t"]) / 0.15)
                for dx_, hh, ww in ((-6, 0.7, 5), (0, 1.0, 7), (6, 0.6, 5)):
                    tip = base + sg * B["h"] * hh * q
                    pts = np.array([(x + dx_ - ww, base), (x + dx_ + ww, base), (x + dx_, int(tip))], np.int32)
                    cv2.fillPoly(f, [pts], rgb(120, 100, 90))
                    cv2.polylines(f, [pts], True, rgb(40, 28, 30), 1)
                    cv2.line(f, (x + dx_, int(tip)), (x + dx_ - ww // 2, base), rgb(190, 160, 130), 1)
        for L in self.lanes:
            warn = L["t"] < L["warn"]
            if L["ang"] is None:
                p0, p1 = (int(L["x0"]), int(L["y"])), (0, int(L["y"]))
            else:
                p0 = (int(L["ox"]), int(L["oy"]))
                p1 = (int(L["ox"] + math.cos(L["ang"]) * 500), int(L["oy"] + math.sin(L["ang"]) * 500))
            if warn:
                if L["t"] > 0 and int(L["t"] * (10 + 10 * L["t"] / max(L["warn"], 0.1))) % 2 == 0:
                    cv2.line(f, p0, p1, rgb(255, 70, 70), 1)
                    if L["kind"] in ("beam", "chain"):
                        cv2.line(f, (p0[0], p0[1] - L["h"]), (p1[0], p1[1] - L["h"]), rgb(120, 30, 30), 1)
                        cv2.line(f, (p0[0], p0[1] + L["h"]), (p1[0], p1[1] + L["h"]), rgb(120, 30, 30), 1)
            else:
                col = {"chain": (rgb(80, 160, 255), rgb(220, 245, 255)), "beam": (rgb(255, 60, 90), rgb(255, 220, 230)),
                       "vbeam": (rgb(170, 60, 255), rgb(250, 220, 255))}[L["kind"]]
                k = 1 - (L["t"] - L["warn"]) / L["dur"]
                w = max(2, int(L["h"] * 2 * (0.6 + 0.4 * k)))
                if L["kind"] == "chain":
                    rnd = random.Random(int(t * 30) + int(L["y"]))
                    pts = [(x, int(L["y"] + rnd.uniform(-4, 4))) for x in range(int(L["x0"]), -12, -12)]
                    P = np.array(pts, np.int32)
                    cv2.polylines(f, [P], False, col[0], 4)
                    cv2.polylines(f, [P], False, col[1], 1)
                else:
                    cv2.line(f, p0, p1, col[0], w)
                    cv2.line(f, p0, p1, col[1], max(1, w // 3))

    @property
    def flash_active(self):
        return any(h["k"] == "flash" for h in self.hazards)

    def boss_throw_flash(self, b):
        """Boss SENTRY CORE ne 1 qua bom flash ngay khi xuat hien (chi 1 lan moi tran)."""
        self.ebul.clear()
        self.hazards = [h for h in self.hazards if h["k"] not in ("missile", "zap")]
        self.hazards.append(dict(k="flash", x=b["x"] - 26, y=b["y"], x0=b["x"] - 26, y0=b["y"],
                                 ty=GH / 2 + random.uniform(-18, 18), state="fly", t=0.0, beeps=0))
        self.pop(b["x"] - 70, b["y"] - 26, "NÉM BOM FLASH!", rgb(255, 230, 120))
        beep(520, 120)
        if SFX is not None:
            SFX.play("fuse")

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
        self.dying = dict(k=b["kind"], x=b["x"], y=b["y"], t0=self.t, p2=b["phase2"])
        self.shards += 1
        self.banner = ("BOSS ĐÃ BỊ HẠ GỤC!", 3.0)
        self.subtitle = (f"Đã thu được mảnh năng lượng {self.shards}/4!", 4.0, rgb(*STAGES[self.stage % 4]["accent"]))
        self.flash, self.flash_col = 1.0, (255, 255, 255)
        self.shake = 1.0
        self.fx.spawn("bigblast", b["x"], b["y"] - 10, 1.3)
        self.fx.spawn("darkboom" if b["kind"] == "seer" else "explosion", b["x"], b["y"], 1.1)
        self.fx.spawn("blast", b["x"], b["y"] + 10, 0.9)
        self.lanes, self.bands = [], []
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
            self.banner = ("MÀN KẾ TIẾP...", 2.0)
        if self.phase_t > 4.4:
            if self.shards >= 4:                       # du 4 manh: canh ket thuc truoc khi sang vong moi
                self.shards = 0
                self.scene = dict(kind="ending", i=0, t=0.0)
                return
            self.next_stage()

    def next_stage(self):
        if True:
            self.coin_burst = False
            self.warp = 0.0
            self.stage += 1
            self.hp = min(self.max_hp, self.hp + 1)
            self.coins += 20
            self.stage_end = self.meters + STAGE_M
            self.next_spawn = self.scroll + 330
            self.phase, self.phase_t = "run", 0.0
            self.flash, self.flash_col = 1.0, (255, 255, 255)
            self.fx.spawn("warpin", SHIP_X, self.sy + 6, 0.55)
            self.inv = 2.0
            self.card_t = 4.5
            self.surge = None
            self.drill_t = self.phoenix_t = 0.0
            self.sing, self.pfire = None, []
            self.lanes, self.bands = [], []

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
        if self.scene is not None:
            return self.render_scene()
        k = self.stage % 4
        bk = self.back[k]
        f = bk.draw(self.scroll)
        self._bg0 = f.copy() if getattr(bk, "pano", None) is not None else None
        t = self.t
        self.draw_ambient_back(f)
        # xu, vat pham
        for c in self.coin_l:
            sh = self.fx.sheets["coin"]
            spr = sh.frame(int(t * 30 + c["ph"]) % sh.n, 0.5)
            blit(f, spr, c["x"] - spr.shape[1] / 2, c["y"] - spr.shape[0] / 2)
        for it in self.items:
            if it["k"] == "shield":
                x_, y_ = int(it["x"]), int(it["y"] + math.sin(t * 5) * 2)
                cv2.circle(f, (x_, y_), 7, rgb(40, 120, 200), -1)
                cv2.circle(f, (x_, y_), 7, rgb(170, 235, 255), 1)
                cv2.ellipse(f, (x_, y_), (4, 4), 0, 200, 330, (255, 255, 255), 1)
                cv2.line(f, (x_, y_ - 3), (x_, y_ + 3), (255, 255, 255), 1)
                continue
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
        elif self.dying:
            self.draw_dying(f)
        # phi thuyen (mo hinh doi theo man)
        if not self.over:
            ship = self.ships[k]
            hs = self.hi_ships[k]
            if self.inv <= 0 or int(t * 18) % 2 == 0 or self.star > 0 or self.drill_t > 0 or self.phoenix_t > 0:
                th = self.fx.sheets["thrust"]
                tf = self.tint_frame(th, int(t * 30) % th.n, 0.42 if k != 2 else 0.5, THRUST_TINT[k])
                bob = math.sin(t * 6) * 0.6
                if hs is not None:
                    ww = hs.shape[1] / S
                    blit(f, tf, SHIP_X - ww / 2 - tf.shape[1] + 8, self.sy - tf.shape[0] / 2 + 1, True)
                    self.draw_ult_aura(f)
                    if k == 2 and self.phoenix_t > 0 and self.ult_fire is not None:
                        gl_ = 0.35 + 0.15 * math.sin(t * 14)
                        self.hi.append((glow_spr(34, rgb(255, 140, 40)), SHIP_X, self.sy, gl_, dict(add=True)))
                        self.hi.append((self.ult_fire, SHIP_X + 6, self.sy + bob, 1.0))
                    else:
                        self.hi.append((hs, SHIP_X, self.sy + bob, 1.0, dict(rot=(lambda r_: r_ if abs(r_) > 4 else 0.0)(max(-12, min(12, self.svy * 0.06))))))
                else:
                    hh, ww = ship.shape[:2]
                    blit(f, tf, SHIP_X - ww / 2 - tf.shape[1] + 10, self.sy - tf.shape[0] / 2 + 1, True)
                    blit(f, ship, SHIP_X - ww / 2, self.sy - hh / 2 + bob)
            if self.shield > 0 or getattr(self, "shield_hit", 0) > 0:
                self.big_fx.append(("shield", SHIP_X, self.sy, self.shield))
                if self.star > 0:
                    cv2.circle(f, (SHIP_X, int(self.sy)), 20 + int(2 * math.sin(t * 12)), rgb(255, 230, 100), 1)
                if self.muzzle_t > 0:
                    cv2.circle(f, (SHIP_X + 17, int(self.sy) + 1), 3, (255, 255, 255), -1)
        # dan
        bsh = self.fx.sheets["bolt"]
        for b in self.bullets:
            spr = self.tint_frame(bsh, int(b["t"] * 30 + self.t * 30) % bsh.n, b["scale"], b["tint"])
            blit(f, spr, b["x"] - spr.shape[1] + 12, b["y"] - spr.shape[0] / 2, True)
        for b in self.ebul:
            if b["k"] in PROJ and self.hi_proj.get(b["k"]) is not None:
                nat = PROJ[b["k"]][2]
                rot = (self.t * 360 + id(b) % 90) % 360 if nat is None else math.degrees(math.atan2(b["vy"], b["vx"])) - nat
                self.hi.append((self.hi_proj[b["k"]], b["x"], b["y"], 1.0, dict(rot=rot)))
                continue
            hp_ = self.hi_proj.get(b["k"]) if (self.stage % 4, b["k"]) in ((2, "org"), (3, "mag")) else None
            if hp_ is not None:
                self.hi.append((hp_, b["x"], b["y"], 1.0))
                continue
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
        self.draw_surge(f)
        self.draw_attacks(f)
        self.fx.draw(f)
        big = self.post(f, bk)
        if self.cine is not None:
            self.draw_cine(big)
        return big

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
        hs = self.hi_enemy.get(k)
        gfr = self.mob_fr.get(k)
        if gfr:
            md = MOBS[k]
            hs = gfr[2 if e.get("atk_t", 0) > 0 else (1 if md["fire"] and e["cd"] < 0.5 else 0)]
        if hs is not None:
            if e["flash"] > 0:
                hs = self.hi_white[id(hs)]
            a = 1.0
            if k == "wraith" and not self.enemy_solid(e):
                a = 0.22 if int(self.t * 20) % 2 else 0.1
            bob = math.sin(self.t * 9 + e["ph"]) * 1.2 if k == "wisp" else 0.0
            ey = e["y"] + bob
            vy = (ey - e.get("ly", ey)) / max(self.last_dt, 1e-3)
            e["ly"] = ey
            e["tilt"] = e.get("tilt", 0.0) + (max(-14, min(14, -vy * 0.25)) - e.get("tilt", 0.0)) * 0.2
            tf = dict(rot=e["tilt"], sy=1 + 0.04 * math.sin(self.t * 6 + e["ph"]))
            if k == "bat":
                tf["sy"] = 1 + 0.18 * math.sin(self.t * 16 + e["ph"])
            elif k == "wisp":
                tf["sy"] = 1.0
            elif k in ("probe", "eye"):
                tf["rot"] = e["tilt"] + math.sin(self.t * 3 + e["ph"]) * 10
            elif k in ("mech", "crusher", "behemoth"):
                tf["sy"] = 1 - 0.03 * abs(math.sin(self.t * 4 + e["ph"]))
                ey -= abs(math.sin(self.t * 4 + e["ph"])) * 1.5
            if gfr:
                tf = dict(sy=1 + 0.015 * math.sin(self.t * 5 + e["ph"]))
                ey = e["y"]
            if k in ("wisp", "eye", "probe", "behemoth", "levi"):
                gc = {"wisp": rgb(255, 140, 40), "eye": rgb(200, 110, 255), "probe": rgb(90, 220, 255),
                      "behemoth": rgb(255, 110, 30), "levi": rgb(210, 100, 255)}[k]
                self.hi.append((glow_spr((16 + 4 * math.sin(self.t * 7 + e["ph"])) * (1.6 if k in ("behemoth", "levi") else 1), gc),
                                e["x"], ey, 0.3 * a, dict(add=True)))
            self.hi.append((hs, round(e["x"] * S) / S, round(ey * S) / S, a))
            if "max" in e and MOBS.get(k, {}).get("move") in ("heavy", "plant") and e["hp"] < e["max"]:
                w_ = 24
                cv2.rectangle(f, (int(e["x"] - w_ / 2), int(e["y"] - 20)), (int(e["x"] + w_ / 2), int(e["y"] - 18)), (30, 16, 36), -1)
                cv2.rectangle(f, (int(e["x"] - w_ / 2), int(e["y"] - 20)), (int(e["x"] - w_ / 2 + w_ * e["hp"] / e["max"]), int(e["y"] - 18)),
                              rgb(255, 90, 110), -1)
            return
        if e["flash"] > 0:
            spr = tinted_white(spr)
        if k == "wraith" and not self.enemy_solid(e):   # dang an: mo + nhap nhay
            ghost = spr.copy()
            ghost[..., 3] = (ghost[..., 3] * (0.18 if int(self.t * 20) % 2 else 0.08)).astype(np.uint8)
            spr = ghost
        blit(f, spr, e["x"] - spr.shape[1] / 2, e["y"] - spr.shape[0] / 2, k == "wraith")

    def draw_surge(self, f):
        sg = self.surge
        if not sg:
            return
        t = self.t
        if sg["t"] < 1.4:                                   # canh bao: day ruc do nhap nhay
            if int(sg["t"] * 6) % 2 == 0:
                for i in range(6):
                    cv2.line(f, (0, FLOOR_Y - i * 3), (GW, FLOOR_Y - i * 3), rgb(255, 60 + i * 20, 30), 1)
            return
        top = FLOOR_Y - sg["h"]
        xs = np.arange(0, GW + 4, 4)
        ys = top + 2 * np.sin(xs * 0.08 + t * 6) + 1.5 * np.sin(xs * 0.21 - t * 4)
        pts = np.array([(0, GH)] + [(int(x), int(y)) for x, y in zip(xs, ys)] + [(GW, GH)], np.int32)
        cv2.fillPoly(f, [pts], rgb(200, 50, 20))
        cv2.polylines(f, [pts[1:-1]], False, rgb(255, 200, 80), 2)
        cv2.polylines(f, [pts[1:-1] + [0, 3]], False, rgb(255, 120, 40), 1)
        for i in range(8):
            x = int((i * 47 + t * 60) % GW)
            cv2.circle(f, (x, int(top + 8 + (i % 3) * 6)), 2, rgb(255, 170, 60), -1)

    def draw_hazard(self, f, h, bk):
        acc = rgb(*STAGES[self.stage % 4]["accent"])
        k_ = h["k"]
        if k_ == "turret":
            x, y = int(h["x"]), int(h["y"])
            sgn = 1 if h["top"] else -1
            base = rgb(255, 255, 255) if h["flash"] > 0 else rgb(150, 160, 195)
            cv2.rectangle(f, (x - 9, y - 7 * sgn), (x + 9, y - 2 * sgn), rgb(70, 76, 104), -1)
            cv2.rectangle(f, (x - 9, y - 7 * sgn), (x + 9, y - 2 * sgn), rgb(240, 196, 50), 1)
            cv2.circle(f, (x, y), 6, (30, 16, 36), -1)
            cv2.circle(f, (x, y), 5, base, -1)
            cv2.circle(f, (x, y), 2, rgb(255, 80, 80) if h["tele"] > 0 else rgb(255, 200, 80), -1)
            ca, sa = math.cos(h["aim"]), math.sin(h["aim"])
            cv2.line(f, (x, y), (int(x + ca * 12), int(y + sa * 12)), rgb(200, 210, 230), 3)
            if h["tele"] > 0 and int(self.t * 20) % 2 == 0:
                cv2.line(f, (int(x + ca * 10), int(y + sa * 10)), (int(x + ca * 400), int(y + sa * 400)), rgb(255, 70, 70), 1)
            return
        if k_ == "shutter" and self.shutter_tex is not None:
            tex, cap, glw = self.shutter_tex, self.shutter_cap, self.shutter_glow
            top_, bot_ = h["gy"] - h["gh"] / 2, h["gy"] + h["gh"] / 2
            ht = int((top_ - CEIL_Y) * S)
            hb = int((FLOOR_Y - bot_) * S)
            pul = 0.55 + 0.35 * math.sin(self.t * 5 + h["ph"])
            if ht > 2:
                self.hi.append((np.ascontiguousarray(tex[-ht:]), h["x"], CEIL_Y + ht / S / 2, 1.0))
                self.hi.append((np.ascontiguousarray(glw[-ht:]), h["x"], CEIL_Y + ht / S / 2, pul, dict(add=True)))
            if hb > 2:
                self.hi.append((np.ascontiguousarray(tex[:hb]), h["x"], FLOOR_Y - hb / S / 2, 1.0))
                self.hi.append((np.ascontiguousarray(glw[:hb]), h["x"], FLOOR_Y - hb / S / 2, pul, dict(add=True)))
            for ey_, sg_ in ((top_, -1), (bot_, 1)):
                cy_ = ey_ + sg_ * cap.shape[0] / S / 2 - sg_ * 1
                self.hi.append((cap if sg_ < 0 else cv2.flip(cap, 0), h["x"], cy_, 1.0))
                self.hi.append((glow_spr(13 + 3 * math.sin(self.t * 9 + h["ph"]), rgb(90, 220, 255)), h["x"], ey_, 0.6, dict(add=True)))
                if random.random() < 0.25:                          # tia lua dien o mep cua
                    self.spark(h["x"] + random.uniform(-6, 6), ey_, rgb(150, 235, 255), 1, 50, 0.25)
            blink = int(self.t * 3 + h["ph"]) % 2
            for ey_, sg_ in ((top_, -1), (bot_, 1)):
                cv2.circle(f, (int(h["x"]), int(ey_ + sg_ * 9)), 1, rgb(255, 60, 60) if blink else rgb(110, 20, 20), -1)
            return
        if k_ == "shutter":
            x = int(h["x"])
            top, bot = int(h["gy"] - h["gh"] / 2), int(h["gy"] + h["gh"] / 2)
            for y0, y1, edge in ((CEIL_Y, top, top), (bot, FLOOR_Y, bot)):
                cv2.rectangle(f, (x - 7, y0), (x + 7, y1), rgb(84, 92, 122), -1)
                cv2.rectangle(f, (x - 7, y0), (x + 7, y1), rgb(30, 30, 48), 1)
                for yy in range(min(y0, y1) + 2, max(y0, y1) - 2, 8):
                    cv2.line(f, (x - 4, yy), (x + 4, yy), rgb(52, 58, 82), 1)
                ey = edge - 3 if edge == top else edge
                for i in range(-6, 6, 4):
                    cv2.rectangle(f, (x + i, ey), (x + i + 1, ey + 3), rgb(240, 196, 50), -1)
                cv2.circle(f, (x, edge + (-6 if edge == top else 6)), 1, rgb(255, 60, 60) if int(self.t * 4) % 2 else rgb(120, 30, 30), -1)
            return
        if k_ == "fall":
            x, y = int(h["x"]), int(h["y"])
            if h["state"] == "warn":
                if h["t"] >= 0 and int(h["t"] * 10) % 2 == 0:
                    pts = np.array([(x - 4, CEIL_Y + 2), (x + 4, CEIL_Y + 2), (x, CEIL_Y + 8)], np.int32)
                    cv2.fillPoly(f, [pts], rgb(255, 80, 60))
            elif h.get("spr") and self.hi_proj.get(h["spr"]) is not None:
                ang = math.degrees(math.atan2(h["vy"], h["vx"] - self.speed * 0.4)) - PROJ[h["spr"]][2]
                self.hi.append((self.hi_proj[h["spr"]], h["x"], h["y"], 1.0, dict(rot=ang)))
            else:
                cv2.circle(f, (x, y), 4, rgb(255, 255, 255) if h["flash"] > 0 else rgb(150, 110, 90), -1)
                cv2.circle(f, (x - 1, y - 1), 2, rgb(255, 190, 110), -1)
            return
        if k_ == "ore":
            x, y, r = int(h["x"]), int(h["y"]), h["r"]
            sgn = 1 if h["top"] else -1
            rnd = random.Random(h["seed"])
            cols = (rgb(90, 220, 255), rgb(170, 120, 255), rgb(120, 255, 220))
            for i in range(3):
                ox = rnd.randint(-r // 2, r // 2)
                L = rnd.randint(r, r + 6)
                w = rnd.randint(3, 5)
                pts = np.array([(x + ox - w, y - sgn * r), (x + ox, y - sgn * r + sgn * L), (x + ox + w, y - sgn * r)], np.int32)
                c = (255, 255, 255) if h["flash"] > 0 else cols[i % 3]
                cv2.fillPoly(f, [pts], c)
                cv2.polylines(f, [pts], True, rgb(230, 250, 255), 1)
            return
        if k_ == "fireball" and h.get("drone") and self.hi_drone is not None:
            ang = math.degrees(math.atan2(h["vy"], -(h["vx"] + self.speed * 0.4)))
            rot = round((ang - 145) / 6) * 6
            spr = self.hi_white[id(self.hi_drone)] if h["flash"] > 0 else self.hi_drone
            self.hi.append((glow_spr(12, rgb(255, 90, 50)), h["x"] + 2, h["y"] - 2, 0.55, dict(add=True)))
            self.hi.append((spr, h["x"], h["y"], 1.0, dict(rot=rot)))
            return
        if k_ == "fireball":
            x, y = int(h["x"]), int(h["y"])
            cv2.circle(f, (x, y), 7, rgb(200, 50, 20), -1)
            cv2.circle(f, (x, y), 5, (255, 255, 255) if h["flash"] > 0 else rgb(255, 130, 40), -1)
            cv2.circle(f, (x - 1, y - 1), 3, rgb(255, 230, 130), -1)
            return
        if k_ == "pulsar":
            self.big_fx.append(("pulsar", h["x"], h["y"], h["a"], h["t"], h["flash"]))
            return
        if k_ == "rift":
            (ax, ay), (bx, by) = h["a"], h["b"]
            rnd = random.Random(h["seed"] + (int(self.t * 20) if h["state"] == "open" else 0))
            n = 22
            pts = [(int(ax + (bx - ax) * i / n), int(ay + (by - ay) * i / n + (rnd.uniform(-3, 3) if 0 < i < n else 0)))
                   for i in range(n + 1)]
            P = np.array(pts, np.int32)
            if h["state"] == "warn":
                if int(h["t"] * 12) % 2 == 0:
                    for i in range(0, n, 2):
                        cv2.line(f, pts[i], pts[i + 1], rgb(200, 110, 255), 1)
            else:
                cv2.polylines(f, [P], False, rgb(120, 30, 200), 7)
                cv2.polylines(f, [P], False, rgb(230, 120, 255), 4)
                cv2.polylines(f, [P], False, (255, 255, 255), 1)
            return
        if k_ == "tornado":
            sh = self.fx.sheets["tornado"]
            spr = sh.frame(int(self.t * 30) % sh.n, 0.9)
            blit(f, spr, h["x"] - spr.shape[1] / 2, h["y"] - spr.shape[0] / 2, True)
            return
        if k_ == "warp":
            if h["got"]:
                return
            x, y = int(h["x"]), int(h["y"])
            cv2.ellipse(f, (x, y), (6, 13), 0, 0, 360, rgb(150, 70, 230), 3)
            cv2.ellipse(f, (x, y), (6, 13), 0, (self.t * 300) % 360, (self.t * 300) % 360 + 120, rgb(255, 210, 255), 2)
            cv2.ellipse(f, (x, y), (3, 9), 0, 0, 360, rgb(230, 160, 255), 1)
            return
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
            elif self.hi_missile is not None:
                self.hi.append((self.hi_missile, h["x"], h["y"], 1.0, dict(rot=225)))
            else:
                blit(f, self.missile, h["x"] - 15, h["y"] - 6)
        elif h["k"] == "flash" and self.bomb_spr:
            x, y = int(h["x"]), int(h["y"])
            if h["state"] == "fly":
                fi = 0 if h.get("x0", 999) - h["x"] < 18 else 1 + int(self.t * 10) % 2
                self.hi.append((self.bomb_spr[fi], h["x"], h["y"], 1.0))
            elif h["state"] == "fuse":
                tt = h["t"]
                late = tt > FLASH_FUSE - FLASH_WINDOW
                on = int(self.t * (4 + tt * 6) * 2) % 2 == 0
                cv2.circle(f, (x, y), 12 + int(tt * 9), rgb(255, 70, 70) if on else rgb(255, 230, 120), 1)
                cv2.ellipse(f, (x, y), (17, 17), -90, 0, int(360 * (1 - tt / FLASH_FUSE)), (255, 255, 255), 1)
                fi = 2 if not late else (3 if tt < FLASH_FUSE - 0.18 else 4)
                jx = random.uniform(-0.6, 0.6) if late else 0.0
                self.hi.append((glow_spr(18 + 10 * (tt / FLASH_FUSE), rgb(120, 230, 255)), h["x"], h["y"],
                                0.35 + (0.4 if late and on else 0.0), dict(add=True)))
                self.hi.append((self.bomb_spr[fi], h["x"] + jx, h["y"], 1.0))
            else:
                self.big_fx.append(("bomb", h["x"], h["y"], h["t"]))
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
        elif h["k"] == "laser" and self.big_fx is not None:
            if h["state"] == "warn" and int(h["t"] * 10) % 3 == 0 and not h.get("pinged") and h["t"] > 0:
                h["pinged"] = True
                self.fx.spawn("warn", GW - 30, h["y"], 0.5, dur=1.2)
            if h["state"] == "fire" and h["t"] < 0.05:
                self.spark(GW - 22, h["y"], rgb(*STAGES[self.stage % 4]["accent"]), 4, 120, 0.3)
            self.big_fx.append(("laser", h["y"], h["state"], h["t"], STAGES[self.stage % 4]["accent"]))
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

    def boss_fidx(self, b):
        k, t = b["kind"], self.t
        a = b.get("atk")
        bf = self.bfr.get(k)
        if a and a["n"] == "dive" and b["state"] == "fight" and bf:       # rong lao: 5 frame
            ph = a.get("ph", "tele")
            return {"tele": 5 if a["t"] < 0.45 else 6, "dash": 7, "hit": 8, "back": 9}.get(ph, 9)
        if a and a["n"] == "charge" and b["state"] == "fight" and bf and len(bf["fr"]) >= 30:
            ph = a.get("ph", "tele")
            if ph == "tele":
                return 20 if a["t"] < 0.45 else 21
            if ph == "dash":
                return 22 + int(t * 18) % 3
            el = a["t"] - a.get("t1", a["t"])
            if ph == "hit":
                return 25 if el < 0.18 else 26
            return 27 if el < 0.35 else (28 if el < 0.8 else 29)
        if a and a["n"] in BA_ATK and b["state"] == "fight":
            ch, fi_, ct = BA_ATK[a["n"]]
            if a["t"] < ct:
                return ch[min(len(ch) - 1, int(a["t"] / ct * len(ch)))]
            return fi_[int(t * 14) % len(fi_)]
        if b.get("hitanim", 0) > 0 and b["state"] == "fight":
            h = BA_HIT[k]
            return h[int(t * 16) % len(h)]
        seq = BA_IDLE[k]
        return seq[int(t * (11 if b["phase2"] else 8)) % len(seq)]

    def draw_dying(self, f):
        d = self.dying
        bf = self.bfr.get(d["k"])
        if not bf:
            return
        el = self.t - d["t0"]
        seq = BA_DEAD[d["k"]]
        i = min(len(seq) - 1, int(el / 0.45))
        fade = 1.0 if el < 1.5 else max(0.0, 1.0 - (el - 1.5) / 0.7)
        if fade <= 0:
            self.dying = None
            return
        spr = bf["p2"][seq[i]] if d["p2"] else bf["fr"][seq[i]]
        sh = math.sin(el * 60) * 1.2 if el < 0.5 else 0
        self.hi.append((spr, d["x"] + bf["off"][0] + sh, d["y"] + bf["off"][1], fade, dict(sx=1 + 0.06 * el, sy=1 + 0.06 * el)))

    def draw_boss(self, f):
        b = self.boss
        k = b["kind"]
        art = self.boss_art[k]
        flash = b["flash"] > 0
        spr = self.boss_flash[k] if flash else art
        bx, by = b["x"], b["y"]
        if b["state"] == "enter":
            by += math.sin(self.t * 8) * 1.5
        hs = self.hi_boss.get(k + "2" if b["phase2"] and (k + "2") in self.hi_boss else k)
        bf = self.bfr.get(k)
        boff = (0.0, 0.0)
        if bf:
            fi = self.boss_fidx(b)
            boff = bf["ramoff"] if fi >= 20 else bf["off"]
            hs, whs = (bf["p2"][fi], bf["p2w"][fi]) if b["phase2"] else (bf["fr"][fi], bf["w"][fi])
        if k == "wyrm" and hs is None:
            sg = self.boss_flash["seg"] if flash else self.boss_art["seg"]
            for i in range(6, 0, -1):
                idx = min(i * 16, max(len(b["hist"]) - 1, 0))
                if b["hist"]:
                    sx, sy = b["hist"][idx]
                    blit(f, sg, sx - 13 + 12, sy - 13)
        if hs is not None:
            t = self.t
            vy = (by - b.get("ly", by)) / max(self.last_dt, 1e-3)
            vx = (bx - b.get("lx", bx)) / max(self.last_dt, 1e-3)
            b["ly"], b["lx"] = by, bx
            b["tilt"] = b.get("tilt", 0.0) + (max(-12, min(12, -vy * 0.18 - vx * 0.03)) - b.get("tilt", 0.0)) * 0.15
            fire = b.get("gong", 0.0) if b["state"] == "fight" else 0.0     # dang ra chieu: gong minh
            p2 = b["phase2"]
            if k == "sentry":
                by += math.sin(t * 2.4) * 2.2
                tf = dict(sx=1 + 0.02 * math.sin(t * 3) + 0.05 * fire, sy=1 + 0.02 * math.sin(t * 3 + 1) + 0.05 * fire,
                          rot=b["tilt"] * 0.4 + math.sin(t * 1.3) * 2)
                gl = (rgb(255, 60, 60), 30 + 8 * math.sin(t * (9 if p2 else 5)) + 14 * fire, -6, 0)
            elif k == "maw":
                step = abs(math.sin(t * 2.6))
                by += -step * 3
                aa = b.get("atk") or {}
                dash = aa.get("n") == "charge"
                tf = dict(sx=1 + 0.03 * (1 - step) + (0.06 if dash else 0), sy=1 - 0.035 * (1 - step),
                          rot=(-3 if aa.get("ph") == "dash" else 0) + b["tilt"] * 0.5 + (math.sin(t * 40) * 2 if dash and aa.get("ph", "tele") == "tele" else 0))
                gl = (rgb(255, 120, 30), 22 + 6 * math.sin(t * 6) + 12 * fire, 4, -6)
            elif k == "wyrm":
                flap = math.sin(t * (7 if p2 else 4.5))
                by += -flap * 3
                tf = dict(sx=1 + 0.015 * flap, sy=1 + 0.06 * flap, rot=b["tilt"] + math.sin(t * 1.7) * 3, shx=0.05 * flap)
                gl = (rgb(255, 140, 40), 16 + 6 * math.sin(t * 11) + 16 * fire, -40, -10)
            else:   # ho den: xoay, phong xep
                by += math.sin(t * 2.2) * 2.5
                pul = math.sin(t * 3.2)
                tf = dict(sx=1 + 0.04 * pul, sy=1 + 0.04 * pul,
                          rot=(math.sin(t * 1.4) * 5 if bf else (-t * 70) % 360) if p2 else math.sin(t * 0.9) * 8 + b["tilt"] * 0.4)
                tf["sx"] += 0.08 * fire
                tf["sy"] += 0.08 * fire
                gl = (rgb(200, 110, 255), 36 + 10 * pul, 0, 0)
            if b["state"] == "enter":
                tf["rot"] += math.sin(t * 8) * 3
            if p2 and k in ("wyrm", "seer") and random.random() < 0.6:
                c_ = rgb(255, 150, 50) if k == "wyrm" else rgb(210, 130, 255)
                self.parts.append([bx + random.uniform(-30, 30), by + random.uniform(-28, 28), random.uniform(-20, 20),
                                   -random.uniform(20, 60), 0.5, 0.5, c_, 0.0])
            gcol, gr, gx, gy = gl
            gr = max(4.0, gr) * (1.25 if p2 else 1.0)
            self.hi.append((glow_spr(gr * S / 2, gcol), bx + gx, by + gy, 0.4, dict(add=True)))
            if bf:
                self.hi.append((whs if flash else hs, bx + boff[0], by + boff[1], 1.0))
            else:
                self.hi.append((self.hi_white[id(hs)] if flash else hs, bx, by, 1.0, tf))
            self.hi.append((glow_spr(gr * S / 4, gcol), bx + gx, by + gy, 0.3, dict(add=True)))
        else:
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
        dx = dy = 0
        keep = None
        if getattr(self, "_bg0", None) is not None and getattr(bk, "hi_frame", None) is not None:
            keep = cv2.dilate((f != self._bg0).any(2).astype(np.uint8), np.ones((3, 3), np.uint8))
        if self.shake > 0:
            dx, dy = int(random.uniform(-1, 1) * self.shake * 5), int(random.uniform(-1, 1) * self.shake * 4)
            f = np.roll(f, (dy, dx), axis=(0, 1))
            if keep is not None:
                keep = np.roll(keep, (dy, dx), axis=(0, 1))
        hi = cv2.subtract(f, np.full_like(f, 165))          # bloom nhe hon: bot mo
        hi = cv2.GaussianBlur(hi, (0, 0), 1.6)
        f = cv2.add(f, hi)
        big = cv2.resize(f, (VW, VH), interpolation=cv2.INTER_NEAREST)
        if keep is not None:                                               # nen ve o do phan giai cao (net)
            hb = bk.hi_frame
            if dx or dy:
                hb = np.roll(hb, (dy * S, dx * S), axis=(0, 1))
            ku = cv2.resize(keep, (VW, VH), interpolation=cv2.INTER_NEAREST)
            ku = cv2.GaussianBlur(ku.astype(np.float32), (0, 0), 1.2)[..., None]
            big = (big.astype(np.float32) * ku + hb.astype(np.float32) * (1 - ku)).astype(np.uint8)
        for it in self.hi:
            spr, x, y, a = it[:4]
            tf = dict(it[4]) if len(it) > 4 else None
            add = False
            if tf:
                add = tf.pop("add", False)
                spr = warp_spr(spr, **tf)
            blit_a(big, spr, (x + dx) * S - spr.shape[1] / 2, (y + dy) * S - spr.shape[0] / 2, a, add)
        self.hi = []
        self.draw_ult_big(big, dx, dy)
        for fx_ in self.big_fx:
            if fx_[0] == "bomb":
                draw_flash_burst(big, (fx_[1] + dx) * S, (fx_[2] + dy) * S, fx_[3])
            elif fx_[0] == "shield":
                draw_shield_big(big, (fx_[1] + dx) * S, (fx_[2] + dy) * S, self.t, getattr(self, "shield_hit", 0.0),
                                broken=fx_[3] <= 0)
            elif fx_[0] == "laser":
                draw_laser_big(big, (fx_[1] + dy) * S, fx_[2], fx_[3], (255, 45, 60), self.t)
            elif fx_[0] == "pulsar":
                draw_pulsar(big, (fx_[1] + dx) * S, (fx_[2] + dy) * S, fx_[3], fx_[4], fx_[5], self.t)
        self.big_fx = []
        big = (big.astype(np.float32) * self.vig).clip(0, 255).astype(np.uint8)
        blur_ = cv2.GaussianBlur(big, (0, 0), 1.3)           # lam net (unsharp mask)
        big = cv2.addWeighted(big, 1.55, blur_, -0.55, 0)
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

    def start_intro(self):
        self.scene = dict(kind="intro", i=0, t=0.0)

    def update_scene(self, dt, inp):
        sc = self.scene
        sc["t"] += dt
        self.t += dt
        panels = STORY_INTRO if sc["kind"] == "intro" else STORY_END
        txt = panels[sc["i"]][1]
        need = 0.8 + len(txt) / 40.0
        nxt = sc["t"] > 0.6 and (inp.get("shoot") or inp.get("next") or (inp.get("ult") and sc["t"] > 1.0))
        if inp.get("skip") or nxt or sc["t"] > need + 5.0:
            if sc["t"] < need and not inp.get("skip") and nxt:
                sc["t"] = need                                 # bam lan dau: hien het chu
                return
            sc["i"] += 1
            sc["t"] = 0.0
            if inp.get("skip") or sc["i"] >= len(panels):
                kind = sc["kind"]
                self.scene = None
                if kind == "intro":
                    self.card_t = 4.5
                    self.inv = 2.0
                    self.next_spawn = self.scroll + 330
                else:
                    self.next_stage()

    def render_scene(self):
        sc = self.scene
        t, i = sc["t"], sc["i"]
        big = np.zeros((VH, VW, 3), np.uint8)
        for y in range(0, VH, 6):                                   # nen vu tru
            c = int(12 + 22 * y / VH)
            big[y:y + 6] = (c + 14, c // 2 + 4, c // 3 + 6)
        for (x, y, b) in self.stars:
            tw_ = 0.6 + 0.4 * math.sin(self.t * 3 + x)
            v = int(255 * b * tw_)
            big[y, x] = (v, v, v)
        panels = STORY_INTRO if sc["kind"] == "intro" else STORY_END
        title, txt = panels[i]
        core = (VW // 2, 120)
        if sc["kind"] == "intro":
            if i == 0:
                self.draw_core(big, (VW // 2, 108), 46 + 4 * math.sin(t * 3), 1.0)
                vtext(big, "GALAXY RUNNER", VW // 2, 210, 54, rgb(120, 220, 255), bold=True, anchor="c", outline=2)
                vtext(big, txt, VW // 2, 246, 22, (255, 255, 255), anchor="c")
                txt = ""
            elif i == 1:
                if t < 1.2:
                    self.draw_core(big, core, 40 + 6 * math.sin(t * 20) * t, 1.0)
                else:
                    q = t - 1.2
                    cv2.circle(big, core, int(q * 420), (255, 230, 220), max(1, int(8 - q * 8)), cv2.LINE_AA)
                    self.draw_core(big, core, max(6, 30 - q * 40), max(0.2, 1 - q))
                    for k in range(4):
                        ang = -2.4 + k * 1.6
                        d = min(1.0, q / 1.5) * 260
                        self.draw_shard(big, core[0] + math.cos(ang) * d, core[1] + math.sin(ang) * d * 0.5, k, 12)
            elif i == 2:
                spr = self.cine_spr[0]
                if spr is not None:
                    x = -spr.shape[1] + (t / 6.0) * (VW + spr.shape[1] * 2)
                    for g in range(1, 4):
                        cv2.line(big, (int(x - 30 - g * 40), 70 + g * 12), (int(x - g * 40 + 60), 70 + g * 12), rgb(120, 200, 255), 1, cv2.LINE_AA)
                    blit_a(big, spr, x, 22)
            elif i == 3:
                xs = [110, 270, 450, 610]
                cv2.line(big, (xs[0], 92), (xs[-1], 92), (120, 110, 140), 1, cv2.LINE_AA)
                for k, x in enumerate(xs):
                    st = STAGES[k]
                    col = rgb(*st["accent"])
                    cv2.circle(big, (x, 92), 26, col, -1, cv2.LINE_AA)
                    cv2.circle(big, (x - 8, 84), 9, tuple(min(255, c + 70) for c in col), -1, cv2.LINE_AA)
                    cv2.circle(big, (x, 92), 26, (255, 255, 255), 1, cv2.LINE_AA)
                    vtext(big, f"{k + 1}. {st['name']}", x, 140, 18, col, bold=True, anchor="c")
                    for j, ln in enumerate(wrap(STAGE_STORY[k], 13, 150)):
                        vtext(big, ln, x, 162 + j * 17, 13, (230, 230, 240), anchor="c")
                p = (t * 0.35) % 1.0
                hs = self.hi_ships[0]
                if hs is not None:
                    blit_a(big, hs, xs[0] + (xs[-1] - xs[0]) * p - hs.shape[1] / 2, 56)
                vtext(big, title, VW // 2, 40, 26, (255, 255, 255), bold=True, anchor="c")
                txt = ""
            else:
                self.draw_core(big, core, 30, 0.35)
                for k in range(4):
                    ang = -math.pi / 2 + k * math.pi / 2
                    self.draw_shard(big, core[0] + math.cos(ang) * 70, core[1] + math.sin(ang) * 46, k, 12, glow=False)
                vtext(big, title, VW // 2, 40, 26, rgb(255, 225, 120), bold=True, anchor="c")
        else:
            if i == 0:
                for k in range(4):
                    ang = -2.4 + k * 1.6
                    d = max(0.0, 1 - t / 1.4) * 260
                    self.draw_shard(big, core[0] + math.cos(ang) * d, core[1] + math.sin(ang) * d * 0.5, k, 12)
                if t > 1.4:
                    q = t - 1.4
                    cv2.circle(big, core, int(q * 500), (255, 250, 230), max(1, int(6 - q * 4)), cv2.LINE_AA)
                    self.draw_core(big, core, min(52, 20 + q * 40), 1.0)
                    if q < 0.3:
                        cv2.addWeighted(big, 1 - (0.3 - q) * 3, np.full_like(big, 255), (0.3 - q) * 3, 0, big)
                vtext(big, title, VW // 2, 40, 28, rgb(255, 225, 120), bold=True, anchor="c")
            else:
                self.draw_core(big, (VW // 2, 92), 26, 1.0)
                vtext(big, title, VW // 2, 40, 28, rgb(120, 230, 255), bold=True, anchor="c")
                vtext(big, f"{int(self.meters)}m   ·   {self.coins} xu   ·   {self.kills} kẻ địch   ·   {self.bosses_down} boss",
                      VW // 2, 146, 17, (255, 230, 150), anchor="c")
        if txt:
            shown = txt[:int(t * 40)]
            lines = wrap(shown, 19, VW - 120)
            nfull = len(wrap(txt, 19, VW - 120))
            y0 = VH - 84 - (nfull - 1) * 24
            ov = big.copy()
            cv2.rectangle(ov, (40, y0 - 26), (VW - 40, y0 + (nfull - 1) * 24 + 12), (14, 6, 16), -1)
            cv2.addWeighted(ov, 0.72, big, 0.28, 0, big)
            for j, ln in enumerate(lines):
                vtext(big, ln, 60, y0 + j * 24, 19, (255, 255, 255))
        for j in range(len(panels)):
            cv2.circle(big, (VW // 2 - (len(panels) - 1) * 9 + j * 18, VH - 18), 4, (230, 230, 245), -1 if j == i else 1, cv2.LINE_AA)
        vtext(big, "SPACE / co tay phải: tiếp  ·  ENTER: bỏ qua", VW - 14, VH - 14, 12, (170, 170, 200), anchor="r", shadow=False)
        big[1::2] = (big[1::2].astype(np.uint16) * 238 >> 8).astype(np.uint8)
        return big

    def draw_core(self, big, c, r, glow):
        ov = big.copy()
        for k in range(5, 0, -1):
            cv2.circle(ov, (int(c[0]), int(c[1])), int(r * (1 + k * 0.35)), rgb(60 + k * 10, 120 + k * 15, 255), -1, cv2.LINE_AA)
        cv2.addWeighted(ov, 0.22 * glow, big, 1 - 0.22 * glow, 0, big)
        cv2.circle(big, (int(c[0]), int(c[1])), int(r), rgb(150, 220, 255), -1, cv2.LINE_AA)
        cv2.circle(big, (int(c[0]), int(c[1])), int(r * 0.6), rgb(240, 250, 255), -1, cv2.LINE_AA)
        for k in range(3):
            a0 = (self.t * 90 + k * 120) % 360
            cv2.ellipse(big, (int(c[0]), int(c[1])), (int(r * 1.5), int(r * 0.5)), k * 60, a0, a0 + 200, rgb(150, 230, 255), 1, cv2.LINE_AA)

    def draw_shard(self, big, x, y, k, s_, glow=True):
        col = rgb(*STAGES[k]["accent"])
        pts = np.array([(x, y - s_), (x + s_ * 0.6, y), (x, y + s_), (x - s_ * 0.6, y)], np.int32)
        if glow:
            cv2.circle(big, (int(x), int(y)), int(s_ * 1.6), tuple(c // 3 for c in col), -1, cv2.LINE_AA)
        cv2.fillPoly(big, [pts], col, cv2.LINE_AA)
        cv2.polylines(big, [pts], True, (255, 255, 255), 1, cv2.LINE_AA)

    def draw_stage_card(self, big):
        k = self.stage % 4
        st, info = STAGES[k], ULT_INFO[k]
        a = min(1.0, self.card_t / 0.6, (4.5 - self.card_t) / 0.4)
        col = rgb(*st["accent"])
        y0, y1 = 84, 214
        ov = big.copy()
        cv2.rectangle(ov, (60, y0), (VW - 60, y1), (22, 10, 18), -1)
        cv2.addWeighted(ov, 0.78 * a, big, 1 - 0.78 * a, 0, big)
        cv2.rectangle(big, (60, y0), (VW - 60, y1), col, 1)
        al = a
        vtext(big, f"MÀN {self.stage + 1}  ·  {st['name']}", VW // 2, y0 + 34, 30, col, bold=True, anchor="c", alpha=al)
        vtext(big, f"Tàu {SHIP_NAMES[k]}  —  {STAGE_STORY[k]}", VW // 2, y0 + 60, 15, (255, 255, 255), anchor="c", alpha=al)
        vtext(big, STAGE_NEW[k], VW // 2, y0 + 82, 14, (220, 220, 235), anchor="c", alpha=al)
        vtext(big, f"ULT: {info['name']}  ·  cử chỉ: {info['short']}", VW // 2, y0 + 110, 15, col, anchor="c", alpha=al)

    def draw_hud(self, big):
        st = STAGES[self.stage % 4]
        acc = rgb(*st["accent"])
        put(big, f"{int(self.meters)}m", (14, 34), 1.0, (255, 255, 255), 3)
        put(big, f"KỶ LỤC {max(self.best, int(self.meters))}m", (14, 54), 0.45, (210, 215, 240), 1)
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
        for i in range(4):                                   # 4 manh nang luong
            cx_, cy_ = VW - 118 + i * 24, 62
            pts = np.array([(cx_, cy_ - 8), (cx_ + 6, cy_), (cx_, cy_ + 8), (cx_ - 6, cy_)], np.int32)
            got = i < self.shards
            cv2.fillPoly(big, [pts], rgb(*STAGES[i]["accent"]) if got else (40, 26, 44), cv2.LINE_AA)
            cv2.polylines(big, [pts], True, (240, 235, 250) if got else (120, 100, 130), 1, cv2.LINE_AA)
        if self.shield > 0:
            cv2.circle(big, (24 + self.max_hp * 24, 76), 9, rgb(140, 220, 255), 2, cv2.LINE_AA)
        # vong ULT
        cx, cy, r = 28, VH - 28, 16
        cv2.circle(big, (cx, cy), r, (36, 22, 40), -1, cv2.LINE_AA)
        full = self.energy >= 100
        col = (rgb(160, 230, 255) if int(self.t * 6) % 2 else rgb(255, 255, 255)) if full else rgb(255, 215, 80)
        cv2.ellipse(big, (cx, cy), (r, r), -90, 0, 360 * self.energy / 100, col, 4, cv2.LINE_AA)
        cv2.fillPoly(big, [np.round(star_pts(cx, cy, 7, 3)).astype(np.int32)], col if full else rgb(150, 140, 160), cv2.LINE_AA)
        info = ULT_INFO[self.stage % 4]
        put(big, "ULT · " + info["name"], (cx + 22, cy - 2), 0.45, col, 1)
        put(big, ("SẴN SÀNG! " if full else "") + info["short"], (cx + 22, cy + 15), 0.38,
            (255, 255, 255) if full else (190, 190, 210), 1)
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
            vtext(ov, txt, VW // 2, VH // 2 - 10, 36, (255, 255, 255), bold=True, anchor="c", outline=2)
            cv2.addWeighted(ov, a, big, 1 - a, 0, big)
        if self.prompt[1] > 0 and not self.over:
            txt, _, col, sub = self.prompt
            sc = 1.5 if len(txt) < 8 else 0.95
            vtext(big, txt, VW // 2, 100, int(sc * 31), col, bold=True, anchor="c")
            if sub:
                vtext(big, sub, VW // 2, 126, 15, (255, 255, 255), anchor="c")
        if self.subtitle[1] > 0 and not self.over:           # hop loi thoai cot truyen
            a = min(1.0, self.subtitle[1] / 0.5)
            txt = self.subtitle[0]
            w_ = min(VW - 60, text_w(txt, 16) + 36)
            ov = big.copy()
            cv2.rectangle(ov, (VW // 2 - w_ // 2, VH - 66), (VW // 2 + w_ // 2, VH - 38), (24, 10, 20), -1)
            cv2.rectangle(ov, (VW // 2 - w_ // 2, VH - 66), (VW // 2 + w_ // 2, VH - 38), self.subtitle[2], 1)
            cv2.addWeighted(ov, 0.8 * a, big, 1 - 0.8 * a, 0, big)
            vtext(big, txt, VW // 2, VH - 46, 16, (255, 255, 255), anchor="c", alpha=a)
        if self.card_t > 0 and self.phase == "run" and not self.over:
            self.draw_stage_card(big)
        if self.hp == 1 and not self.over and int(self.t * 3) % 2 == 0:
            cv2.rectangle(big, (0, 0), (VW - 1, VH - 1), rgb(255, 40, 60), 4)
        if self.t < 9 and not self.over:
            a = 1.0 if self.t < 6 else (9 - self.t) / 3
            ov = big.copy()
            put(ov, "Tay trái: nhích lên/xuống = BAY   ·   Tay phải: co ngón = BẮN   ·   ULT: cử chỉ riêng của mỗi màn",
                (22, VH - 52), 0.45, (255, 255, 255), 1)
            cv2.addWeighted(ov, a * 0.9, big, 1 - a * 0.9, 0, big)
        if self.over:
            a = min(1.0, self.dead_t / 1.0)
            ov = (big * 0.35).astype(np.uint8)
            big[:] = cv2.addWeighted(big, 1 - a, ov, a, 0)
            if a > 0.5:
                vtext(big, "GAME OVER", VW // 2, VH // 2 - 24, 56, (90, 90, 255), bold=True, anchor="c", outline=2)
                vtext(big, f"{int(self.meters)}m   ·   XU {self.coins}   ·   BOSS HẠ {self.bosses_down}   ·   TIÊU DIỆT {self.kills}",
                      VW // 2, VH // 2 + 16, 21, (255, 255, 255), anchor="c")
                vtext(big, "Nhấn R hoặc giữ cử chỉ ULT để chơi lại", VW // 2, VH // 2 + 52, 17, (230, 230, 240), anchor="c")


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
    return vtext(img, text, org[0], org[1], max(12, int(scale * 31)), color, bold=th >= 3, shadow=shadow)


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
    put(panel, "NĂNG LƯỢNG" if game.energy < 100 else "ULT SẴN SÀNG!", (18, 108), 0.42, (255, 255, 255), 1, False)

    def row(y, label, ok):
        cv2.circle(panel, (20, y - 5), 6, (80, 230, 100) if ok else (70, 70, 90), -1)
        put(panel, label, (34, y), 0.42, (230, 230, 240), 1, False)

    row(146, f"TRAI bay y={gest.ly:.2f}", gest.has_l)
    row(170, f"PHAI ban curl={gest.curl:.2f}", gest.has_r)
    row(194, f"ULT cử chỉ {['ngón tay', 'nắm đấm', 'đôi cánh', 'chữ V'][gest.sign] if gest.sign >= 0 else '-'} {min(100, max(gest.ult_t, 0) / 0.3 * 100):.0f}%", gest.ult_sign)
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
    tips = ["Trái lên/xuống = BAY, phải co ngón = BẮN", "ULT màn này: " + ULT_INFO[game.stage % 4]["short"],
            "Boss màn 1: bom flash -> NHẮM MẮT", "Màn 2: tường A/B/C -> HÔ ký tự",
            "Phím: X mắt, 1/2/3 ABC, N qua màn, B boss"]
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


SHOW_CAM = [False]      # phim P: bat/tat khung camera + bang thong tin phia tren


def win_size():
    h = WIN_H if SHOW_CAM[0] else VH
    k = 1.5 if SHOW_CAM[0] else 1.9
    return int(WIN_W * k), int(h * k)


def compose(cam, game, gest, hands, fps, cam_ok):
    if not SHOW_CAM[0]:
        return game.render()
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


class Perception(threading.Thread):
    """Doc camera + nhan dang tay/mat o luong rieng de vong lap game chay 60 FPS doc lap voi toc do camera."""

    def __init__(self, cap, tracker, face, game):
        super().__init__(daemon=True)
        self.cap, self.tracker, self.face, self.game = cap, tracker, face, game
        self.lock = threading.Lock()
        self.cam = None
        self.hands = {}
        self.face_state = (False, 0.0)
        self.seq = 0
        self.t = time.time()
        self.dt = 1 / 30
        self.running = True

    def run(self):
        i, prev = 0, time.time()
        while self.running:
            ok, frame = self.cap.read()
            if not ok:
                time.sleep(0.01)
                continue
            frame = cv2.flip(frame, 1)
            h, w = frame.shape[:2]
            nw = int(h * CAM_W / CAM_H)
            x0 = max((w - nw) // 2, 0)
            cam = cv2.resize(frame[:, x0:x0 + nw], (CAM_W, CAM_H))
            hands = self.tracker.process(cam)
            i += 1
            fs = None
            if self.face and (self.game.need_eyes or i % 4 == 0):
                fs = self.face.process(cam)
            now = time.time()
            with self.lock:
                self.cam, self.hands = cam, hands
                if fs is not None:
                    self.face_state = fs
                self.dt = min(now - prev, 0.1)
                self.seq += 1
            prev = now

    def latest(self):
        with self.lock:
            return self.cam, self.hands, self.face_state, self.seq, self.dt


# ----------------------------------------------------------------- vong lap chinh
def main():
    global SFX
    ap = argparse.ArgumentParser()
    ap.add_argument("--cam", type=int, default=0)
    ap.add_argument("--swap", action="store_true")
    ap.add_argument("--nocam", action="store_true")
    ap.add_argument("--selftest", type=int, default=0)
    ap.add_argument("--mics", action="store_true", help="liet ke micro roi thoat")
    ap.add_argument("--mic", type=int, default=None, help="so thu tu micro (xem --mics)")
    ap.add_argument("--stage", type=int, default=1, help="bat dau o man so (1-4) de test")
    ap.add_argument("--noface", action="store_true", help="tat nhan dang nham mat (dung phim X)")
    ap.add_argument("--nosound", action="store_true", help="tat am thanh hieu ung")
    ap.add_argument("--nostory", action="store_true", help="bo qua doan cot truyen mo dau")
    ap.add_argument("--novoice", action="store_true", help="tat nhan dang giong noi (dung phim 1/2/3)")
    args = ap.parse_args()
    if not args.nosound and not getattr(args, "mics", False):
        SFX = Sfx()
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
    if not args.nostory and args.stage == 1:
        game.start_intro()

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
    cv2.namedWindow("Galaxy Runner", cv2.WINDOW_NORMAL)
    cv2.resizeWindow("Galaxy Runner", *win_size())   # phim F: toan man hinh, P: hien camera
    fullscreen = False
    key_y, key_until = 0.5, 0.0
    eyes, key_eyes, face_state, frame_i = Eyes(), False, (False, 0.0), 0
    last, fps = time.time(), 60.0
    percep, seen_seq, pend_shoot, pend_ult = None, 0, False, False
    pend_sign = None
    if cam_ok:
        percep = Perception(cap, tracker, face, game)
        percep.start()
    hands, out = {}, {"shoot": False, "ult": False}
    cam = np.full((CAM_H, CAM_W, 3), (30, 25, 25), np.uint8)
    if not cam_ok:
        put(cam, "KHONG CO CAMERA - dung phim", (60, CAM_H // 2), 0.8, (200, 200, 255), 2)
    FRAME = 1 / 60.0
    music_stage = None
    while True:
        if SFX is not None and SFX.ok and game.stage != music_stage:
            music_stage = game.stage
            SFX.set_music(music_stage)
        now = time.time()
        dt = min(now - last, 0.05)
        last = now
        fps = fps * 0.9 + (1 / max(dt, 1e-3)) * 0.1
        if percep:
            pcam, phands, face_state, seq, cdt = percep.latest()
            if seq != seen_seq and pcam is not None:      # co ket qua camera moi -> cap nhat cu chi 1 lan
                seen_seq = seq
                cam = pcam.copy() if SHOW_CAM[0] else pcam
                hands = phands
                o = gest.update(hands, cdt)
                pend_shoot |= o["shoot"]
                pend_ult |= o["ult"]
                if o.get("ult_sign") is not None:
                    pend_sign = o["ult_sign"]
            elif SHOW_CAM[0] and cam is pcam:
                cam = pcam.copy()
        out = {"shoot": pend_shoot, "ult": pend_ult, "ult_sign": pend_sign}
        pend_shoot = pend_ult = False
        pend_sign = None
        key = cv2.waitKey(1) & 0xFF
        if 65 <= key <= 90:
            key += 32
        inp = {"shoot": out["shoot"], "hold": gest.hold, "ult": out["ult"], "ult_sign": out.get("ult_sign"), "restart": False}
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
            inp["ult"], inp["ult_sign"] = True, None
        elif key == 13:
            inp["skip"] = True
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
        elif key == ord("f"):
            fullscreen = not fullscreen
            cv2.setWindowProperty("Galaxy Runner", cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN if fullscreen else cv2.WINDOW_NORMAL)
            if not fullscreen:
                cv2.resizeWindow("Galaxy Runner", *win_size())
        elif key == ord("m") and SFX is not None:
            SFX.toggle_music()
        elif key == ord("p"):
            SHOW_CAM[0] = not SHOW_CAM[0]
            if not fullscreen:
                cv2.resizeWindow("Galaxy Runner", *win_size())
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
        spare = FRAME - (time.time() - now)
        if spare > 0.001:
            time.sleep(spare)
        if cv2.getWindowProperty("Galaxy Runner", cv2.WND_PROP_VISIBLE) < 1:
            break
    if percep:
        percep.running = False
        percep.join(timeout=1.0)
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
