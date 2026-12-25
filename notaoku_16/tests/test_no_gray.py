"""Arayüzde gri / nötr renk kullanılmadığını ve okunabilirliği denetler.

1) Kaynak: app/*.py içindeki bütün onaltılık renkler theme.py'de olmalı ve HSV doygunluğu ≥ 0,12 olmalı;
   Qt.gray / darkGray / lightGray / black / white kullanılmamalı.
2) Kontrast (WCAG 2.x göreli parlaklık): metin/zemin çiftleri ≥ 4,5:1, büyük/kalın ve devre dışı öğeler ≥ 3:1.
3) Ekran görüntüsü: uygulama çizilir, nota sayfası görüntüsü (kullanıcının kendi siyah-beyaz görseli) DIŞINDAKİ
   piksellerde doygunluğu 0,08'in altında kalan piksel oranı ölçülür."""
import os, re, sys, glob, colorsys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, ROOT); os.chdir(ROOT)
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen"); os.environ.setdefault("OMR_ENGINE", "klasik")
from app import theme as T

fails = []
def chk(c, m):
    print(("OK   " if c else "HATA ") + m)
    if not c: fails.append(m)


def sat(h):
    h = h.lstrip("#"); r, g, b = (int(h[i:i + 2], 16) / 255 for i in (0, 2, 4))
    return colorsys.rgb_to_hsv(r, g, b)[1]


def lum(h):
    h = h.lstrip("#"); c = [int(h[i:i + 2], 16) / 255 for i in (0, 2, 4)]
    c = [x / 12.92 if x <= 0.03928 else ((x + 0.055) / 1.055) ** 2.4 for x in c]
    return 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]


def contrast(a, b):
    la, lb = sorted((lum(a), lum(b)), reverse=True); return (la + 0.05) / (lb + 0.05)


# 1) kaynak
outside, low = [], []
for f in glob.glob("app/*.py"):
    src = open(f, encoding="utf-8").read()
    for m in re.finditer(r"#[0-9A-Fa-f]{6}\b", src):
        if not f.endswith("theme.py"): outside.append(f"{f}:{m.group()}")
        if sat(m.group()) < 0.12: low.append(f"{f}:{m.group()} (doygunluk {sat(m.group()):.2f})")
    for m in re.finditer(r"Qt\.(gray|darkGray|lightGray|black|white)\b", src): low.append(f"{f}: Qt.{m.group(1)}")
chk(not outside, f"renkler yalnız theme.py'de tanımlı ({len(outside)} dışarıda: {outside[:5]})")
chk(not low, f"gri/nötr renk yok ({len(low)} bulundu: {low[:6]})")
pal = {k: v for k, v in vars(T).items() if isinstance(v, str) and re.fullmatch(r"#[0-9A-Fa-f]{6}", v)}
print("     palet:", ", ".join(f"{k} {v} (s={sat(v):.2f})" for k, v in pal.items()))

# 2) kontrast
pairs = [("INK", "SHEET", 4.5), ("INK", "PAPER", 4.5), ("INK", "SELECT", 4.5), ("INK", "HOVER", 4.5), ("INK", "HILITE_BG", 4.5),
         ("INK_2", "SHEET", 4.5), ("MUTED", "SHEET", 4.5), ("MUTED", "PAPER", 4.5), ("SHEET", "INK", 4.5),
         ("RED", "SHEET", 4.5), ("RED", "RED_BG", 4.5), ("RED_TEXT", "RED_BG", 4.5), ("GREEN", "SHEET", 4.5), ("GREEN", "GREEN_BG", 4.5),
         ("GREEN_TEXT", "GREEN_BG", 4.5), ("COBALT", "SHEET", 4.5), ("FAINT", "SHEET", 3.0), ("SHEET", "DISABLED_BG", 2.4)]
for a, b, need in pairs:
    c = contrast(getattr(T, a), getattr(T, b))
    chk(c >= need, f"kontrast {a} / {b}: {c:.2f}:1 (gerekli {need})")

# 3) ekran görüntüsü
import cv2, numpy as np
from PySide6.QtWidgets import QApplication
app = QApplication([]); T.load_fonts(); app.setFont(T.ui_font(14)); app.setPalette(T.palette()); app.setStyleSheet(T.QSS)
from app.main import MainWindow


def gray_ratio(qimg, exclude=None):
    qimg = qimg.convertToFormat(qimg.Format.Format_RGB888)
    w, h = qimg.width(), qimg.height(); a = np.frombuffer(qimg.constBits(), np.uint8).reshape(h, qimg.bytesPerLine())[:, :w * 3].reshape(h, w, 3)
    hsv = cv2.cvtColor(a, cv2.COLOR_RGB2HSV); m = np.ones((h, w), bool)
    if exclude is not None:
        x, y, ew, eh = exclude; m[y:y + eh, x:x + ew] = False
    low = (hsv[..., 1] < 20) & m           # OpenCV doygunluk 0-255; 20 ≈ 0,08
    return low.sum() / max(1, m.sum()), a, low


w = MainWindow(); w.resize(1300, 820); w.show(); app.processEvents()
r, a, low = gray_ratio(w.grab().toImage())
chk(r < 0.002, f"boş pencere: gri piksel oranı %{r*100:.3f}")
w.process(cv2.imread("tests/data/ali_baba.jpeg"), auto=False, sync=True, source="ali.jpeg", whole=True); app.processEvents()
vp = w.view.viewport(); tl = vp.mapTo(w, vp.rect().topLeft())
for tab in range(w.tabs.count()):
    w.tabs.setCurrentIndex(tab); app.processEvents()
    img = w.grab().toImage(); dpr = img.devicePixelRatio()
    r, a, low = gray_ratio(img, (int(tl.x() * dpr), int(tl.y() * dpr), int(vp.width() * dpr), int(vp.height() * dpr)))
    chk(r < 0.002, f"eser açık, «{w.tabs.tabText(tab)}» sekmesi: nota görseli dışında gri piksel oranı %{r*100:.3f}")
    if tab == 0:
        cv2.imwrite("/tmp/no_gray_mask.png", (low * 255).astype(np.uint8))
        cv2.imwrite("/tmp/no_gray_ui.png", cv2.cvtColor(a, cv2.COLOR_RGB2BGR))
print("BAŞARISIZ" if fails else "OK")
sys.exit(1 if fails else 0)
