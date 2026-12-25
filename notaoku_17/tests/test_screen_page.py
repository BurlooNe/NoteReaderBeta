"""Ekranı tara: ekranda açık TEK bir sayfa, boyutu ne olursa olsun tek eser olarak ve bütün porteleriyle bulunmalı.
Koyu masaüstü + görüntüleyici penceresi içinde sayfa, 3 boyutta (2880x1800 ekran). Yan yana iki sayfa iki eser olmalı."""
import os, sys
os.environ.setdefault("OMR_ENGINE", "klasik")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, ROOT); os.chdir(ROOT)
import cv2, numpy as np
from backend.pieces import split_screen
from backend.detect import analyze_image

fails = []
def chk(c, m):
    print(("OK   " if c else "HATA ") + m)
    if not c: fails.append(m)


def screen(page, page_h, sw=2880, sh=1800, x=500, y=90):
    S = np.full((sh, sw, 3), (36, 36, 40), np.uint8); S[0:60] = (60, 60, 66); S[60:, 0:260] = (48, 48, 54)
    cv2.rectangle(S, (x - 20, y - 10), (x + 1700, sh - 10), (230, 230, 232), -1)
    k = min(page_h / page.shape[0], 1650 / page.shape[1])
    pg = cv2.resize(page, None, fx=k, fy=k, interpolation=cv2.INTER_AREA if k < 1 else cv2.INTER_CUBIC)[:sh - y - 20]
    S[y:y + pg.shape[0], x:x + pg.shape[1]] = pg
    return S


for f in ("kolay_degildir.jpg", "piyano_duman.jpeg", "ali_baba.jpeg"):
    page = cv2.imread(f"tests/data/{f}"); n = len(analyze_image(page)["staves"])
    for ph in (1700, 1100, 800):
        pcs = split_screen(screen(page, ph), yolo=False)
        st = [len(p["result"]["staves"]) for p in pcs]
        chk(len(pcs) == 1 and st[0] == n, f"{f}, ekranda {ph} px yükseklik: {len(pcs)} eser, porte {st} (sayfada {n})")
S = np.full((1800, 2880, 3), (36, 36, 40), np.uint8)
a = cv2.resize(cv2.imread("tests/data/kolay_degildir.jpg"), None, fx=1.1, fy=1.1); b = cv2.resize(cv2.imread("tests/data/piyano_duman.jpeg"), None, fx=2.6, fy=2.6)
S[60:60 + a.shape[0], 80:80 + a.shape[1]] = a; S[100:100 + b.shape[0], 1450:1450 + b.shape[1]] = b
pcs = split_screen(S, yolo=False)
chk(len(pcs) == 2, f"yan yana iki sayfa: {len(pcs)} eser")
print("BAŞARISIZ" if fails else "OK"); sys.exit(1 if fails else 0)
