"""Sentetik porte: bilinen 5 nota çiz, algılanan nota adlarını karşılaştır."""
import os
os.environ.setdefault("OMR_ENGINE", "klasik")   # bu test kural tabanlı motorun regresyon testidir; YOLO motoru tools/evaluate.py ile ölçülür
import cv2, numpy as np
from backend.detect import analyze_image
img = np.full((300, 900, 3), 255, np.uint8); top, d = 100, 16
for i in range(5): cv2.line(img, (20, top + i * d), (880, top + i * d), (0, 0, 0), 2)
bottom = top + 4 * d; want = [("E4", 0), ("G4", 2), ("B4", 4), ("D5", 6), ("C4", -2)]
for k, (nm, st) in enumerate(want):
    cx, cy = 150 + k * 130, int(bottom - st * d / 2)
    cv2.ellipse(img, (cx, cy), (11, 8), -20, 0, 360, (0, 0, 0), -1)
    cv2.line(img, (cx + 10, cy), (cx + 10, cy - 50), (0, 0, 0), 2)
    if st <= -2: cv2.line(img, (cx - 20, cy), (cx + 20, cy), (0, 0, 0), 2)   # ledger çizgisi
r = analyze_image(img)
got = [n["name"] for n in r["notes"]]; exp = [w[0] for w in want]
print("beklenen", exp, "bulunan", got, "->", "OK" if got == exp else "FARKLI")
