"""Sahte 'ekran': iki ayrı pencerede iki farklı partisyon. Beklenen: 2 eser bulunur, her biri için MIDI+WAV+PNG+JSON yazılır."""
import os, tempfile, cv2, numpy as np
from backend.pieces import split_screen
from backend.exporter import save_piece, summary

a = cv2.imread("tests/data/piyano_duman.jpeg"); b = cv2.imread("tests/data/ali_baba.jpeg")
S = np.full((1500, 2700, 3), (40, 40, 44), np.uint8)
a2 = cv2.resize(a, None, fx=2.2, fy=2.2, interpolation=cv2.INTER_CUBIC); S[40:40 + a2.shape[0], 40:40 + a2.shape[1]] = a2
b2 = cv2.resize(b, None, fx=2.4, fy=2.4, interpolation=cv2.INTER_CUBIC); S[60:60 + b2.shape[0], 1200:1200 + b2.shape[1]] = b2
pcs = split_screen(S)
print("bulunan eser:", len(pcs), [summary(p["result"])["notes"] for p in pcs])
assert len(pcs) == 2, "iki pencere iki eser olarak ayrılmalı"
d = tempfile.mkdtemp()
for i, p in enumerate(pcs): save_piece(p["img"], p["result"], d, f"eser_{i+1}")
files = sorted(os.listdir(d)); print(files)
assert sum(f.endswith(".mid") for f in files) == 2 and sum(f.endswith(".wav") for f in files) == 2
print("OK")
