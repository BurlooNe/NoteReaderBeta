"""Test görseli (Ali Babanın Çiftliği): satırlar soldan sağa tam okunmalı; her ölçü 4 vuruş olmalı.
Çalıştır:  python -m tests.regression_test"""
import os
os.environ.setdefault("OMR_ENGINE", "klasik")   # bu test kural tabanlı motorun regresyon testidir; YOLO motoru tools/evaluate.py ile ölçülür
import cv2
from backend.detect import analyze_image

TRUTH = [
 "C4:0.5 |repeat_start| F4:1 F4:1 F4:1 A4:1 |bar| G4:0.5 F4:0.5 E4:0.5 F4:0.5 G4:2 |bar| G4:1 G4:1 G4:1 B♭4:1 |bar| A4:0.5 G4:0.5 F4:0.5 G4:0.5 A4:2",
 "C5:2 C5:2 |bar| D5:0.5 C5:0.5 B♭4:0.5 A4:0.5 B♭4:2 |bar| B♭4:0.5 A4:0.5 G4:0.5 F4:0.5 G4:1 C5:1 |bar| A4:1 G4:1 F4:1 R0.5 C4:0.5 |repeat_end| A4:1 G4:1 F4:1 R1",
]
r = analyze_image(cv2.imread("tests/data/ali_baba.jpeg"))
BARS = {"bar", "double", "final"}
ok = True
for si, s in enumerate(r["staves"]):
    got = []
    for e in s["events"]:
        if e["type"] == "bar": got.append("|%s|" % ("bar" if e["kind"] in BARS else e["kind"]))
        elif e["type"] == "rest": got.append("R%g" % e["dur"])
        else: got.append("%s:%g" % (e["name"], e["dur"]))
    got = " ".join(got)
    # satır sonundaki bitiş çizgisi karşılaştırmaya girmez
    got = got.rsplit(" |", 1)[0] if got.endswith("|") else got
    same = got == TRUTH[si]
    ok &= same
    print("porte", si + 1, "OK" if same else "FARKLI")
    if not same: print("  beklenen:", TRUTH[si], "\n  bulunan :", got)
bad = [m for m in r["measures"] if m["status"] not in ("ok", "pickup")]
print("ölçü denetimi:", "tamam" if not bad else bad)
raise SystemExit(0 if ok and not bad else 1)
