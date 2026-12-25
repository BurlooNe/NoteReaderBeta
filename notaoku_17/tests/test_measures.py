"""Ölçü okuma ve denetimi: ölçü hanesi, öncü ölçü, ölçü seçimi, ölçek bağımlı eşik."""
import os, sys, glob, json
os.environ.setdefault("OMR_ENGINE", "klasik")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, ROOT); os.chdir(ROOT)
import cv2
from backend import detect as DT, rowreader as R, editing as ED

fails = []
def chk(c, m):
    print(("OK   " if c else "HATA ") + m)
    if not c: fails.append(m)

# 1) ölçü hanesi gerçek görsellerde
for f in ("ali_baba.jpeg", "kolay_degildir.jpg", "piyano_duman.jpeg"):
    r = DT.analyze_image(cv2.imread(f"tests/data/{f}"))
    chk(r.get("meter") == "4/4" and r["beats_source"] == "ölçü hanesi", f"{f}: ölçü hanesi {r.get('meter')} ({r['beats_source']})")
# 2) sentetik temiz sayfalar (referans hanesi bilinen; 2/4, 3/4, 4/4)
files = sorted(glob.glob("datasets/synth/test/temiz/images/*.png"))
if files:
    ok = 0
    for f in files:
        t = json.load(open("datasets/synth/test/truth/" + os.path.basename(f)[:-4] + ".json"))
        r = DT.analyze_image(cv2.imread(f)); ok += r.get("meter") == f"{t['beats']}/4"
    chk(ok >= 0.95 * len(files), f"sentetik temiz: hane {ok}/{len(files)} sayfada doğru okundu")
else:
    print("ATLANDI sentetik veri yok")
# 3) öncü ölçü: ilk ölçü 1 vuruş, son ölçü 3 vuruş -> ikisi de tutuyor
ev = lambda x, d: dict(type="note", x=x, dur=d, conf=1.0)
bar = lambda x: dict(type="bar", x=x, kind="bar")
rows = [[ev(10, 1), bar(20), ev(30, 1), ev(40, 1), ev(50, 1), ev(60, 1), bar(70), ev(80, 1), ev(90, 1), ev(100, 1)]]
b, ms = R.measure_report(rows, 4.0, ds=[10])
chk([m["status"] for m in ms] == ["pickup", "ok", "pickup"], f"öncü ölçü + tamamlayan son ölçü: {[m['status'] for m in ms]}")
# 4) boş ölçü eşiği porte aralığıyla ölçeklenir (önce sabit 40 px)
rows = [[ev(10, 4), bar(100), bar(125), ev(140, 4), bar(200)]]
_, small = R.measure_report(rows, 4.0, ds=[6]); _, big = R.measure_report(rows, 4.0, ds=[12])
chk(any(m["status"] == "empty" for m in small) and not any(m["status"] == "empty" for m in big),
    "25 px'lik çizgi arası: d=6'da boş ölçü (4 aralık), d=12'de çift çizgi sayılır")
# 5) ölçü seçimi: 4/4 sayfada 3/4 seçilince ölçüler tutmaz, otomatik geri getirir
r = DT.analyze_image(cv2.imread("tests/data/ali_baba.jpeg")); ED.ensure_ids(r)
n_ok = lambda r: sum(m["status"] in ("ok", "pickup") for m in r["measures"])
a = n_ok(r); ED.set_meter(r, "3/4"); b_ = n_ok(r); ED.set_meter(r, None); c = n_ok(r)
chk(b_ < a and c == a and r["beats_source"] == "ölçü hanesi", f"elle 3/4: {a} -> {b_} tutan ölçü; otomatiğe dönünce {c} ({r['beats_source']})")
print("BAŞARISIZ" if fails else "OK"); sys.exit(1 if fails else 0)
