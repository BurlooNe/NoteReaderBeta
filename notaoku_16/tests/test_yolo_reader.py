"""YOLO çıktısı üzerindeki projeye özgü işlem (backend/yolo_reader.py), eğitilmiş model OLMADAN sınanır:
sentetik test sayfasının gerçek etiketleri "kusursuz tespit" gibi verilir (kahin modu). Böylece yalnız okuyucunun
(porte atama, perde, süre, ölçü) doğruluğu ölçülür; modelin başarımı hakkında bir şey söylemez.
Veri yoksa önce:  python -m tools.synth_dataset --train 100 --val 20 --test 30"""
import os, sys, glob, json
import cv2, numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, ROOT)
from backend import detect as DT
from backend.yolo_reader import build_result
from tools.evaluate import read_labels, task_metrics

files = sorted(glob.glob(os.path.join(ROOT, "datasets/synth/test/temiz/images/*.png")))[:5]
if not files: print("ATLANDI: datasets/synth yok"); sys.exit(0)
agg = []
for f in files:
    name = os.path.splitext(os.path.basename(f))[0]; img = cv2.imread(f); H, W = img.shape[:2]
    gts = read_labels(f.replace("/images/", "/labels/").replace(".png", ".txt"), W, H)
    truth = json.load(open(os.path.join(ROOT, "datasets/synth/test/truth", name + ".json")))
    pimg, bw, staves, lines = DT.prepare(img); k = pimg.shape[1] / W
    d = float(np.median([np.diff(s).mean() for s in staves])); nl = DT.remove_lines(bw, lines, d)
    base = DT.analyze_rows(pimg, bw, lines, staves, nl)
    res = build_result(base, staves, nl, bw, [dict(g, conf=1.0, box=[v * k for v in g["box"]]) for g in gts], 0.25)
    assert res["engine"] == "yolo" and all(e.get("src") == "yolo" for s in res["staves"] for e in s["events"] if e["type"] == "note")
    tm = task_metrics(res, truth); agg.append(tm)
    print(f"{name}: nota recall {tm['nota_recall']:.3f}  süre {tm['sure_dogru']:.3f}  ölçü {tm['olcu_tamam']:.3f}")
r = np.mean([t["nota_recall"] for t in agg]); s = np.mean([t["sure_dogru"] for t in agg])
print(f"ortalama: nota recall {r:.3f}, süre doğruluğu {s:.3f}")
assert r > 0.95 and s > 0.8, "okuyucu kahin tespitlerle beklenen düzeyin altında"
# eşik: conf altındaki tespitler okumaya girmemeli
low = build_result(base, staves, nl, bw, [dict(g, conf=0.1, box=[v * k for v in g["box"]]) for g in gts], 0.25)
assert sum(1 for s_ in low["staves"] for e in s_["events"] if e["type"] == "note") == 0
print("OK")
