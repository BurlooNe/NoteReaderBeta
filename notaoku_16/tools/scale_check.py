"""Aynı görselin farklı boyutlarda (porte aralığı değişir) okunması: ölçek bağımlı eşik var mı?
Gerçek görseller (Ali Baba: perde+süre referanslı, Kolay Değildir: perde sınıfı referanslı) ve sentetik sayfalar.
Kullanım: python -m tools.scale_check"""
import os, sys, glob, json
import cv2, numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "tests"))
from backend import detect as DT
from real_refs import REFS
from tools.evaluate import task_metrics


def d_of(res):
    L = [s["lines"] for s in res["staves"]]
    return float(np.median([(l[4] - l[0]) / 4 for l in L])) if L else 0


def main():
    for eng in ("klasik", "yolo"):
        for f, scales in (("ali_baba.jpeg", (0.75, 1.0, 1.5, 2.0, 3.0)), ("kolay_degildir.jpg", (0.6, 0.8, 1.0, 1.5))):
            img0 = cv2.imread(os.path.join(ROOT, "tests/data", f))
            for k in scales:
                img = cv2.resize(img0, None, fx=k, fy=k, interpolation=cv2.INTER_AREA if k < 1 else cv2.INTER_CUBIC)
                r = DT.analyze_image(img, engine=eng); sc = REFS[f]["score"](r)
                ok = sum(m["status"] in ("ok", "pickup") for m in r["measures"])
                print(f"{eng:6s} {f:20s} x{k:<4} genişlik {img.shape[1]:5d}  d={d_of(r):5.1f}  hane {r.get('meter') or '-':4s} "
                      f"ölçü {ok}/{len(r['measures'])}  " + "  ".join(f"{a}={b}" for a, b in sc.items() if a in ("nota_recall", "sure_dogru", "perde_dogru", "olcu_tamam")))
        # sentetik: ilk 6 temiz sayfa, küçültülmüş (d≈7-9, uygulama 12'ye büyütür) ve sayfanın sol yarısı büyütülmüş (d≈18-24)
        for k in (0.6, 1.0):
            agg = []
            for f in sorted(glob.glob(os.path.join(ROOT, "datasets/synth/test/temiz/images/*.png")))[:6]:
                t = json.load(open(os.path.join(ROOT, "datasets/synth/test/truth", os.path.basename(f)[:-4] + ".json")))
                img = cv2.resize(cv2.imread(f), None, fx=k, fy=k, interpolation=cv2.INTER_AREA if k < 1 else cv2.INTER_CUBIC)
                r = DT.analyze_image(img, engine=eng); agg.append(task_metrics(r, t))
            print(f"{eng:6s} sentetik 6 sayfa x{k}: nota recall {np.mean([a['nota_recall'] for a in agg]):.3f}  süre {np.mean([a['sure_dogru'] for a in agg]):.3f}  ölçü {np.mean([a['olcu_tamam'] for a in agg]):.3f}")


if __name__ == "__main__":
    main()
