"""Ölçü hatalarının hangi aşamadan geldiğini ayırır (sentetik test sayfalarında gerçek referansla).

Her sayfa için:
  hane     : okunan/tahmin edilen ölçü vuruşu (beats) referanstaki ölçü hanesiyle aynı mı
  çizgi    : okunan ölçü sayısı referansla aynı mı (ölçü çizgisi kaçırma/fazlalık)
  ölçü     : ölçü toplamı referans ölçü toplamıyla aynı mı (ölçü sayısı tutuyorsa sıra sıra karşılaştırılır)
  durum    : uygulamanın "tutuyor" dediği ölçüler gerçekte doğru mu; "tutmuyor" dediklerinin kaçı aslında doğru
Kullanım:
  python -m tools.measure_diag [--engine klasik|yolo|oracle] [--cond temiz] [--limit 30] [--scale 1.0]"""
import os, sys, glob, json, argparse
import cv2, numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, ROOT)
from backend import detect as DT


def read(img, engine, label_path=None):
    if engine != "oracle":
        return DT.analyze_image(img, engine=engine)
    from tools.evaluate import read_labels, _rot_box
    from backend.yolo_reader import build_result
    H, W = img.shape[:2]; gts = read_labels(label_path, W, H)
    pimg, bw, staves, lines = DT.prepare(img); k = pimg.shape[1] / W
    if not staves: return dict(staves=[], measures=[], beats=0)
    d = float(np.median([np.diff(s).mean() for s in staves])); nl = DT.remove_lines(bw, lines, d)
    base = DT.analyze_rows(pimg, bw, lines, staves, nl)
    return build_result(base, staves, nl, bw, [dict(x, conf=1.0, box=_rot_box([v * k for v in x["box"]], DT.LAST_DESKEW, pimg.shape)) for x in gts], 0.0)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--engine", default="klasik"); ap.add_argument("--cond", default="temiz")
    ap.add_argument("--limit", type=int, default=30); ap.add_argument("--scale", type=float, default=1.0); ap.add_argument("--json")
    a = ap.parse_args()
    files = sorted(glob.glob(os.path.join(ROOT, f"datasets/synth/test/{a.cond}/images/*.png")))[:a.limit]
    rows = []
    for f in files:
        name = os.path.splitext(os.path.basename(f))[0]
        truth = json.load(open(os.path.join(ROOT, "datasets/synth/test/truth", name + ".json")))
        img = cv2.imread(f)
        if a.scale != 1.0: img = cv2.resize(img, None, fx=a.scale, fy=a.scale, interpolation=cv2.INTER_AREA if a.scale < 1 else cv2.INTER_CUBIC)
        r = read(img, a.engine, f.replace("/images/", "/labels/").replace(".png", ".txt"))
        ms = r.get("measures", []); tm = truth["measures"]
        same_n = len(ms) == len(tm)
        tot_ok = sum(abs(m["total"] - t) < 0.01 for m, t in zip(ms, tm)) if same_n else None
        st_ok = [m for m in ms if m["status"] in ("ok", "pickup")]
        # "tutuyor" denilen ama referansta farklı / "tutmuyor" denilen ama referansta doğru (yalnız ölçü sayısı tutuyorsa)
        false_ok = sum(1 for m, t in zip(ms, tm) if m["status"] in ("ok", "pickup") and abs(m["total"] - t) > 0.01) if same_n else None
        false_bad = sum(1 for m, t in zip(ms, tm) if m["status"] not in ("ok", "pickup") and abs(m["total"] - t) < 0.01) if same_n else None
        rows.append(dict(page=name, beats_true=truth["beats"], beats_read=r.get("beats"), beats_src=r.get("beats_source", "tahmin"),
                         n_true=len(tm), n_read=len(ms), totals_ok=tot_ok, status_ok=len(st_ok), false_ok=false_ok, false_bad=false_bad))
    n = len(rows)
    hane = sum(r["beats_read"] == r["beats_true"] for r in rows)
    cizgi = sum(r["n_read"] == r["n_true"] for r in rows)
    tm = sum(r["n_true"] for r in rows); tot = sum(r["totals_ok"] or 0 for r in rows if r["totals_ok"] is not None)
    tm_same = sum(r["n_true"] for r in rows if r["totals_ok"] is not None)
    fo = sum(r["false_ok"] or 0 for r in rows); fb = sum(r["false_bad"] or 0 for r in rows)
    print(f"[{a.engine} · {a.cond} · ölçek {a.scale}] {n} sayfa")
    print(f"  ölçü hanesi doğru           : {hane}/{n}   (kaynak: {', '.join(sorted({r['beats_src'] for r in rows}))})")
    print(f"  ölçü sayısı doğru           : {cizgi}/{n}")
    print(f"  ölçü toplamı doğru          : {tot}/{tm_same} (ölçü sayısı tutan sayfalarda)")
    print(f"  'tutuyor' deyip yanlış olan : {fo}   'tutmuyor' deyip doğru olan: {fb}")
    for r in rows:
        if r["beats_read"] != r["beats_true"]: print(f"    hane hatası {r['page']}: gerçek {r['beats_true']}, okunan {r['beats_read']}")
    if a.json: json.dump(rows, open(a.json, "w"), indent=1)
    return rows


if __name__ == "__main__":
    main()
