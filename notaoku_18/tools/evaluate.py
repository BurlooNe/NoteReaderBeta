"""NotaOku değerlendirmesi: YOLO tespiti + uçtan uca nota okuma, sabit test kümesinde.

Kullanım (proje kökünden):
  python -m tools.evaluate datasets/synth --out results            # model + kural tabanlı karşılaştırma
  python -m tools.evaluate datasets/synth --out results/oracle --oracle   # okuyucu üst sınırı (etiketler = tespit)
  python -m tools.evaluate datasets/synth --real                     # ayrıca tests/data gerçek görselleri (görev ölçütü)

Ölçülenler
  Tespit (yalnız YOLO; referans = üreticinin kesin kutuları, IoU>=0,5):
    eşik başına sınıf bazında precision / recall / F1; sınıf bazında AP50, mAP50, mAP50-95 (kendi hesabımız,
    VOC tarzı tüm noktalı interpolasyon; karolu sayfa çıkarımıyla, yani uygulamanın kullandığı yolla).
  Görev (iki motor da; referans = üreticinin perde/süre listesi):
    nota_recall  = perdesi doğru eşleşen nota / referans nota      (perde = MIDI numarası)
    nota_precision = perdesi doğru eşleşen nota / okunan nota
    sure_dogru   = eşleşen notalardan süresi de doğru olanların oranı
    olcu_tamam   = vuruş toplamı tutan ölçü / okunan ölçü
    tam_dogru_sayfa = her notası (perde+süre) doğru ve sayısı eşit sayfa oranı
  Hız: sayfa başına ms ve FPS (YOLO çıkarımı ve bütün okuma ayrı), donanım bilgisi.
Çıktı: <out>/detection_thresholds.csv, detection_ap.csv, task_metrics.csv, timing.json, summary.json,
       examples/ (en iyi ve en kötü sayfaların kutulu görselleri)
"""
import argparse, csv, glob, json, os, platform, sys, time
import numpy as np, cv2

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, ROOT)
from backend.omr_classes import CLASSES
from backend import detect as DT
from backend.yolo_adapter import SymbolDetector

THRESHOLDS = [0.1, 0.25, 0.4, 0.5, 0.7]


# ------------------------------------------------------------------ yardımcılar
def read_labels(path, W, H):
    out = []
    if not os.path.exists(path): return out
    for ln in open(path):
        p = ln.split()
        if len(p) != 5: continue
        c, x, y, w, h = int(p[0]), *map(float, p[1:])
        out.append(dict(cls=CLASSES[c], box=[(x - w / 2) * W, (y - h / 2) * H, (x + w / 2) * W, (y + h / 2) * H], conf=1.0))
    return out


def _rot_box(b, a, shape):
    """Kutuyu prepare()'in uyguladığı eğim düzeltmesiyle aynı dönüşüme sokar (kahin modu için)."""
    if not a: return b
    h, w = shape[:2]; M = cv2.getRotationMatrix2D((w / 2, h / 2), a, 1.0)
    x0, y0, x1, y1 = b; p = np.array([[x0, y0, 1], [x1, y0, 1], [x0, y1, 1], [x1, y1, 1]], float) @ M.T
    cx, cy = p[:, 0].mean(), p[:, 1].mean(); hw_, hh = (x1 - x0) / 2, (y1 - y0) / 2      # boyut korunur, yalnız merkez taşınır
    return [cx - hw_, cy - hh, cx + hw_, cy + hh]


def iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0])); iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy; u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / u if u > 0 else 0.0


def match(dets, gts, thr):
    """Açgözlü eşleştirme (güvene göre). -> tp bayrakları (dets sırasıyla), eşleşen gt sayısı"""
    order = sorted(range(len(dets)), key=lambda i: -dets[i]["conf"]); used = set(); tp = [False] * len(dets)
    for i in order:
        best, bj = thr, None
        for j, g in enumerate(gts):
            if j in used or g["cls"] != dets[i]["cls"]: continue
            v = iou(dets[i]["box"], g["box"])
            if v >= best: best, bj = v, j
        if bj is not None: used.add(bj); tp[i] = True
    return tp


def ap_voc(conf, tp, npos):
    if npos == 0: return None
    if not len(conf): return 0.0
    o = np.argsort(-np.asarray(conf)); t = np.asarray(tp)[o].astype(float)
    ctp, cfp = np.cumsum(t), np.cumsum(1 - t)
    rec = ctp / npos; prec = ctp / np.maximum(ctp + cfp, 1e-9)
    mrec = np.concatenate([[0], rec, [1]]); mpre = np.concatenate([[0], prec, [0]])
    for i in range(len(mpre) - 2, -1, -1): mpre[i] = max(mpre[i], mpre[i + 1])
    idx = np.nonzero(mrec[1:] != mrec[:-1])[0]
    return float(np.sum((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1]))


def tokens_pred(res):
    out = []
    for s in res["staves"]:
        for e in s["events"]:
            if e["type"] == "note": out.append(("N", int(e["midi"]), float(e["dur"])))
            elif e["type"] == "rest": out.append(("R", 0, float(e["dur"])))
    return out


def tokens_truth(t):
    return [("N", n["midi"], n["dur"]) if n["kind"] == "note" else ("R", 0, n["dur"]) for n in t["notes"]]


def align(a, b):
    """Düzenleme uzaklığıyla hizalama (tür+perde eşitse eşleşir). -> [(i, j)] eşleşen çiftler"""
    n, m = len(a), len(b); D = np.zeros((n + 1, m + 1), np.int32); D[:, 0] = np.arange(n + 1); D[0, :] = np.arange(m + 1)
    for i in range(1, n + 1):
        ai = a[i - 1][:2]
        for j in range(1, m + 1):
            D[i, j] = min(D[i - 1, j] + 1, D[i, j - 1] + 1, D[i - 1, j - 1] + (0 if ai == b[j - 1][:2] else 1))
    i, j, pairs = n, m, []
    while i > 0 and j > 0:
        if a[i - 1][:2] == b[j - 1][:2] and D[i, j] == D[i - 1, j - 1]: pairs.append((i - 1, j - 1)); i -= 1; j -= 1
        elif D[i, j] == D[i - 1, j - 1] + 1: i -= 1; j -= 1
        elif D[i, j] == D[i - 1, j] + 1: i -= 1
        else: j -= 1
    return pairs[::-1]


def task_metrics(res, truth):
    p, t = tokens_pred(res), tokens_truth(truth)
    pairs = align(p, t)
    pn = [k for k, x in enumerate(p) if x[0] == "N"]; tn = [k for k, x in enumerate(t) if x[0] == "N"]
    mn = [(i, j) for i, j in pairs if p[i][0] == "N"]
    dur_ok = sum(1 for i, j in mn if abs(p[i][2] - t[j][2]) < 1e-6)
    ms = res.get("measures", [])
    exact = len(p) == len(t) and len(pairs) == len(t) and all(abs(p[i][2] - t[j][2]) < 1e-6 for i, j in pairs)
    return dict(ref_notes=len(tn), read_notes=len(pn), pitch_match=len(mn),
                nota_recall=len(mn) / max(1, len(tn)), nota_precision=len(mn) / max(1, len(pn)),
                sure_dogru=dur_ok / max(1, len(mn)), olcu_tamam=sum(m["status"] in ("ok", "pickup") for m in ms) / max(1, len(ms)),
                olcu_sayisi=len(ms), ref_olcu=len(truth["measures"]), tam_dogru=bool(exact))


def draw(img, dets, gts=None, title=""):
    v = img.copy() if img.ndim == 3 else cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    if gts:
        for g in gts: x0, y0, x1, y1 = map(int, g["box"]); cv2.rectangle(v, (x0, y0), (x1, y1), (200, 200, 200), 1)
    for d in dets:
        x0, y0, x1, y1 = map(int, d["box"]); col = (46, 125, 50) if d.get("ok", True) else (40, 40, 200)
        cv2.rectangle(v, (x0, y0), (x1, y1), col, 1)
        cv2.putText(v, f"{d['cls'].replace('notehead_', 'n_').replace('rest_', 'r_')} {d['conf']:.2f}", (x0, max(8, y0 - 2)), 0, 0.28, col, 1, cv2.LINE_AA)
    if title: cv2.putText(v, title, (8, 18), 0, 0.5, (0, 0, 180), 1, cv2.LINE_AA)
    return v


def hw():
    cpu = platform.processor() or ""
    try:
        for ln in open("/proc/cpuinfo"):
            if ln.startswith("model name"): cpu = ln.split(":", 1)[1].strip(); break
    except OSError: pass
    import torch
    return dict(cpu=cpu, cores=os.cpu_count(), torch_threads=torch.get_num_threads(), gpu=bool(torch.cuda.is_available()),
                python=platform.python_version(), platform=platform.platform())


# ------------------------------------------------------------------ ana akış
def main():
    ap = argparse.ArgumentParser(); ap.add_argument("data"); ap.add_argument("--out", default="results")
    ap.add_argument("--weights", default=os.path.join(ROOT, "models", "omr.pt")); ap.add_argument("--oracle", action="store_true")
    ap.add_argument("--conditions", default="temiz,jpeg,bulanik,gurultu,dusuk_coz,egik"); ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--real", action="store_true"); ap.add_argument("--app-conf", type=float, default=0.25)
    a = ap.parse_args(); os.makedirs(f"{a.out}/examples", exist_ok=True)
    for f_ in glob.glob(f"{a.out}/examples/*.png"): os.remove(f_)          # önceki çalıştırmanın örnekleri karışmasın
    det = SymbolDetector(a.weights)
    if not a.oracle and not det.available:
        raise SystemExit(f"YOLO kullanılamıyor: {det.status()}  (eğitim için tools/train_yolo.py)")
    conds = a.conditions.split(",")
    thr_rows, ap_rows, task_rows, timing = [], [], [], dict(hardware=hw(), yolo_ms=[], yolo_tiles=[], page_ms={"yolo": [], "klasik": []})
    per_cond_dets = {c: [] for c in conds}       # [(dets, gts)]
    import backend.yolo_adapter as YA
    for cond in conds:
        files = sorted(glob.glob(f"{a.data}/test/{cond}/images/*.png"))
        if a.limit: files = files[:a.limit]
        for f in files:
            name = os.path.splitext(os.path.basename(f))[0]
            img = cv2.imread(f); H, W = img.shape[:2]
            gts = read_labels(f"{a.data}/test/{cond}/labels/{name}.txt", W, H)
            truth = json.load(open(f"{a.data}/test/truth/{name}.json"))
            # --- tespit (sayfa ölçeğinde, d=12 üretildi)
            if a.oracle: dets = [dict(g, conf=1.0) for g in gts]
            else:
                dets = det.detect_page(img, 12.0, conf=0.05); timing["yolo_ms"].append(det.last_ms); timing["yolo_tiles"].append(det.last_tiles)
            per_cond_dets[cond].append((dets, gts))
            # --- uçtan uca okuma: iki motor
            for eng in (["yolo"] if a.oracle else ["yolo", "klasik"]):
                t0 = time.perf_counter()
                if a.oracle:
                    pimg, bw, staves, lines = DT.prepare(img); k = pimg.shape[1] / W
                    if not staves: res = dict(staves=[], measures=[])      # porte bulunamadı: okuma boş sayılır
                    else:
                        d = float(np.median([np.diff(s).mean() for s in staves])); nl = DT.remove_lines(bw, lines, d)
                        base = DT.analyze_rows(pimg, bw, lines, staves, nl)
                        from backend.yolo_reader import build_result
                        res = build_result(base, staves, nl, bw, [dict(x, box=_rot_box([v * k for v in x["box"]], DT.LAST_DESKEW, pimg.shape)) for x in dets], 0.0)
                else:
                    YA._DET = det
                    res = DT.analyze_image(img, yolo_conf=a.app_conf, engine=eng)
                    if eng == "yolo" and res.get("engine") != "yolo": raise SystemExit("YOLO motoru çalışmadı")
                ms = (time.perf_counter() - t0) * 1000
                if not a.oracle: timing["page_ms"][eng].append(ms)
                tm = task_metrics(res, truth)
                task_rows.append(dict(kosul=cond, sayfa=name, motor=("kahin-etiket" if a.oracle else eng), ms=round(ms, 1), **{k: (round(v, 4) if isinstance(v, float) else v) for k, v in tm.items()}))
        print(cond, "bitti", len(files), "sayfa", flush=True)
    # --- tespit ölçütleri
    if not a.oracle:
        for cond in conds + ["HEPSI"]:
            pairs = [x for c in conds for x in per_cond_dets[c]] if cond == "HEPSI" else per_cond_dets[cond]
            for thr in THRESHOLDS:
                for cls in CLASSES + ["TUMU"]:
                    tp = fp = npos = 0
                    for dets, gts in pairs:
                        dd = [x for x in dets if x["conf"] >= thr and (cls == "TUMU" or x["cls"] == cls)]
                        gg = [g for g in gts if cls == "TUMU" or g["cls"] == cls]
                        flags = match(dd, gg, 0.5); tp += sum(flags); fp += len(flags) - sum(flags); npos += len(gg)
                    if npos == 0 and tp + fp == 0: continue
                    P = tp / max(1, tp + fp); Rr = tp / max(1, npos)
                    thr_rows.append(dict(kosul=cond, esik=thr, sinif=cls, referans=npos, tespit=tp + fp, tp=tp, fp=fp, fn=npos - tp,
                                         precision=round(P, 4), recall=round(Rr, 4), f1=round(2 * P * Rr / max(1e-9, P + Rr), 4)))
            # AP
            for cls in CLASSES:
                aps = []
                for it in np.arange(0.5, 0.96, 0.05):
                    conf, tps, npos = [], [], 0
                    for dets, gts in pairs:
                        dd = [x for x in dets if x["cls"] == cls]; gg = [g for g in gts if g["cls"] == cls]
                        fl = match(dd, gg, it); conf += [x["conf"] for x in dd]; tps += fl; npos += len(gg)
                    aps.append(ap_voc(conf, tps, npos))
                if aps[0] is None: continue
                ap_rows.append(dict(kosul=cond, sinif=cls, referans=sum(len([g for g in gts if g["cls"] == cls]) for _, gts in pairs),
                                    AP50=round(aps[0], 4), AP50_95=round(float(np.mean(aps)), 4)))
        # örnek görseller: her koşulda en iyi ve en kötü sayfa (YOLO motoru, nota_recall'a göre)
        for cond in conds:
            rows = [r for r in task_rows if r["kosul"] == cond and r["motor"] == "yolo"]
            if not rows: continue
            for tag, r in (("en_iyi", max(rows, key=lambda r: (r["nota_recall"], r["sure_dogru"]))), ("en_kotu", min(rows, key=lambda r: (r["nota_recall"], r["sure_dogru"])))):
                f = f"{a.data}/test/{cond}/images/{r['sayfa']}.png"; img = cv2.imread(f); H, W = img.shape[:2]
                gts = read_labels(f"{a.data}/test/{cond}/labels/{r['sayfa']}.txt", W, H)
                dets = [x for x in det.detect_page(img, 12.0, conf=a.app_conf)]
                fl = match(dets, gts, 0.5)
                for x, ok in zip(dets, fl): x["ok"] = ok
                v = draw(img, dets, gts, f"{cond} {r['sayfa']} perde %{100 * r['nota_recall']:.0f} sure %{100 * r['sure_dogru']:.0f} (gri=referans, yesil=dogru, kirmizi=yanlis)")
                cv2.imwrite(f"{a.out}/examples/{cond}_{tag}_{r['sayfa']}.png", v)
    # --- gerçek görseller (yalnız görev ölçütü; eğitimde KULLANILMADI, lisansları belirsiz)
    real_rows = []
    if a.real and not a.oracle:
        from tests.real_refs import REFS
        for fname, ref in REFS.items():
            img = cv2.imread(os.path.join(ROOT, "tests", "data", fname))
            for eng in ("yolo", "klasik"):
                YA._DET = det
                t0 = time.perf_counter(); res = DT.analyze_image(img, yolo_conf=a.app_conf, engine=eng); ms = (time.perf_counter() - t0) * 1000
                real_rows.append(dict(gorsel=fname, motor=eng, ms=round(ms, 1), **ref["score"](res)))
                if eng == "yolo":
                    pimg = DT.prepare(img)[0]
                    cv2.imwrite(f"{a.out}/examples/gercek_{os.path.splitext(fname)[0]}_yolo.png", draw(pimg, res.get("symbols", []), None, f"{fname} YOLO esik {a.app_conf}"))
    # --- yaz
    def wcsv(name, rows):
        if not rows: return
        with open(f"{a.out}/{name}", "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    wcsv("detection_thresholds.csv", thr_rows); wcsv("detection_ap.csv", ap_rows); wcsv("task_metrics.csv", task_rows); wcsv("real_images.csv", real_rows)
    summ = dict(data=os.path.relpath(a.data, ROOT) if a.data.startswith(ROOT) else a.data, oracle=a.oracle, app_conf=a.app_conf,
                weights=None if a.oracle else det.status(), conditions=conds, pages_per_condition={c: len(per_cond_dets[c]) for c in conds})
    agg = {}
    for r in task_rows:
        k = (r["motor"], r["kosul"]); agg.setdefault(k, []).append(r)
    summ["task"] = {f"{m}|{c}": {q: round(float(np.mean([x[q] for x in rs])), 4) for q in ("nota_recall", "nota_precision", "sure_dogru", "olcu_tamam", "tam_dogru", "ms")}
                    for (m, c), rs in agg.items()}
    if not a.oracle:
        summ["map"] = {c: dict(mAP50=round(float(np.mean([r["AP50"] for r in ap_rows if r["kosul"] == c])), 4),
                               mAP50_95=round(float(np.mean([r["AP50_95"] for r in ap_rows if r["kosul"] == c])), 4)) for c in conds + ["HEPSI"]}
        ym = np.mean(timing["yolo_ms"]) if timing["yolo_ms"] else 0
        timing.update(yolo_ms_mean=round(float(ym), 1), yolo_fps=round(1000 / ym, 2) if ym else None, yolo_tiles_mean=round(float(np.mean(timing["yolo_tiles"])), 1),
                      page_ms_mean={k: round(float(np.mean(v)), 1) for k, v in timing["page_ms"].items() if v},
                      page_fps={k: round(1000 / float(np.mean(v)), 2) for k, v in timing["page_ms"].items() if v},
                      settings=dict(model_input=640, tile_stride=512, scale_to_d=12.0, nms_iou=0.5, raw_conf=0.05))
        for k in ("yolo_ms", "yolo_tiles"): timing.pop(k)
        timing["page_ms"] = {k: len(v) for k, v in timing["page_ms"].items()}
        json.dump(timing, open(f"{a.out}/timing.json", "w"), ensure_ascii=False, indent=1)
        summ["timing"] = timing
    if real_rows: summ["real"] = real_rows
    json.dump(summ, open(f"{a.out}/summary.json", "w"), ensure_ascii=False, indent=1)
    print(json.dumps({k: v for k, v in summ.items() if k in ("task", "map")}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
