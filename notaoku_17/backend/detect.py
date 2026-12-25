"""Görüntü -> porte geometrisi -> (YOLO ya da kural tabanlı) sembol okuma -> nota adı, süre, ölçü.
YOLO modeli (models/omr.pt) etkinse semboller YOLO'dan gelir ve backend/yolo_reader.py ile müziğe çevrilir;
model yoksa kural tabanlı satır okuyucu (backend/rowreader.py) çalışır. Porte çizgileri her iki modda bu dosyada bulunur."""
import os, cv2, numpy as np
from . import rowreader

TARGET_D = float(os.environ.get("OMR_TARGET_D", 12))
DOWN_D = float(os.environ.get("OMR_DOWN_D", 16))     # porte aralığı bundan büyükse küçültülür ...
DOWN_TO = float(os.environ.get("OMR_DOWN_TO", 14))   # ... bu değere
# uygulama genelindeki okuma ayarları (arayüz değiştirir): motor "auto" | "yolo" | "klasik", YOLO güven eşiği
DEFAULTS = dict(engine=os.environ.get("OMR_ENGINE", "auto"), conf=float(os.environ.get("OMR_CONF", 0.25)))

def binarize(img):
    g = cv2.GaussianBlur(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), (3, 3), 0)
    # Pencere, dolu nota başından büyük olmalı; yoksa başların içi delik çıkar. Görüntü genişliğine göre ölçekle.
    bs = max(51, (g.shape[1] // 12) | 1)
    return cv2.adaptiveThreshold(g, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY_INV, bs, 12)

def fit_grid(c, dest, fr):
    """Kümedeki çizgi konumlarına (c) 5 çizgilik düzenli ızgara uydurur; en çok çizgiyle eşleşen (eşitlikte çizgi gücü yüksek) seçilir.
    Bir-iki çizgi silik/eksikse tamamlanır, fazladan (yazı/başka çizgi) çizgi varsa elenir. -> 5 konum ya da None"""
    if len(c) < 3: return None
    dd = np.diff(c); good = dd[dd < 1.5 * dest]
    dc = float(np.median(good)) if len(good) else dest
    best = None
    for st0 in list(c) + [c[0] - dc, c[-1] - 4 * dc]:
        for shift in (0, 1, 2, 3, 4):
            base = st0 - shift * dc
            grid = [base + i * dc for i in range(5)]
            hits = [min(c, key=lambda y: abs(y - g)) for g in grid]
            ok = [abs(h - g) < 0.3 * dc for h, g in zip(hits, grid)]
            if sum(ok) < 4: continue
            score = (sum(ok), sum(fr(g) for g, o in zip(grid, ok) if o))
            if best is None or score > best[0]: best = (score, grid, ok, hits)
    if best is None: return None
    grid = [h if o else g for g, h, o in zip(best[1], best[3], best[2])]
    d = np.diff(grid)
    return [float(v) for v in grid] if d.std() < 0.25 * d.mean() else None


def find_staves(bw):
    """Porte çizgilerini bulur. Bir-iki çizgisi silik/kopuk olsa bile aralık düzenliliğinden tamamlar."""
    h, w = bw.shape
    k = cv2.getStructuringElement(cv2.MORPH_RECT, (max(w // 20, 15), 1))
    lines = cv2.morphologyEx(bw, cv2.MORPH_OPEN, k)
    frac = lines.sum(1) / 255 / w
    rows = np.where(frac > 0.30)[0]
    groups = []
    for r in rows:
        if groups and r - groups[-1][-1] <= 2: groups[-1].append(r)
        else: groups.append([r])
    ys = [float(np.mean(g)) for g in groups]
    if len(ys) < 3: return [], lines
    diffs = np.diff(ys)
    small = np.sort(diffs)[:max(3, len(diffs) // 2)]
    dest = float(np.median(small))
    # kümeler: aralığı >2.5d olan yerden böl
    clusters, cur = [], [ys[0]]
    for y, df in zip(ys[1:], diffs):
        if df > 2.5 * dest: clusters.append(cur); cur = [y]
        else: cur.append(y)
    clusters.append(cur)
    staves = []
    def fr(y): return float(frac[max(0, int(round(y)) - 1):int(round(y)) + 2].max())
    for c in clusters:
        g = fit_grid(c, dest, fr)
        if g: staves.append(g)
    return staves, lines

def remove_lines(bw, lines, d):
    """Porte çizgilerini sil; ama üstünde VE altında mürekkep varsa (sap, nota başı halkası) pikseli koru."""
    band = cv2.dilate(lines, np.ones((3, 1), np.uint8)) > 0
    k = max(2, int(round(d * 0.25)))
    keep = (np.roll(bw, k, 0) > 0) & (np.roll(bw, -k, 0) > 0)
    nl = bw.copy(); nl[band & ~keep] = 0
    return nl

def skew_angle(bw, lim=2.0):
    """Porte çizgilerinin eğimini (derece) yatay izdüşüm keskinliğinden bulur. Porte çizgileri yataya en yakın olduğunda
    satır toplamlarının varyansı en büyüktür. Yarım çözünürlükte kaba (0,1°) sonra ince (0,02°) arama."""
    small = cv2.resize(bw, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
    h, w = small.shape; c = (w / 2, h / 2)
    def score(a):
        r = cv2.warpAffine(small, cv2.getRotationMatrix2D(c, a, 1.0), (w, h), flags=cv2.INTER_NEAREST)
        return float(np.var(r.sum(1, dtype=np.float64)))
    best = max(np.arange(-lim, lim + 1e-9, 0.1), key=score)
    return float(max(np.arange(best - 0.1, best + 0.1 + 1e-9, 0.02), key=score))


def deskew(img, angle):
    """Görüntüyü angle derece döndürür (boyut aynı kalır, kenar beyaz)."""
    h, w = img.shape[:2]
    return cv2.warpAffine(img, cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0), (w, h), flags=cv2.INTER_LINEAR,
                          borderMode=cv2.BORDER_CONSTANT, borderValue=(255, 255, 255) if img.ndim == 3 else 255)


def align_to_result(img, res):
    """Ham görüntüyü sonucun koordinat sistemine getirir (ölçek + eğim düzeltmesi). Arayüz ve dışa aktarma bunu kullanır."""
    if img.shape[1] != res["width"] or img.shape[0] != res["height"]:
        img = cv2.resize(img, (int(res["width"]), int(res["height"])), interpolation=cv2.INTER_AREA if img.shape[1] > res["width"] else cv2.INTER_CUBIC)
    a = res.get("deskew", 0.0)
    return deskew(img, a) if a else img


DESKEW_MIN = 0.3    # bu açının altındaki eğim düzeltilmez (gerçek test görsellerinde -0,26° vardı ve düzeltmesiz doğru okunuyor)
LAST_DESKEW = 0.0   # son prepare() çağrısında uygulanan eğim düzeltmesi (derece)


def prepare(img):
    """Görüntüyü okunur boyuta getirir (çok büyükse küçült, porte aralığı küçükse büyüt) ve porte eğimini düzeltir.
    -> img, bw, staves, lines. Uygulanan açı LAST_DESKEW'de kalır."""
    global LAST_DESKEW
    if img.shape[1] > 1600:
        f = 1600 / img.shape[1]; img = cv2.resize(img, None, fx=f, fy=f, interpolation=cv2.INTER_AREA)
    bw = binarize(img); a = skew_angle(bw); LAST_DESKEW = 0.0
    if abs(a) >= DESKEW_MIN:        # küçük eğimler porte bulmayı bozmuyor; döndürme yeniden örnekleme bulanıklığı getirir
        img = deskew(img, a); bw = binarize(img); LAST_DESKEW = a
    staves, lines = find_staves(bw)
    if staves:  # küçük/düşük çözünürlüklü görüntü: porte aralığı çok küçükse büyüt ve yeniden bul
        d0 = float(np.median([np.diff(s).mean() for s in staves]))
        if d0 < TARGET_D:
            f = min(4.0, TARGET_D / d0)
            img = cv2.resize(img, None, fx=f, fy=f, interpolation=cv2.INTER_CUBIC)
            bw = binarize(img); staves, lines = find_staves(bw)
        elif d0 > DOWN_D:
            # büyük porteli görüntü (yakınlaştırılmış ekran / tek porte kırpımı): okuyucunun eşikleri d≈12 için
            # ayarlandı ve bazıları (sütun mürekkep eşiği, sap izleme boşluğu vb.) piksel cinsinden; aynı içerik d=18-22'de
            # farklı okunuyordu (tools/scale_check). Bu yüzden porte aralığı ~12'ye küçültülür.
            f = DOWN_TO / d0
            img2 = cv2.resize(img, None, fx=f, fy=f, interpolation=cv2.INTER_AREA)
            bw2 = binarize(img2); st2, ln2 = find_staves(bw2)
            if st2: img, bw, staves, lines = img2, bw2, st2, ln2
    return img, bw, staves, lines


def analyze_image(img, yolo_conf=None, use_yolo=True, engine=None, keep_ctx=False):
    """Tek görüntüyü okur.
    engine: "auto" (model varsa YOLO, yoksa kural tabanlı) | "yolo" | "klasik".
    Sonuçta res["engine"] hangi motorun KULLANILDIĞINI, res["yolo"]["state"] YOLO'nun durumunu (etkin / model_yok /
    kutuphane_yok / hata) söyler. YOLO modunda olaylar YOLO kutularından üretilir (backend/yolo_reader.py); kural tabanlı
    motor yalnız porte geometrisi, sap/kiriş ölçümü, tekrar türü ve voltalar için kullanılır.
    keep_ctx=True: eşik değişince modeli yeniden çalıştırmadan yeniden okumak için ara veriler res["_ctx"]'te tutulur."""
    from .yolo_adapter import detector, class_counts
    from .editing import ensure_ids
    engine = engine or DEFAULTS["engine"]; yolo_conf = DEFAULTS["conf"] if yolo_conf is None else yolo_conf
    img, bw, staves, lines = prepare(img)
    det = detector() if (use_yolo and engine != "klasik") else None
    st = det.status() if det is not None else dict(state="kapali", detail="kural tabanlı motor seçildi")
    info = dict(state=st["state"], detail=st["detail"], weights=st.get("weights"), conf=float(yolo_conf), used=False)
    if not staves:
        return dict(width=img.shape[1], height=img.shape[0], mode="klasik", engine="klasik", beats=4.0, measures=[], systems=[],
                    staves=[], notes=[], symbols=[], yolo=info, deskew=LAST_DESKEW)
    d = float(np.median([np.diff(s).mean() for s in staves]))
    nl = remove_lines(bw, lines, d)
    base = analyze_rows(img, bw, lines, staves, nl)
    raw = []
    if det is not None and det.available and engine in ("auto", "yolo"):
        from .yolo_reader import build_result
        raw = det.detect_page(img, d, conf=0.05)
        res = build_result(base, staves, nl, bw, raw, yolo_conf)
        use = [x for x in raw if x["conf"] >= yolo_conf]
        info.update(used=True, ms=round(det.last_ms, 1), tiles=det.last_tiles, counts=class_counts(use), n=len(use), n_raw=len(raw))
    else:
        res = base; res["engine"] = "klasik"
    res["yolo"] = info; res["deskew"] = round(LAST_DESKEW, 3)
    if keep_ctx: res["_ctx"] = dict(base=base, staves=staves, nl=nl, bw=bw, raw=raw)
    return ensure_ids(res)


def rethreshold(res, conf):
    """YOLO sonucunu yeni güven eşiğiyle yeniden kurar (model yeniden çalışmaz; ham tespitler res['_ctx']'te)."""
    from .yolo_reader import build_result
    from .yolo_adapter import class_counts
    from .editing import ensure_ids
    c = res.get("_ctx")
    if not c or not res.get("yolo", {}).get("used"): return res
    new = build_result(c["base"], c["staves"], c["nl"], c["bw"], c["raw"], conf)
    use = [x for x in c["raw"] if x["conf"] >= conf]
    new["yolo"] = dict(res["yolo"], conf=float(conf), counts=class_counts(use), n=len(use)); new["_ctx"] = c
    for k in ("ms",):
        if k in res: new[k] = res[k]
    return ensure_ids(new)


def analyze_rows(img, bw, lines, staves, nl):
    """Klasik mod: her porteyi soldan sağa satır olarak okur (backend/rowreader.py)."""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    rows, st_out, notes = [], [], []
    xl = []
    for s in staves:
        cols = lines[int(s[0]):int(s[4]) + 1].any(0)
        xl.append(int(np.argmax(cols)) if cols.any() else 0)
    from . import timesig
    hdr = [rowreader.read_header(nl, bw, s, (s[4] - s[0]) / 4, x, want_time=True) for s, x in zip(staves, xl)]
    keys = [h[1] for h in hdr]
    key = rowreader.consensus_key(keys)
    # ölçü hanesi: başlıkta rakam kümesi bulunan portelerden okunur, en sık sonuç alınır (bkz. backend/timesig.py)
    tsigs = [timesig.read_region(bw, s, (s[4] - s[0]) / 4, h[3][0], h[3][1]) if h[3] else None for s, h in zip(staves, hdr)]
    meter = timesig.consensus(tsigs)
    for si, s in enumerate(staves):
        d = (s[4] - s[0]) / 4
        r = rowreader.read_staff(nl, bw, gray, s, d, None, key_override=key, x_left=xl[si])
        cols_ = lines[int(s[0]):int(s[4]) + 1].any(0); xs_ = np.where(cols_)[0]
        if len(xs_):   # portenin bittiği yerden sağdaki her şey (logo, yazı) nota değildir
            r["events"] = [e for e in r["events"] if xs_.min() - d <= e["x"] <= xs_.max() + 0.6 * d]
        rows.append(r["events"])
        for e in r["events"]:
            e["x"] = float(e["x"]); e["staff"] = si
            if "y" in e: e["y"] = float(e["y"])
            if e["type"] == "note":
                notes.append(dict(x=e["x"], y=e["y"], staff=si, step=int(e["step"]), name=e["name"], midi=int(e["midi"]), acc=int(e["acc"]),
                                  conf=float(e["conf"]), dur=float(e["dur"]), hollow=bool(e["hollow"]), stem=e["stem"], dot=bool(e["dot"])))
        cols_ = lines[int(s[0]):int(s[4]) + 1].any(0); xs_ = np.where(cols_)[0]
        st_out.append(dict(lines=[float(v) for v in s], clef=r["clef"], key=int(r["key"]), events=r["events"],
                           x0=float(xs_.min()) if len(xs_) else 0.0, x1=float(xs_.max()) if len(xs_) else float(img.shape[1]),
                           voltas=[dict(n=v["n"], x0=float(v["x0"]), x1=float(v["x1"])) for v in r["voltas"]],
                           accidentals=[dict(kind=a["kind"], x0=float(a["x0"]), x1=float(a["x1"]), y0=float(a["y0"]), y1=float(a["y1"])) for a in r.get("accidentals", [])],
                           ties=r.get("ties", [])))
    # sistem: sol kenarda iki porteyi birleştiren çizgi varsa (piyano) aynı anda çalınır
    systems, cur = [], [0]
    for i in range(1, len(staves)):
        a, b = staves[i - 1], staves[i]; d_ = (a[4] - a[0]) / 4
        x0 = max(0, min(xl[i - 1], xl[i]) - 2)
        seg = nl[int(a[4] + 0.6 * d_):int(b[0] - 0.6 * d_), x0:x0 + int(1.2 * d_) + 3] > 0
        linked = (b[0] - a[4]) < 7.5 * d_ or (seg.size and seg.mean(0).max() > 0.9)
        if linked: cur.append(i)
        else: systems.append(cur); cur = [i]
    systems.append(cur)
    import functools
    ds = [(s_[4] - s_[0]) / 4 for s_ in staves]
    beats, meas, bsrc = timesig.choose_beats(rows, meter, functools.partial(rowreader.measure_report, ds=ds))
    measures = [dict(index=m["index"], staff=m["staff"], total=float(m["total"]), status=m["status"],
                     start_x=None if m.get("start_x") is None else float(m["start_x"]),
                     end_x=None if m.get("end_x") is None else float(m["end_x"])) for m in meas]
    for n_, e in zip(notes, [e for st in st_out for e in st["events"] if e["type"] == "note"]):
        n_["conf"] = float(e["conf"])                            # ölçü bağlamıyla güncellenmiş güven
    for st, t in zip(st_out, tsigs): st["time"] = t
    return dict(width=img.shape[1], height=img.shape[0], mode="klasik", staves=st_out, notes=notes, symbols=[],
                beats=float(beats), measures=measures, systems=systems,
                meter=meter["text"] if meter and bsrc == "ölçü hanesi" else None, meter_read=meter["text"] if meter else None, beats_source=bsrc)
