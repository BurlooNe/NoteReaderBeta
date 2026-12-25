"""Porteyi SOLDAN SAĞA, tek satır olarak okur.

Eski yaklaşım görüntüdeki 'leke'lere bakıyordu; bu yüzden kirişli, içi boş, ledger çizgili notalar ve
sus/ölçü çizgileri kaçıyordu. Burada sıra şöyle:
  1. başlık (anahtar + donanım + ölçü) bölgesi bulunur, donanım (bemol/diyez sayısı) okunur
  2. ölçü çizgileri / tekrar işaretleri / volta parantezleri bulunur
  3. her sap bulunur; sapın ucundaki baş (dolu/boş) elips eşlemesiyle yerleştirilir  -> nota 'bütün' olarak
  4. kiriş / bayrak / nokta ile süre bulunur
  5. geriye kalan sembollerden sus işaretleri çıkarılır
  6. her şey x'e göre sıralanıp olay listesi olur; ölçü toplamları denetlenir
"""
import cv2, numpy as np

FLAT_ORDER = "BEADGCF"
SHARP_ORDER = "FCGDAEB"


# ------------------------------------------------------------------ yardımcılar
def _ink(nl, x0, y0, x1, y1):
    H, W = nl.shape
    x0, y0, x1, y1 = max(0, int(x0)), max(0, int(y0)), min(W, int(x1)), min(H, int(y1))
    if x1 <= x0 or y1 <= y0:
        return np.zeros((0, 0), np.uint8)
    return nl[y0:y1, x0:x1] > 0


def _ellipse_mask(rx, ry, shape_pad=1):
    w, h = int(2 * rx) + 1 + shape_pad, int(2 * ry) + 1 + shape_pad
    m = np.zeros((h, w), np.uint8)
    cv2.ellipse(m, (w // 2, h // 2), (max(1, int(rx)), max(1, int(ry))), 0, 0, 360, 1, -1)
    return m


def _vruns(col, gap=2):
    """1B boolean sütundaki (y1, y2) mürekkep aralıkları, 'gap' pikselden küçük boşluklar kapatılır."""
    runs, start, last = [], None, None
    for y, v in enumerate(col):
        if v:
            if start is None: start = y
            last = y
        elif start is not None and y - last > gap:
            runs.append((start, last)); start = None
    if start is not None: runs.append((start, last))
    return runs


# ------------------------------------------------------------------ 1. başlık + donanım
def _groups(mask, gap=2):
    xs = np.where(mask)[0]; out = []
    if not len(xs): return out
    a = b = int(xs[0])
    for x in xs[1:]:
        if x - b > gap: out.append((a, b)); a = int(x)
        b = int(x)
    out.append((a, b)); return out


def read_header(nl, bw, staff, d, x_left=None, want_time=False):
    """Anahtar + donanım + (varsa) ölçü hanesi bölgesinin sonunu, donanımı ve anahtar türünü bulur.
    -> (header_end_x, key, clef) ; key: -n bemol, +n diyez ; clef: 'G' | 'F'
    want_time=True: 4. değer olarak ölçü hanesi sütun aralığı (x0, x1) ya da None (bkz. backend/timesig.py)
    Porte başındaki akolad / sistem çizgisi atlanır. Anahtar: porteyi çok aşan yükseklik = Sol, değilse Fa."""
    top, bot = float(staff[0]), float(staff[4])
    y0, y1 = int(top - 0.3 * d), int(bot + 0.3 * d)
    ink = nl[y0:y1] > 0
    mask = ink.sum(0) >= max(5, int(0.4 * d))
    if x_left is not None: mask[:max(0, int(x_left - 0.5 * d))] = False
    groups = _groups(mask, gap=max(2, int(0.2 * d)))
    # baştaki dar tam-boy çizgiler (sistem çizgisi) anahtar değildir
    while len(groups) > 1 and (groups[0][1] - groups[0][0] + 1) < 0.8 * d and (groups[1][0] - groups[0][1]) < 2.5 * d:
        groups = groups[1:]
    if not groups: return (0, 0, "G", None) if want_time else (0, 0, "G")
    if groups[0][1] - groups[0][0] + 1 < 1.8 * d:   # anahtar yok (ilk küme bir nota): başlık bölgesi yok
        return (max(0, groups[0][0] - 1), 0, "G", None) if want_time else (max(0, groups[0][0] - 1), 0, "G")
    # anahtar türü: dikey taşma (porte dışına uzanan mürekkep)
    g0 = groups[0]
    def has(ya, yb):
        return (nl[max(0, int(ya)):max(0, int(yb)), g0[0]:g0[1] + 1] > 0).sum() >= 0.5 * d * d / 3
    above = has(top - 2.2 * d, top - 0.8 * d); below = has(bot + 0.8 * d, bot + 2.4 * d)
    clef = "G" if (above and below) else "F"
    seq = [g0]
    for g in groups[1:]:
        if g[0] - seq[-1][1] > 1.6 * d: break
        seq.append(g)
    def band(g, ya, yb):
        return ink[int(ya - y0):int(yb - y0), g[0]:g[1] + 1].any()
    def is_time(g):  # üst ve alt banda birden mürekkep: ölçü hanesi rakamları
        return band(g, top + 0.15 * d, top + 0.7 * d) and band(g, bot - 0.7 * d, bot - 0.15 * d)
    key_groups = []; time_groups = []
    for g in seq[1:]:
        if is_time(g): time_groups.append(g); continue
        if (g[1] - g[0] + 1) < 0.35 * d: continue
        key_groups.append(g)
    end = seq[-1][1]
    tr = None
    if time_groups:                                 # bitişik ölçü hanesi kümeleri (ör. 12/8'in iki rakamı) tek aralık
        tg = [time_groups[0]]
        for g in time_groups[1:]:
            if g[0] - tg[-1][1] <= 0.8 * d: tg.append(g)
        tr = (tg[0][0], tg[-1][1])
    if not key_groups: return (end, 0, clef, tr) if want_time else (end, 0, clef)
    g = key_groups[0]
    rows = np.where(ink[:, g[0]:g[1] + 1].any(1))[0]
    cy = y0 + (rows.min() + rows.max()) / 2
    step_c = (bot - cy) / (d / 2)
    is_sharp = step_c >= (6.8 if clef == "G" else 5.0)
    k = len(key_groups) if is_sharp else -len(key_groups)
    return (end, k, clef, tr) if want_time else (end, k, clef)


def key_alter(key):
    """{harf: -1/+1}"""
    if key < 0: return {l: -1 for l in FLAT_ORDER[:-key]}
    return {l: 1 for l in SHARP_ORDER[:key]}


# ------------------------------------------------------------------ 2. ölçü çizgileri
def find_barlines(nl, staff, d, x_from):
    top, bot = int(staff[0]), int(staff[4])
    H, W = nl.shape
    v = cv2.morphologyEx((nl > 0).astype(np.uint8), cv2.MORPH_CLOSE, np.ones((int(0.5 * d) | 1, 1), np.uint8))
    out = []
    for x in range(int(x_from), W):
        a, b = int(top + 0.3 * d), int(bot - 0.3 * d)   # porte çizgisi satırları silindiği için uçlar sayılmaz
        col = v[a:b + 1, x]
        if col.sum() < 0.93 * (b - a + 1): continue
        wmax = 0
        out.append((x, wmax))
    # bitişik sütunları grupla
    groups, cur = [], []
    for x, w in out:
        if cur and x - cur[-1][0] > 1: groups.append(cur); cur = []
        cur.append((x, w))
    if cur: groups.append(cur)
    bars = []
    for g in groups:
        x0, x1 = g[0][0], g[-1][0]
        wmax = max(w for _, w in g)
        if x1 - x0 + 1 > 3.0 * d: continue    # çok geniş küme bar değil
        bars.append(dict(x0=x0, x1=x1, x=(x0 + x1) / 2, thick=(x1 - x0 + 1)))
    return bars


def _run_len(col, y0, step, maxlen):
    n, y = 0, y0 + step
    while 0 <= y < len(col) and n < maxlen and col[y]:
        n += 1; y += step
    return n


def _hrun(v, x, y):
    W = v.shape[1]; n = 1
    for sd in (1, -1):
        xx = x + sd
        while 0 <= xx < W and v[y, xx]: n += 1; xx += sd
    return n


def merge_bars(bars, d):
    """Yakın çizgileri tek ölçü çizgisi grubuna (ince, kalın+ince = tekrar/son) birleştirir."""
    merged = []
    for b in sorted(bars, key=lambda b: b["x0"]):
        if merged and b["x0"] - merged[-1]["x1"] <= 0.9 * d:
            m = merged[-1]; m["x1"] = b["x1"]; m["parts"].append(b)
        else:
            merged.append(dict(x0=b["x0"], x1=b["x1"], parts=[b]))
    for m in merged:
        m["x"] = (m["x0"] + m["x1"]) / 2
        ws = [p["thick"] for p in m["parts"]]
        m["n"] = len(m["parts"]); m["thickest"] = max(ws)
    return merged


# ------------------------------------------------------------------ 3. sap + baş
def find_stems(nl, staff, d, x_from):
    """Dikey, ince, >=2.3d uzun çizgiler (sap ya da ölçü çizgisi adayı)."""
    top, bot = staff[0], staff[4]
    H, W = nl.shape
    ya, yb = max(0, int(top - 4.5 * d)), min(H, int(bot + 4.5 * d))
    m = (nl[ya:yb] > 0).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((int(0.35 * d) | 1, 1), np.uint8))
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((int(2.3 * d), 1), np.uint8))
    m[:, :int(x_from)] = 0
    n, lab, st, _ = cv2.connectedComponentsWithStats(cv2.dilate(m, np.ones((1, 3), np.uint8)))
    out = []
    for i in range(1, n):
        x, y, w, h, a = st[i]
        cols = np.where((m[:, x:x + w] > 0).any(0))[0]
        if not len(cols): continue
        lens = np.array([(m[:, x + c] > 0).sum() for c in cols])
        # üst üste dizili başlar sap kolonlarının yanında kısa ama geniş sütun kümesi oluşturur: sap = en uzun sütunlar
        scols = cols[lens >= 0.75 * lens.max()]
        if len(scols) > 0.7 * d: continue
        sx = float(x + scols[int(np.argmax(lens[lens >= 0.75 * lens.max()]))])
        rows = np.where((m[y:y + h, int(sx)] > 0) & (lab[y:y + h, int(sx)] == i))[0] + y   # yalnız bu bileşenin satırları
        if not len(rows): continue                                       # (aynı sütundaki söz harfi sapı uzatmasın)
        y1_, y2_ = ya + rows.min(), ya + rows.max()
        out.append(dict(x=sx, y1=float(y1_), y2=float(y2_), w=int(w)))
    return out


_T = {}
def _templates(d):
    key = round(d, 1)
    if key not in _T:
        rx, ry = 0.62 * d, 0.47 * d
        E = _ellipse_mask(rx, ry).astype(np.float32)
        Rin = _ellipse_mask(0.30 * d, 0.17 * d)
        h, w = E.shape; Ri = np.zeros_like(E)
        oy, ox = (h - Rin.shape[0]) // 2, (w - Rin.shape[1]) // 2
        Ri[oy:oy + Rin.shape[0], ox:ox + Rin.shape[1]] = Rin
        Ring = np.clip(E - Ri, 0, 1)
        _T[key] = (E / E.sum(), Ring / Ring.sum(), Ri / Ri.sum())
    return _T[key]


def fit_head(ink_f, cx, cy, d, rad=0.55):
    """(cx,cy) çevresinde elips şablonuyla en iyi yeri bulur. -> dict(x,y,fill,ring,inner)"""
    E, Ring, Inn = _templates(d)
    r = int(rad * d)
    x0, y0 = int(cx) - r - E.shape[1], int(cy) - r - E.shape[0]
    x1, y1 = int(cx) + r + E.shape[1], int(cy) + r + E.shape[0]
    H, W = ink_f.shape
    X0, Y0, X1, Y1 = max(0, x0), max(0, y0), min(W, x1), min(H, y1)
    if X1 - X0 < E.shape[1] or Y1 - Y0 < E.shape[0]: return None
    roi = ink_f[Y0:Y1, X0:X1]
    fE = cv2.filter2D(roi, -1, E, borderType=cv2.BORDER_CONSTANT)
    fR = cv2.filter2D(roi, -1, Ring, borderType=cv2.BORDER_CONSTANT)
    fI = cv2.filter2D(roi, -1, Inn, borderType=cv2.BORDER_CONSTANT)
    yy, xx = np.mgrid[Y0:Y1, X0:X1]
    dist = np.hypot(xx - cx, yy - cy) / d
    near = dist <= rad * 1.2
    if not near.any(): return None
    score_f = np.where(near, fE - 0.25 * dist, -9)
    score_h = np.where(near, fR - fI - 0.25 * dist, -9)
    jf = np.unravel_index(np.argmax(score_f), score_f.shape)
    jh = np.unravel_index(np.argmax(score_h), score_h.shape)
    return dict(filled=dict(x=float(xx[jf]), y=float(yy[jf]), fill=float(fE[jf])),
                hollow=dict(x=float(xx[jh]), y=float(yy[jh]), ring=float(fR[jh]), inner=float(fI[jh])))


_GT_CACHE = {}


def gray_threshold(gray):
    """Kâğıt ile mürekkep arasındaki gri eşik. Sayfa başına bir kez hesaplanır (aynı dizi için önbellekten)."""
    key = (id(gray), gray.shape, gray.__array_interface__["data"][0])
    v = _GT_CACHE.get(key)
    if v is None:
        sub = gray[::2, ::2]                                   # yüzdelikler için yarı çözünürlük yeterli
        paper, ink = float(np.percentile(sub, 90)), float(np.percentile(sub, 0.2))
        v = ink + 0.43 * (paper - ink)
        if len(_GT_CACHE) > 8: _GT_CACHE.clear()
        _GT_CACHE[key] = v
    return v


def _center_gray(gray, x, y, d):
    r = max(1, int(0.22 * d)); h = max(1, int(0.12 * d))
    roi = gray[int(y) - h:int(y) + h + 1, int(x) - r:int(x) + r + 1]
    return float(roi.mean()) if roi.size else 0.0


def classify_head(fit, gray, d):
    """-> (kind, x, y, conf) kind: 'filled' | 'hollow' | None.
    İkili görüntüde içi boş başın deliği kapanabildiği için karar gri tonla verilir: merkez açıksa içi boştur."""
    if fit is None: return None, 0, 0, 0
    f, h = fit["filled"], fit["hollow"]
    if f["fill"] < 0.6 and h["ring"] < 0.3: return None, f["x"], f["y"], f["fill"]
    thr = gray_threshold(gray)
    g_f = _center_gray(gray, f["x"], f["y"], d)
    if f["fill"] >= 0.78 and g_f <= thr: return "filled", f["x"], f["y"], min(1.0, f["fill"] / 0.9)
    if f["fill"] >= 0.66 and g_f > thr: return "hollow", f["x"], f["y"], min(1.0, 0.9 * f["fill"] / 0.9)
    return None, f["x"], f["y"], f["fill"]


def chord_heads(ink_f, gray, h, d, staff):
    """Aynı sap üzerindeki diğer başlar (akor). Sap boyunca yarım aralık adımlarla elips eşler; baş türü ilkiyle aynı olmalı."""
    st = h["stem"]; up = h["up"]; dirn = -1 if up else 1
    end = st["y1"] if up else st["y2"]
    thr = gray_threshold(gray)
    cand = []
    k = 2
    while True:
        y = h["y"] + dirn * k * d / 2
        if (end - y) * dirn < (2.4 * d if h["kind"] == "filled" else 0.9 * d): break   # dolu başlı sapın tepesinde kiriş/bayrak olabilir; içi boş başlarda yok
        fit = fit_head(ink_f, h["x"], y, d, rad=0.12)
        if fit:
            f = fit["filled"]; g = _center_gray(gray, f["x"], f["y"], d)
            if h["kind"] == "filled" and f["fill"] >= 0.82 and g <= thr: cand.append((f["fill"], k, f))
            if h["kind"] == "hollow" and f["fill"] >= 0.7 and g > thr: cand.append((f["fill"], k, f))
        k += 1
    cand.sort(key=lambda c: -c[0]); picked = []
    for fill, kk, f in cand:
        if all(abs(kk - p[0]) >= 2 for p in picked):
            if staff is not None and not (staff[0] - 2.6 * d <= f["y"] <= staff[4] + 2.6 * d): continue
            picked.append((kk, f))
    return [dict(x=f["x"], y=f["y"], conf=min(1.0, 0.9 * f["fill"])) for kk, f in sorted(picked)]


def attach_heads(nl, gray, stems, d, staff=None):
    """Her sap için iki hipotezi (baş altta-solda = sap yukarı / baş üstte-sağda = sap aşağı) dener."""
    ink_f = (nl > 0).astype(np.float32)
    res = []
    for s in stems:
        best = None
        for up in (True, False):
            if up: cx, cy = s["x"] - 0.55 * d, s["y2"] - 0.15 * d
            else:  cx, cy = s["x"] + 0.55 * d, s["y1"] + 0.15 * d
            fit = fit_head(ink_f, cx, cy, d)
            kind, hx, hy, conf = classify_head(fit, gray, d)
            if kind is None: continue
            # baş sapın doğru yanında olmalı
            # sapın baş tarafının ters yanında (baş hizasında) mürekkep olmamalı; çiftli sus işaretini nota sanmayalım
            xl_, xr_ = stem_edges(ink_f > 0, s)
            oy0, oy1 = int(hy - 0.5 * d), int(hy + 0.5 * d)
            if up: opp = ink_f[oy0:oy1, xr_ + 3:xr_ + int(0.8 * d)]
            else:  opp = ink_f[oy0:oy1, max(0, xl_ - int(0.8 * d)):max(0, xl_ - 2)]
            if opp.size and opp.mean() > 0.3:
                # karşı yandaki leke uzunsa (sus işareti) reddet; kısa ise (uzatma noktası) sorun değil
                ty0, ty1 = int(hy - 1.3 * d), int(hy + 1.3 * d)
                tall = ink_f[max(0, ty0):ty1, (xr_ + 3):(xr_ + int(0.8 * d))] if up else ink_f[max(0, ty0):ty1, max(0, xl_ - int(0.8 * d)):max(0, xl_ - 2)]
                if tall.size and (tall.any(1).sum() >= 1.3 * d): continue
            if staff is not None and not (staff[0] - 2.6 * d <= hy <= staff[4] + 2.6 * d): continue
            lg = ledger_ok(ink_f > 0, hx, hy, staff, d) if staff is not None else 2
            if lg == 0: continue
            if lg == 1:
                if staff is not None and (hy < staff[0] - 1.25 * d or hy > staff[4] + 1.25 * d): continue   # 2+ ek çizgi tek yanda olmaz: yazı
                conf = min(conf, 0.5)
            side = hx - s["x"]
            # çift/bitiş çizgisi: sap sanılan çizginin baş tarafında porte boyu ikinci bir dikey çizgi varsa iki çizgi arası boşluk "boş baş" sanılmıştır
            if staff is not None and kind == "hollow":
                xs = range(int(min(hx, s["x"])) - 1, int(max(hx, s["x"])) + int(0.6 * d))
                ya_, yb_ = int(staff[0]) + 1, int(staff[4]) - 1
                if any(0 <= xx < ink_f.shape[1] and xx != int(s["x"]) and abs(xx - s["x"]) > 2 and ink_f[ya_:yb_, xx].mean() > 0.9 for xx in xs): continue
            if up and not (-1.6 * d < side < 0.2 * d): continue
            if (not up) and not (-0.2 * d < side < 1.6 * d): continue
            if best is None or conf > best["conf"]:
                best = dict(kind=kind, x=hx, y=hy, conf=conf, up=up, stem=s)
        if best:
            best["extra"] = chord_heads(ink_f, gray, best, d, staff)
            res.append(best)
    # aynı başa iki sap aday olursa: güven eşitse başın doğru kenarındaki sap (yukarı: sağ kenar, aşağı: sol kenar) kazanır
    def _side_err(h):
        exp = -0.55 * d if h["up"] else 0.55 * d
        return abs((h["x"] - h["stem"]["x"]) - exp)
    res.sort(key=lambda h: (-round(h["conf"] / 0.05), _side_err(h))); out = []
    def _same_stem_family(h, o):
        # h'nin "sapı", kabul edilmiş o notasının sapına çok yakın ve onunla aynı yükseklikte: bayrak/kuyruk çizgisidir, ayrı nota değil
        a, b = h["stem"], o["stem"]
        if abs(a["x"] - b["x"]) > 0.9 * d: return False
        ov = min(a["y2"], b["y2"]) - max(a["y1"], b["y1"])
        return ov >= 0.5 * (a["y2"] - a["y1"])
    for h in res:
        if any(_same_stem_family(h, o) for o in out): continue
        if all(abs(h["x"] - o["x"]) > 0.6 * d or abs(h["y"] - o["y"]) > 0.6 * d for o in out): out.append(h)
    return sorted(out, key=lambda h: h["x"])


# ------------------------------------------------------------------ 4. süre: kiriş / bayrak / nokta
def _trace(ink, x, y, dx, maxlen, tol=1):
    """(x,y)'den yatay giderek, her sütunda y±tol içinde mürekkep arar (eğimli kirişi izler). -> (uzunluk, son_y)"""
    H, W = ink.shape; n = miss = 0; cy = y
    while 0 <= x < W and n < maxlen:
        found = None
        for dy in (0, -1, 1, -2, 2)[: 2 * tol + 1 + (2 if tol >= 2 else 0)]:
            yy = cy + dy
            if 0 <= yy < H and ink[yy, x]: found = yy; break
        if found is None:
            miss += 1
            if miss > 1: break
        else:
            cy = found; miss = 0
        n += 1; x += dx
    return n, cy


def stem_edges(ink, stem):
    """Sapın gerçek sol/sağ kenar sütunu: sapın en ince satırlarında ölçülür (bayrak/kiriş/baş kalınlaştırmasından etkilenmez)."""
    H, W = ink.shape; sx = int(round(stem["x"]))
    y1, y2 = max(0, int(stem["y1"])), min(H - 1, int(stem["y2"]))
    best = None
    for y in range(y1, y2 + 1):
        if not ink[y, sx]: continue
        xl = xr = sx
        while xl - 1 >= 0 and ink[y, xl - 1]: xl -= 1
        while xr + 1 < W and ink[y, xr + 1]: xr += 1
        w = xr - xl
        if best is None or w < best[0] or (w == best[0] and abs(y - (y1 + y2) / 2) < abs(best[3] - (y1 + y2) / 2)): best = (w, xl, xr, y)
    if best is None: return sx, sx
    return best[1], best[2]


def stem_tip(ink, stem, head, d):
    """Sapın gerçek ucu: baştan uca kesintisiz mürekkep (1 piksel boşluk hoşgörülür). Üstteki söz/harf yazısına bitişik sayılmaz."""
    up = head["up"]; dirn = -1 if up else 1
    xl, xr = stem_edges(ink, stem)
    H = ink.shape[0]
    y = int(round(head["y"])); last = y; miss = 0
    lim = int(4.8 * d)
    for k in range(lim):
        yy = y + dirn * k
        if not (0 <= yy < H): break
        if ink[yy, max(0, xl):xr + 1].any(): last = yy; miss = 0
        else:
            miss += 1
            if miss > 2: break
    return last


def beam_info(ink, stem, head, d):
    """Sapın tepe yarısında satır satır tarayıp yana uzanan (eğimli) kirişi arar. -> (var, sayı, taraf)"""
    up = head["up"]; yh = head["y"]; dirn = -1 if up else 1
    xl, xr = stem_edges(ink, stem)
    best = (0, 0, 0)
    span = max([abs(e["y"] - yh) for e in head.get("extra", [])] + [0])
    for k in range(int(2.2 * d), int(4.9 * d + span)):
        ty = int(round(yh + dirn * k))
        tip_ = stem_tip(ink, stem, head, d)
        end_ = stem["y1"] if up else stem["y2"]                       # bileşenin kendi ucu (söz harfi artık sapa eklenmiyor)
        far_ = max((tip_ - yh) * dirn, (end_ - yh) * dirn)
        if (ty - yh) * dirn > far_ + 0.6 * d: break                      # sapın bittiği yerden ötesi (söz yazısı vb.) kiriş değildir
        for side in (1, -1):
            n, _ = _trace(ink, (xr + 1) if side > 0 else (xl - 1), ty, side, int(5 * d))
            if n > best[0]: best = (n, side, ty)
    if best[0] < 1.5 * d: return False, 0, 0
    n_, side, ty = best
    head["_bty"] = ty                                                # kirişin bulunduğu satır: grup bağlantısı için
    # kirişin en dış satırını bul (uca doğru ilerle), sonra içe doğru bantları say
    inward = -dirn
    # iki yana da bak: ikincil (16'lık) kiriş yalnız komşu notaya doğru olabilir
    best_n = 1
    for sd in (side,):
        cnt = []
        for off in (0.6, 0.9, 1.2):
            x = (xr if sd > 0 else xl) + sd * int(off * d)
            cnt.append(_band_count(ink, x, ty + dirn * int(0.5 * d), inward, int(1.7 * d), d, minlen=3))
        best_n = max(best_n, int(np.median(cnt)))
    return True, max(1, min(3, best_n)), side


_LINE_ROWS = set()
_STAFF_Y = []


def _band_count(ink, x, y0, step, length, d, minlen=3):
    """Sütun boyunca mürekkep bantları sayısı. Bant en az 'minlen' piksel olmalı (tek piksellik gürültü sayılmaz),
    bantlar arası boşluk ≥ 0.22d olmalı (çok yakınsa tek bant: bayrak kıvrımı)."""
    H, W = ink.shape
    seq = [bool(0 <= y0 + step * k < H and 0 <= x < W and ink[y0 + step * k, x]) for k in range(length + 1)]
    # porte çizgisi silinince çizgi üstündeki kiriş ikiye bölünür: çizgi satırındaki boşluğu (iki yanı doluysa) kapat
    if _LINE_ROWS:
        for k in range(1, length):
            yy = y0 + step * k
            if not seq[k] and yy in _LINE_ROWS and any(seq[max(0, k - 3):k]) and any(seq[k + 1:k + 4]): seq[k] = True
    runs, i = [], 0
    while i < len(seq):
        if seq[i]:
            j = i
            while j < len(seq) and seq[j]: j += 1
            if j - i >= minlen: runs.append((i, j))
            i = j
        else: i += 1
    mg = max(2, int(0.22 * d)); bands, last = 0, None
    if _LINE_ROWS and len(runs) > 1:
        # ilk banttan sonraki ince bant porte çizgisinin üstündeyse silinmemiş çizgi artığıdır, ikinci kiriş değil
        keep = [runs[0]]
        for r in runs[1:]:
            yc = y0 + step * (r[0] + r[1] - 1) / 2.0
            if int(round(yc)) in _LINE_ROWS and (r[1] - r[0]) <= max(3, 0.3 * d): continue
            keep.append(r)
        runs = keep
    for r in runs:
        if last is None or r[0] - last >= mg: bands += 1
        last = r[1]
    return bands


def flag_count(ink, stem, head, d):
    """Kirişsiz sap: ucunda sağa uzanan bayrak sayısı."""
    up = head["up"]; yh = head["y"]; dirn = -1 if up else 1
    tipy = stem_tip(ink, stem, head, d)                              # söz yazısına bitişen sapı kırp
    xl, xr = stem_edges(ink, stem)
    cnt = []
    for off in (0.4, 0.65, 0.9):
        x = xr + int(off * d)
        cnt.append(_band_count(ink, x, tipy + dirn * int(0.15 * d), -dirn, int(1.9 * d), d))
    return min(3, int(np.median(cnt)))


def find_dot(ink, h, d, other_x):
    """Notanın sağındaki ağırlık noktası."""
    x0, x1 = int(h["x"] + 0.85 * d), int(h["x"] + 1.9 * d)
    y0, y1 = int(h["y"] - 0.75 * d), int(h["y"] + 0.35 * d)
    roi = ink[max(0, y0):y1, max(0, x0):x1].astype(np.uint8)
    if roi.size == 0: return False
    # pencereyi her yönde genişletip lekeyi bütün hâliyle ölç: kırpılmış bayrak ucu / komşu baş nokta sanılmasın
    m = int(0.8 * d)
    X0, Y0 = max(0, x0 - m), max(0, y0 - m)
    big = ink[Y0:y1 + m, X0:x1 + m].astype(np.uint8)
    nb_, labb, stb, _ = cv2.connectedComponentsWithStats(big)
    n, lab, st, cen = cv2.connectedComponentsWithStats(roi)
    for i in range(1, n):
        x, y, w, hh, a = st[i]
        if x + w >= roi.shape[1]: continue            # pencerenin sağ kenarına dayanan leke: komşu notanın başı
        py, px = np.argwhere(lab == i)[0]
        j = labb[py + max(0, y0) - Y0, px + max(0, x0) - X0]
        if j and (stb[j][2] > 0.8 * d or stb[j][3] > 0.8 * d): continue   # pencere dışına uzanan parça: nokta değil
        if 0.3 * d <= w <= 0.7 * d and 0.3 * d <= hh <= 0.7 * d and a >= 0.6 * w * hh and 0.6 <= w / hh <= 1.7:
            gx = x0 + cen[i][0]
            if any(abs(gx - ox) < 0.4 * d for ox in other_x): continue   # başka bir sap/çizgi
            return True
    return False


def _second_beam(ink, a, b, d):
    """a ve b komşu kirişli notalar. Saplar arasındaki bölgede ana kirişten içe doğru 0.35d-1.4d mesafede,
    porte çizgisi olmayan ve iki sap arasını en az %80 kaplayan ikinci bir yatay bant arar (16'lık)."""
    if "_bty" not in a or "_bty" not in b: return False
    x0, x1 = a["_sxr"] + 2, b["_sxl"] - 2
    if x1 - x0 < 0.5 * d: return False
    up = a["up"]; inward = 1 if up else -1
    ty = int(round((a["_bty"] + b["_bty"]) / 2))
    H = ink.shape[0]
    def cov(y):
        if not (0 <= y < H): return 0.0
        # eğimli kiriş: her satırda ±2 piksel tolerans
        seg = ink[max(0, y - 1):y + 2, x0:x1 + 1].any(0)
        return seg.mean() if seg.size else 0.0
    # önce ana kirişin iç kenarını bul
    k = 0
    while k < int(1.0 * d) and cov(ty + inward * k) >= 0.6: k += 1
    gap = False; band = []
    for kk in range(k, int(k + 1.6 * d)):
        y = ty + inward * kk
        c = cov(y)
        if c < 0.3:
            if band: break
            gap = True; continue
        if gap and c >= 0.8: band.append(y)
        elif band: break
    if not band: return False
    yc = (band[0] + band[-1]) / 2.0
    lines = _STAFF_Y or []
    if lines and min(abs(yc - ly) for ly in lines) < 0.2 * d: return False   # silinmemiş porte çizgisi artığı
    return True


def durations(nl, heads, d, staff=None):
    """heads listesini yerinde günceller: dur (çeyrek=1), beams, dot, stemdir."""
    ink = nl > 0
    _LINE_ROWS.clear(); _STAFF_Y.clear()
    if staff is not None:
        _STAFF_Y.extend(float(v) for v in staff)
        for ly in staff:
            for dy in range(-2, 3): _LINE_ROWS.add(int(round(ly)) + dy)
    # kiriş porte çizgisinin üstüne oturunca çizgi silme kirişi parçalar: kirişi izlerken 4 piksele kadar yatay boşluk kapatılır
    ink_b = cv2.morphologyEx(ink.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((1, 5), np.uint8)) > 0
    other = [h["stem"]["x"] for h in heads]
    for h in heads:
        up = h["up"]; st = h["stem"]
        if h["kind"] == "hollow": beamed, nb, side = False, 0, 0
        else: beamed, nb, side = beam_info(ink_b, st, h, d)
        nflag = 0 if (beamed or h["kind"] == "hollow") else flag_count(ink, st, h, d)
        n = nb if beamed else nflag
        if h["kind"] == "hollow": base = 2.0
        else: base = 0.5 ** n if n else 1.0
        h["beams"] = nb if beamed else 0; h["flags"] = nflag; h["beamed"] = beamed
        h["dot"] = find_dot(ink, h, d, other)
        h["dur"] = base * (1.5 if h["dot"] else 1.0)
        h["stemdir"] = "up" if up else "down"
        h["beam_side"] = side
    # ---- kiriş grupları: kiriş bir sapın ucundan yatay izlenir; ulaştığı sap aynı gruptadır (noktaya bakarak değil, çizginin kendisini izleyerek)
    bm = sorted([h for h in heads if h["beamed"]], key=lambda h: h["x"])
    for h in bm:
        xl, xr = stem_edges(ink_b, h["stem"]); ty = h.get("_bty", int(h["stem"]["y1"] if h["up"] else h["stem"]["y2"]))
        nr, _ = _trace(ink_b, xr + 1, ty, 1, int(12 * d), tol=2)
        nl_, _ = _trace(ink_b, xl - 1, ty, -1, int(12 * d), tol=2)
        h["_reach_r"], h["_reach_l"], h["_sxl"], h["_sxr"] = xr + nr, xl - nl_, xl, xr
    groups, cur = [], []
    for h in bm:
        if cur:
            p = cur[-1]
            linked = p["up"] == h["up"] and (p["_reach_r"] >= h["_sxl"] - 0.5 * d or h["_reach_l"] <= p["_sxr"] + 0.5 * d)
            if not linked:
                groups.append(cur); cur = []
        cur.append(h)
    if cur: groups.append(cur)
    gid = 0
    for g in groups:
        if len(g) < 2:
            # tek başına kalan "kirişli" nota: kiriş izi başka sapa ulaşmadı -> bayrak gibi davran
            continue
        gid += 1
        vals = [x["beams"] for x in g]
        mode = max(set(vals), key=lambda v: (vals.count(v), -v))
        # ikincil kiriş: iki komşu sapın ARASINDA, ana kirişten ayrı, boydan boya ikinci bir yatay çizgi var mı?
        sec = [False] * len(g)
        for i in range(len(g) - 1):
            a_, b_ = g[i], g[i + 1]
            if _second_beam(ink_b, a_, b_, d): sec[i] = sec[i + 1] = True
        for i, x in enumerate(g):
            x["group"] = gid
            v = x["beams"]
            # ikincil kiriş (16'lık) yalnız komşusuyla birlikte görülürse kabul; tek başına sapma gürültüdür
            nb_ok = v > mode and ((i > 0 and g[i - 1]["beams"] >= v) or (i + 1 < len(g) and g[i + 1]["beams"] >= v))
            if not nb_ok: x["beams"] = mode
            if sec[i]: x["beams"] = max(x["beams"], 2)
            x["dur"] = (0.5 ** x["beams"]) * (1.5 if x["dot"] else 1.0)
    return heads


# ------------------------------------------------------------------ 5. ölçü çizgisi türleri, tekrar noktaları, volta, sus
def classify_bars(nl, bars, staff, d, stems_with_heads):
    """Gövdesi sap olan 'ölçü çizgisi' adaylarını eler; kalanlara tür (thin/double/final/repeat_*) verir."""
    top, bot = float(staff[0]), float(staff[4])
    ink = nl > 0
    sx = [h["stem"]["x"] for h in stems_with_heads]
    ok = []
    for b in bars:
        if any(b["x0"] - 0.6 * d <= x <= b["x1"] + 0.6 * d for x in sx): continue
        ok.append(b)
    out = []
    merged = merge_bars(ok, d)
    singles = [m["parts"][0]["thick"] for m in merged if m["n"] == 1 and m["parts"][0]["thick"] <= 0.6 * d]   # leke/logo ölçeği bozmasın
    thin = float(np.percentile(singles, 25)) if singles else 0.5 * d
    thick_min = max(1.35 * thin, 0.5 * d)          # kalın çizgi: ince çizgilerin ~1.5 katı
    for b in merged:
        def dots(x0, x1):
            """Tekrar noktaları: porte 2. ve 3. boşluğunda iki nokta; bulanık görüntüde tek 'lekeye' birleşebilir."""
            ya, yb = int(top + 0.9 * d), int(top + 3.1 * d)
            roi = ink[ya:yb, max(0, int(x0)):int(x1)].astype(np.uint8)
            if roi.size == 0: return False
            n, _, st, cen = cv2.connectedComponentsWithStats(roi)
            two_y, one = [], False
            for i in range(1, n):
                w_, h_, a_ = st[i][2], st[i][3], st[i][4]
                cyy = ya + cen[i][1]
                if 0.25 * d <= w_ <= 0.9 * d and 0.25 * d <= h_ <= 0.8 * d and a_ >= 0.55 * w_ * h_: two_y.append(cyy)
                if 0.3 * d <= w_ <= 1.0 * d and 1.2 * d <= h_ <= 2.4 * d and abs(cyy - (top + 2 * d)) < 0.45 * d and a_ >= 0.5 * w_ * h_: one = True
            two = any(abs(y1 - (top + 1.5 * d)) < 0.4 * d for y1 in two_y) and any(abs(y2 - (top + 2.5 * d)) < 0.4 * d for y2 in two_y)
            return two or one
        # noktalar çizgiye yakın durur (≤ ~1.2d); daha uzaktaki dikey leke (çeyrek sus) tekrar noktası değildir
        right = dots(b["x1"] + 0.35 * d, b["x1"] + 1.25 * d)
        left = dots(b["x0"] - 1.25 * d, b["x0"] - 0.35 * d)
        thick_last = b["parts"][-1]["thick"] >= thick_min and len(b["parts"]) >= 2
        has_thick = max(p["thick"] for p in b["parts"]) >= thick_min    # gerçek tekrar işaretinde mutlaka kalın çizgi vardır
        if not has_thick: right = left = False
        kind = "bar"
        if right and left: kind = "repeat_both"
        elif right: kind = "repeat_start"
        elif left: kind = "repeat_end"
        elif thick_last: kind = "final"
        elif b["n"] >= 2: kind = "double"
        out.append(dict(x=b["x"], x0=b["x0"], x1=b["x1"], kind=kind))
    return out


def find_voltas(bw, staff, d, x_from):
    """Porte üstündeki uzun yatay çizgiler (1. / 2. parantezi). Soldan sağa 1,2,.. numaralanır."""
    top = staff[0]
    y0, y1 = int(max(0, top - 9 * d)), int(max(0, top - 3.2 * d))
    if y1 <= y0: return []
    band = (bw[y0:y1] > 0).astype(np.uint8)
    k = cv2.morphologyEx(band, cv2.MORPH_OPEN, np.ones((1, int(4 * d)), np.uint8))
    n, _, st, _ = cv2.connectedComponentsWithStats(k)
    segs = []
    for x, y, w, h, a in st[1:]:
        if w < 4 * d or h > 0.7 * d or x + w <= x_from: continue
        # sol uçta aşağı inen küçük kanca (volta parantezinin ucu)
        tick = (bw[y0 + y + h:y0 + y + h + int(0.9 * d), x:x + 4] > 0).any(1).mean() if y0 + y + h + 2 < bw.shape[0] else 0
        above = (bw[max(0, y0 + y - 4):y0 + y - 1, x:x + w] > 0).mean() if y0 + y - 4 > 0 else 0
        if tick >= 0.7 and above < 0.12: segs.append((int(x), int(x + w)))
    segs.sort()
    return [dict(n=i + 1, x0=a, x1=b) for i, (a, b) in enumerate(segs)]


def _ring_gray(gray, x, y, d):
    rx, ry = int(0.8 * d), int(0.5 * d)
    roi = gray[int(y) - ry:int(y) + ry + 1, int(x) - rx:int(x) + rx + 1].astype(np.float32)
    if roi.size == 0: return 255.0
    h, w = roi.shape; yy, xx = np.mgrid[:h, :w]
    m = (((xx - w / 2) / rx) ** 2 + ((yy - h / 2) / ry) ** 2) <= 1.0
    inner = (((xx - w / 2) / (0.3 * d)) ** 2 + ((yy - h / 2) / (0.2 * d)) ** 2) <= 1.0
    return float(roi[m & ~inner].mean())


def ledger_ok(inkb, cx, cy, staff, d, ya=0):
    """Porte dışındaki (step<=-2 / >=10) baş için ledger çizgisi izi. -> 2: iki yanda var, 1: tek yanda, 0: yok (porte içi: 2)
    Baş ile porte arasındaki BÜTÜN ek çizgiler aranır ve her biri ince yatay çizgi olmalıdır
    (altındaki şarkı sözü harfleri / alt çizgi tek başına ek çizgi sayılmaz)."""
    bot = float(staff[4]); sti = int(round((bot - cy) / (d / 2)))
    if -2 < sti < 10: return 2
    lstep = (sti + 1 if sti < 0 and sti % 2 else sti - 1 if sti > 0 and sti % 2 else sti)
    steps = range(-2, lstep - 1, -2) if lstep < 0 else range(10, lstep + 1, 2)
    t = max(2, int(0.35 * d))
    n_min = 2
    for st_ in steps:
        ly = int(round(bot - st_ * d / 2)) - ya
        n = 0
        for sg in (1, -1):
            xa, xb = sorted((int(cx + sg * 0.72 * d), int(cx + sg * 1.0 * d)))
            xa = max(0, xa)
            reg = inkb[max(0, ly - 1):ly + 2, xa:xb]
            if not (reg.size and reg.any(0).mean() >= 0.6): continue
            above = inkb[max(0, ly - t - 1):max(0, ly - t + 1), xa:xb]
            below = inkb[ly + t - 1:ly + t + 1, xa:xb]
            far = abs(ly + ya - cy) > 0.75 * d      # başın kendi çizgisi değil, porte ile baş arasındaki ara çizgi
            if far and (above.size and above.mean() > 0.5) and (below.size and below.mean() > 0.5): continue   # kalın leke: harf
            n += 1
        n_min = min(n_min, n)
    return n_min


# ------------------------------------------------------------------ 4c. tam porte taraması (perde satırı satırı, soldan sağa)
def _head_template(kind, d):
    W = int(2.4 * d) | 1; H = int(2.2 * d) | 1
    t = np.zeros((H, W), np.uint8); c = (W // 2, H // 2)
    if kind == "filled":
        cv2.ellipse(t, c, (int(0.62 * d), int(0.45 * d)), -20, 0, 360, 255, -1)
    else:   # bütün nota: geniş oval, eğik açık merkez
        cv2.ellipse(t, c, (int(0.82 * d), int(0.5 * d)), 0, 0, 360, 255, -1)
        cv2.ellipse(t, c, (int(0.38 * d), int(0.3 * d)), 55, 0, 360, 0, -1)
    return t


def sweep_scores(bw, staff, d, x0, x1, steps=range(-4, 13)):
    """Portenin her perde satırını (çizgi ve aralık) soldan sağa şablonla tarar.
    Eşleştirme çizgileri SİLİNMEMİŞ görüntüde yapılır; porte çizgilerinin satırları maskelenir (dikkate alınmaz),
    böylece çizginin üstüne oturan baş da yarım kalmadan görülür. -> {(step, kind): (xs, skor dizisi)}"""
    B = (bw > 0).astype(np.uint8) * 255
    Hh, Ww = B.shape
    bot = float(staff[4]); lt = 2
    out = {}
    for kind in ("filled", "whole"):
        t = _head_template(kind, d); H, W = t.shape
        for st in steps:
            cy = bot - st * d / 2
            y0 = int(round(cy - H // 2))
            if y0 < 0 or y0 + H > Hh: continue
            m = np.full(t.shape, 255, np.uint8)
            for ly in staff:
                yy = int(round(ly - y0))
                if -lt <= yy < H + lt: m[max(0, yy - lt):min(H, yy + lt + 1)] = 0
            xa, xb = max(0, int(x0) - W // 2), min(Ww, int(x1) + W // 2 + 1)
            if xb - xa <= W: continue
            # maske her sütunda aynı (yalnız porte çizgisi satırları): o satırları iki taraftan da atmak maskeli
            # eşleştirmeyle aynı sonucu verir ama çok daha hızlıdır
            keep = m[:, 0] > 0
            r = cv2.matchTemplate(B[y0:y0 + H, xa:xb][keep], t[keep], cv2.TM_CCOEFF_NORMED)[0]
            r = np.clip(np.nan_to_num(r, nan=0.0, posinf=0.0, neginf=0.0), -1, 1)
            out[(st, kind)] = (np.arange(len(r)) + xa + W // 2, r)
    return out


def sweep_peaks(scores, d, thr):
    """Skor satırlarında yerel tepeler; satırlar arası ve yatayda en güçlüsü kalır."""
    cand = []
    for (st, kind), (xs, r) in scores.items():
        k = max(1, int(0.5 * d))
        mx = cv2.dilate(r.reshape(1, -1).astype(np.float32), np.ones((1, 2 * k + 1), np.uint8))[0]
        for i in np.where((r >= thr[kind]) & (r >= mx - 1e-6))[0]:
            cand.append(dict(x=float(xs[i]), step=st, kind=kind, score=float(r[i])))
    cand.sort(key=lambda c: -c["score"]); out = []
    for c in cand:
        if all(abs(c["x"] - o["x"]) > 0.8 * d or abs(c["step"] - o["step"]) > 1 for o in out): out.append(c)
    return out


_SWEEP = {}


def _score_at(sc, step, x, d):
    best = -1.0
    for kind in ("filled", "whole"):
        v = sc.get((step, kind))
        if v is None: continue
        xs, r = v
        i = int(round(x - xs[0])); k = max(1, int(0.15 * d))
        if 0 <= i < len(r): best = max(best, float(r[max(0, i - k):i + k + 1].max()))
    return best


def refine_steps(sc, items, staff, d):
    """Perde düzeltme: başın ölçülen merkezi çizgi ile aralığın arasında kalırsa (ör. yanındaki nokta / sap birleşimi merkezi kaydırır)
    tam porte taramasının maskeli şablon puanı komşu perdelerle karşılaştırılır; açıkça daha iyi uyan perdeye çekilir."""
    bot = float(staff[4])
    for it in items:
        sp = (bot - it["y"]) / (d / 2); st = int(round(sp))
        cur = _score_at(sc, st, it["x"], d)
        best, bst = cur, st
        for alt in (st - 1, st + 1):
            v = _score_at(sc, alt, it["x"], d)
            if v > best + 0.05: best, bst = v, alt
        if bst != st: it["y"] = bot - bst * d / 2; st = bst; best_ = best
        # perde netliği: seçilen perdenin puanı ile başın kaydığı yöndeki komşu perdenin puanı arasındaki fark
        sp2 = (bot - it["y"]) / (d / 2)
        nb = st + (1 if sp2 > st else -1)
        it["pitch_margin"] = _score_at(sc, st, it["x"], d) - _score_at(sc, nb, it["x"], d)


def sweep_heads(nl, bw, gray, staff, d, hx, stems, heads, wholes, rests, bars, accs):
    """Tam porte taraması: her perde satırı soldan sağa taranır, sap aramasının kaçırdığı başlar eklenir.
    -> (yeni_dolu_başlar [sapa bağlı], yeni_bütün_notalar). Her aday yapısal olarak doğrulanır:
    başlık/sus/♯♭/ölçü çizgisi üstünde olmamalı, var olan bir başa denk gelmemeli, sapın gövdesi üstünde olmamalı,
    porte dışındaysa ek çizgisi olmalı; bütün nota ortası açık ve sapsız, dolu baş ise bir sapa bağlı olmalı."""
    ink = nl > 0
    H, W = ink.shape
    bot, top = float(staff[4]), float(staff[0])
    x_end = W - 5
    cols_ = bw[int(top):int(bot) + 1].astype(bool).all(0)
    sc = _SWEEP.get("sc") or sweep_scores(bw, staff, d, hx + 0.5 * d, x_end)
    cand = sweep_peaks(sc, d, dict(filled=0.62, whole=0.60))
    known = [(h["x"], h["y"]) for h in heads] + [(e["x"], e["y"]) for h in heads for e in h.get("extra", [])] + [(w["x"], w["y"]) for w in wholes]
    new_f, new_w = [], []
    for c in cand:
        cx, cy = c["x"], bot - c["step"] * d / 2
        if cx < hx + 0.6 * d: continue
        if any(abs(cx - kx) < 1.1 * d and abs(cy - ky) < 1.3 * d for kx, ky in known): continue
        if any(r.get("box") and r["box"][0] - 0.5 * d <= cx <= r["box"][2] + 0.5 * d and r["box"][1] - 0.5 * d <= cy <= r["box"][3] + 0.5 * d for r in rests): continue
        if any(a["x0"] - 0.4 * d <= cx <= a["x1"] + 0.4 * d and a["y0"] - 0.4 * d <= cy <= a["y1"] + 0.4 * d for a in accs): continue
        if any(abs(cx - b["x"]) < 0.9 * d for b in bars): continue
        xi, yi = int(round(cx)), int(round(cy))
        if not (2 <= yi < H - 2 and 2 <= xi < W - 2): continue
        # sap gövdesi üstünde mi? (başın merkez sütunu yukarı ve aşağı uzun süren mürekkep)
        colw = ink[max(0, yi - int(1.6 * d)):yi + int(1.6 * d) + 1, max(0, xi - 1):xi + 2].any(1)
        if colw.mean() > 0.92: continue
        if ledger_ok(ink, cx, cy, staff, d) < 2: continue
        # baş bölgesinde gerçekten mürekkep var mı (çizgisiz görüntüde)?
        reg = ink[max(0, yi - int(0.45 * d)):yi + int(0.45 * d) + 1, max(0, xi - int(0.7 * d)):xi + int(0.7 * d) + 1]
        if reg.size == 0 or reg.mean() < 0.25: continue
        inner = ink[max(0, yi - int(0.15 * d)):yi + int(0.15 * d) + 1, max(0, xi - int(0.22 * d)):xi + int(0.22 * d) + 1]
        hollow = inner.size and inner.mean() < 0.35 and _center_gray(gray, cx, cy, d) > gray_threshold(gray)
        # başa bitişik sap (başın sağ kenarından yukarı / sol kenarından aşağı)
        st_ = None
        for s_ in stems:
            dx = s_["x"] - cx
            if 0.2 * d <= dx <= 1.0 * d and s_["y1"] < cy - 1.5 * d and s_["y2"] >= cy - 0.8 * d: st_, up = s_, True
            elif -1.0 * d <= dx <= -0.2 * d and s_["y2"] > cy + 1.5 * d and s_["y1"] <= cy + 0.8 * d: st_, up = s_, False
            if st_ is not None: break
        if c["kind"] == "whole":
            if not hollow or st_ is not None: continue
            band = ink[max(0, yi - int(0.6 * d)):yi + int(0.6 * d) + 1, max(0, xi - int(1.2 * d)):xi + int(1.2 * d) + 1]
            cs = np.where(band.any(0))[0]
            if not len(cs) or not (1.2 * d <= cs.max() - cs.min() + 1 <= 2.3 * d): continue
            new_w.append(dict(x=cx, y=cy, kind="hollow", conf=round(min(0.95, c["score"] + 0.15), 2), up=True, stem=None, whole=True, src="sweep"))
        else:
            if st_ is None or hollow: continue
            new_f.append(dict(kind="filled", x=cx, y=cy, conf=round(min(0.9, c["score"] + 0.1), 2), up=up, stem=st_, src="sweep"))
        known.append((cx, cy))
    return new_f, new_w


# ------------------------------------------------------------------ 4b. değiştirme işaretleri (♯ ♭ ♮)
def _stroke_clusters(ink, d, x_from):
    """Uzun dikey çizgi (1.9d-3.6d) taşıyan bitişik sütun grupları -> [dict(x0,x1,a,b)] (a,b: en uzun sütunun y aralığı)."""
    H, W = ink.shape
    good = {}
    for x in range(int(x_from), W):
        runs = _vruns(ink[:, x], gap=1)
        if not runs: continue
        a, b = max(runs, key=lambda r: r[1] - r[0])
        if 1.9 * d <= b - a + 1 <= 3.6 * d: good[x] = (a, b)
    out, cur = [], []
    for x in sorted(good):
        if cur and x - cur[-1] > 1:
            out.append(cur); cur = []
        cur.append(x)
    if cur: out.append(cur)
    cl = []
    for g in out:
        if g[-1] - g[0] + 1 > 0.5 * d: continue                      # çok geniş: sap + baş, çizgi değil
        xb = max(g, key=lambda x: good[x][1] - good[x][0])
        cl.append(dict(x0=g[0], x1=g[-1], a=good[xb][0], b=good[xb][1]))
    return cl


def find_accidentals(nl, staff, d, x_from):
    """♯/♮ (iki dikey çizgi + çapraz çubuklar) ve ♭ (tek çizgi + sağ altta kursak) bulur.
    -> (nl_temiz, [dict(kind, x0, x1, y0, y1)]). Temiz görüntüde bu işaretler silinir; böylece sap/baş/sus bulma bozulmaz."""
    top, bot = float(staff[0]), float(staff[4])
    ya, yb = int(top - 2.0 * d), int(bot + 2.0 * d)
    ink = nl[ya:yb] > 0
    cl = _stroke_clusters(ink, d, x_from)
    accs, used = [], set()
    for i in range(len(cl) - 1):
        A, B = cl[i], cl[i + 1]
        sep = (B["x0"] + B["x1"]) / 2 - (A["x0"] + A["x1"]) / 2
        if not (0.28 * d <= sep <= 1.1 * d): continue
        la, lb = A["b"] - A["a"], B["b"] - B["a"]
        if min(la, lb) < 0.7 * max(la, lb): continue
        if abs((A["a"] + A["b"]) / 2 - (B["a"] + B["b"]) / 2) > 0.65 * d: continue
        y0, y1 = max(A["a"], B["a"]), min(A["b"], B["b"])
        if y1 - y0 < 1.0 * d: continue
        gx0, gx1 = A["x1"] + 1, B["x0"] - 1
        mid = ink[int(y0 + 0.3 * d):int(y1 - 0.3 * d), gx0:gx1 + 1] if gx1 >= gx0 else np.zeros((0, 0), bool)
        narrow = gx1 - gx0 + 1 <= max(2, int(0.25 * d))
        if narrow:
            # sıkışık basılmış ♯: çizgiler arası 1-2 piksel. Çapraz çubuk = iki çizgiyi birlikte boydan boya kesen satır grubu
            span = ink[int(y0):int(y1) + 1, A["x0"]:B["x1"] + 1]
            full = span.all(1) if span.size else np.zeros(0, bool)
            nb_ = int(np.sum(full[1:] & ~full[:-1])) + int(full[:1].sum()) if len(full) else 0
            if nb_ < 2: continue
        elif mid.size == 0 or mid.mean() < 0.18: continue                # çapraz çubuk yok: iki sap
        # ♯ ve ♮ iki ayrı çapraz çubuk taşır; ♭ kursağı ya da kiriş tek leke oluşturur
        prof = ink[y0:y1 + 1, gx0:gx1 + 1].mean(1) if gx1 >= gx0 and not narrow else np.ones(0)
        bands_ = 0; inb = False
        for v_ in prof:
            if v_ >= 0.5 and not inb: bands_ += 1; inb = True
            elif v_ < 0.5: inb = False
        if bands_ < 2 and not narrow: continue
        xa_, xb_ = max(0, A["x0"] - 2), B["x1"] + 3
        k = max(2, int(0.5 * d))
        above = ink[max(0, min(A["a"], B["a"]) - k):min(A["a"], B["a"]), xa_:xb_]
        below = ink[max(A["b"], B["b"]) + 1:max(A["b"], B["b"]) + 1 + k, xa_:xb_]
        if (above.size and above.mean() > 0.3) or (below.size and below.mean() > 0.3): continue   # uçlar baş/kirişe bağlı: nota sapı
        ya_, yb_ = min(A["a"], B["a"]), max(A["b"], B["b"])
        kk = max(2, int(0.3 * d))
        if gx1 >= gx0:
            capt = ink[ya_:ya_ + kk, gx0:gx1 + 1]; capb = ink[yb_ - kk + 1:yb_ + 1, gx0:gx1 + 1]
            if (capt.size and capt.mean() > 0.3) or (capb.size and capb.mean() > 0.3): continue   # iki sapın arası uçlarda doluysa baş/kiriş vardır
        ov = (min(A["b"], B["b"]) - max(A["a"], B["a"])) / float(max(la, lb))
        kind = "sharp" if ov >= 0.68 else "natural"
        accs.append(dict(kind=kind, x0=A["x0"], x1=B["x1"], y0=min(A["a"], B["a"]) + ya, y1=max(A["b"], B["b"]) + ya))
        used.add(i); used.add(i + 1)
    for i, A in enumerate(cl):
        if i in used: continue
        L = A["b"] - A["a"] + 1
        if L > 3.0 * d: continue
        xr = A["x1"] + 1
        w_ = int(0.85 * d)
        low = ink[int(A["b"] - 1.0 * d):A["b"] + 1, xr:xr + w_]
        upp = ink[A["a"]:int(A["a"] + 0.9 * d), xr:xr + w_]
        if low.size == 0 or upp.size == 0: continue
        if low.any(0).mean() < 0.55 or low.mean() < 0.3: continue      # sağ altta kursak var
        if upp.mean() > 0.06: continue                                  # üstte baş/kiriş yok
        # bemolün kursağı ile sağındaki nota başı arasında boşluk sütunu olur; kesintisiz devam ediyorsa "kursak" aslında
        # bu çizgiyi sap olarak kullanan nota başıdır (♯ işaretinin sağ çizgisi sapa yapışmış durum)
        lowx = ink[int(A["b"] - 1.0 * d):A["b"] + 1, xr:xr + int(1.3 * d)].any(0)
        if len(lowx) >= int(1.2 * d) and lowx[:int(1.2 * d)].all(): continue
        # sol yanda baş/kiriş devamı olmamalı (sap sola doğru bir şeye bağlı değil)
        accs.append(dict(kind="flat", x0=A["x0"], x1=A["x1"] + int(0.6 * d), y0=A["a"] + ya, y1=A["b"] + ya))
    clean = nl.copy()
    pad = int(0.3 * d)
    for a in accs:
        pr = pad if a["kind"] != "flat" else 0           # ♭'nın hemen sağındaki baş silinmesin
        clean[int(a["y0"]) - 1:int(a["y1"]) + 2, max(0, int(a["x0"]) - pad):int(a["x1"]) + pr + 1] = 0
    return clean, sorted(accs, key=lambda a: a["x0"])


def apply_accidentals(events, accs, d, clef, key):
    """İşareti sağındaki en yakın başa bağlar; ölçü sonuna (çizgiye) kadar aynı perdeye uygular. Notaların name/midi/acc alanları güncellenir."""
    notes = [e for e in events if e["type"] == "note"]
    own = {}
    for a in accs:
        cand = [n for n in notes if a["x1"] - 0.2 * d <= n["x"] <= a["x1"] + 2.3 * d and a["y0"] - 0.6 * d <= n["y"] <= a["y1"] + 0.6 * d]
        if not cand: continue
        n = min(cand, key=lambda n: n["x"] - a["x1"] + 0.3 * abs(n["y"] - (a["y0"] + a["y1"]) / 2))
        own[id(n)] = dict(sharp=1, flat=-1, natural=0)[a["kind"]]; n["accidental"] = a["kind"]
    state = {}
    kalt = key_alter(key)
    for e in sorted(events, key=lambda e: e["x"]):
        if e["type"] == "bar": state = {}; continue
        if e["type"] != "note": continue
        if id(e) in own: state[e["step"]] = own[id(e)]
        alt = state.get(e["step"])
        if alt is None: continue
        dn = (30 if clef == "G" else 18) + e["step"]
        letter = "CDEFGAB"[dn % 7]; octv = dn // 7
        e["midi"] = 12 * (octv + 1) + [0, 2, 4, 5, 7, 9, 11][dn % 7] + alt
        e["acc"] = alt
        e["name"] = letter + ("♭" if alt < 0 else "♯" if alt > 0 else "") + str(octv)


def whole_heads(nl, gray, staff, d, x_from, heads, bars=()):
    """Sapsız içi boş başlar (bütün nota, akor dahil). İkili görüntüde delik kapanabildiği için: geniş dolu leke + gri tonda açık merkez."""
    top, bot = float(staff[0]), float(staff[4])
    ya, yb = int(top - 2.3 * d), int(bot + 2.3 * d)
    ink = (nl[ya:yb] > 0).astype(np.float32)
    rx, ry = 0.85 * d, 0.55 * d
    E = _ellipse_mask(rx, ry).astype(np.float32); E /= E.sum()
    fE = cv2.filter2D(ink, -1, E, borderType=cv2.BORDER_CONSTANT)
    kern = np.ones((int(0.9 * d) | 1, int(1.4 * d) | 1), np.uint8)
    peak = (fE >= 0.62) & (fE >= cv2.dilate(fE, kern) - 1e-6)
    peak[:, :int(x_from)] = False
    n, lab, st, cen = cv2.connectedComponentsWithStats(peak.astype(np.uint8))
    thr = gray_threshold(gray)
    out = []
    for i in range(1, n):
        cx, cy = float(cen[i][0]), float(cen[i][1]) + ya
        if not (top - 2.2 * d <= cy <= bot + 2.2 * d): continue
        if any((b["x0"] - 2.0 * d <= cx <= b["x1"] + 2.0 * d) if b["kind"].startswith("repeat") else (b["x0"] - 0.8 * d <= cx <= b["x1"] + 0.8 * d) for b in bars): continue
        if _center_gray(gray, cx, cy, d) <= thr: continue                      # merkez açık renk değil: dolu baş / leke
        if ledger_ok(ink > 0, cx, cy, staff, d, ya) < 2: continue
        ring_ok = _ring_gray(gray, cx, cy, d) < thr and _center_gray(gray, cx, cy, d) > thr + 30 and fE[int(cy - ya), int(cx)] >= 0.80
        # ikinci yol (çizgi üstündeki bütün nota: çizgi silinince halka incelir): ikili görüntüde ortası delik, yatay geniş oval
        xi_, yi_ = int(round(cx)), int(round(cy - ya))
        inner = ink[max(0, yi_ - int(0.18 * d)):yi_ + int(0.18 * d) + 1, max(0, xi_ - int(0.25 * d)):xi_ + int(0.25 * d) + 1]
        band = ink[max(0, yi_ - int(0.6 * d)):yi_ + int(0.6 * d) + 1, max(0, xi_ - int(1.1 * d)):xi_ + int(1.1 * d) + 1]
        cols_ = np.where(band.any(0))[0]
        wide = len(cols_) and (cols_.max() - cols_.min() + 1) >= 1.3 * d and (cols_.max() - cols_.min() + 1) <= 2.1 * d
        hole_ok = inner.size and inner.mean() <= 0.35 and wide and fE[yi_, xi_] < 0.80 and fE.max() > 0 and \
            ink[max(0, yi_ - int(0.6 * d)):yi_ + int(0.6 * d) + 1, max(0, xi_ - int(0.9 * d)):xi_ + int(0.9 * d) + 1].mean() >= 0.45
        if not (ring_ok or hole_ok): continue   # koyu halka + açık merkez
        # halkanın yanında uzun dikey çizgi (sap) varsa bütün nota değildir
        xi, yi = int(cx), int(cy - ya)
        stem = False
        for xx in range(max(0, xi - int(1.4 * d)), min(ink.shape[1], xi + int(1.4 * d) + 1)):
            col = ink[max(0, yi - int(2.6 * d)):yi + int(2.6 * d), xx] > 0
            runs = _vruns(col, gap=1)
            if runs and max(b2 - a2 for a2, b2 in runs) >= 2.8 * d and abs(xx - xi) > 0.6 * d: stem = True; break
            if runs and max(b2 - a2 for a2, b2 in runs) >= 3.6 * d: stem = True; break     # porte boyu çizgi (ölçü/bitiş çizgisi) içinden geçiyor
        if stem: continue
        if any(abs(cx - e["x"]) < 0.9 * d and abs(cy - e["y"]) < 0.7 * d for e in list(heads) + out): continue
        out.append(dict(x=cx, y=cy, kind="hollow", conf=0.85, up=True, stem=None, whole=True))
    return out


def find_ties(nl, staff, d, x_from, heads):
    """Bağ (tie) / legato yayı: başlar ve saplar silindikten sonra kalan ince, yatay, kavisli çizgiler.
    -> [dict(x0, x1, y0, y1, cy)]. Hangi notaları bağladığı olaylar oluşturulduktan sonra belirlenir."""
    top, bot = float(staff[0]), float(staff[4])
    m = (nl > 0).astype(np.uint8).copy()
    H, W = m.shape
    ya, yb = max(0, int(top - 2.2 * d)), min(H, int(bot + 2.2 * d))
    m[:ya] = 0; m[yb:] = 0; m[:, :int(x_from)] = 0
    for h in heads:
        cv2.ellipse(m, (int(h["x"]), int(h["y"])), (int(0.85 * d), int(0.62 * d)), 0, 0, 360, 0, -1)
        for ex in h.get("extra", []):
            cv2.ellipse(m, (int(ex["x"]), int(ex["y"])), (int(0.85 * d), int(0.62 * d)), 0, 0, 360, 0, -1)
        if h.get("stem") is not None:
            xl, xr = stem_edges(nl > 0, h["stem"])
            m[int(h["stem"]["y1"]):int(h["stem"]["y2"]) + 1, max(0, xl - 1):xr + 2] = 0
    n, lab, st, _ = cv2.connectedComponentsWithStats(m)
    out = []
    for i in range(1, n):
        x, y, w, h_, a = st[i]
        if not (0.9 * d <= w <= 8 * d and 0.12 * d <= h_ <= 1.1 * d and w >= 2.2 * h_): continue
        comp = lab[y:y + h_, x:x + w] == i
        colc = comp.sum(0); cols = np.where(colc > 0)[0]
        if len(cols) < 0.85 * w: continue                               # kesintisiz olmalı
        if colc.mean() > 0.45 * d: continue                             # kalın: kiriş / sus / yazı
        cyc = np.array([np.where(comp[:, c])[0].mean() for c in cols])
        q = max(1, len(cols) // 5)
        ends = (cyc[:q].mean() + cyc[-q:].mean()) / 2; mid = cyc[len(cols) // 2 - q // 2: len(cols) // 2 + q // 2 + 1].mean()
        curved = abs(mid - ends) >= 0.12 * d                            # düşük çözünürlükte kısa yay düz görünebilir:
        out.append(dict(x0=float(x), x1=float(x + w - 1), y0=float(y), y1=float(y + h_ - 1), cy=float(y + mid), curved=curved,
                        lab=(i, lab, x, y, w, h_)))                     # düz olanlar link_ties'ta ek koşulla kabul edilir
    return out


def link_ties(events, ties, d):
    """Her yayı iki uçtaki notaya bağlar. Aynı perde -> bağ (tie: süreler birleşir); farklı perde -> legato (slur)."""
    notes = sorted([e for e in events if e["type"] == "note" and not e.get("chord")], key=lambda e: e["x"])
    used = []
    for t in ties:
        L = [n for n in notes if t["x0"] - 1.6 * d <= n["x"] <= t["x0"] + 0.9 * d and abs(n["y"] - t["cy"]) <= 1.6 * d]
        R = [n for n in notes if t["x1"] - 0.9 * d <= n["x"] <= t["x1"] + 1.6 * d and abs(n["y"] - t["cy"]) <= 1.6 * d]
        if not L or not R: continue
        a = min(L, key=lambda n: abs(n["x"] - t["x0"])); b = min(R, key=lambda n: abs(n["x"] - t["x1"]))
        if b["x"] <= a["x"]: continue
        between = [n for n in notes if a["x"] < n["x"] < b["x"]]
        if not t.get("curved", True):
            # düz görünen yay: yalnız aynı perdedeki iki komşu notayı, sapların ters tarafından (baş tarafı) bağlıyorsa kabul
            def head_side(n):
                if n.get("stem") is None: return True
                return (t["cy"] < n["y"]) if n["stem"] == "down" else (t["cy"] > n["y"])
            if not (a["step"] == b["step"] and not between and head_side(a) and head_side(b)
                    and abs(t["cy"] - a["y"]) <= 1.6 * d): continue
        if a["step"] == b["step"] and not between:
            a["tie"] = True; b["tied"] = True
        else:
            a["slur_start"] = True; b["slur_end"] = True
        used.append(t)
    return used


def find_rests(nl, staff, d, x_from, heads, bars):
    top, bot = float(staff[0]), float(staff[4])
    m = (nl > 0).astype(np.uint8).copy()
    H, W = m.shape
    m[:int(top - 0.6 * d)] = 0; m[int(bot + 0.6 * d):] = 0; m[:, :int(x_from)] = 0
    for h in heads:
        if h.get("stem") is None:
            cv2.ellipse(m, (int(h["x"]), int(h["y"])), (int(1.2 * d), int(0.8 * d)), 0, 0, 360, 0, -1)
            continue
        xl, xr = stem_edges(nl > 0, h["stem"])
        m[:, max(0, xl - 2):xr + 3] = 0
        cv2.ellipse(m, (int(h["x"]), int(h["y"])), (int(0.95 * d), int(0.75 * d)), 0, 0, 360, 0, -1)
        if h["kind"] != "hollow":     # bayrak / kiriş bölgesi: sap ucundan içe doğru
            st_ = h["stem"]; up = h["up"]
            tip = stem_tip(nl > 0, st_, h, d)
            ya, yb = (tip - int(0.5 * d), tip + int(2.4 * d)) if up else (tip - int(2.4 * d), tip + int(0.5 * d))
            m[max(0, ya):max(0, yb), max(0, xl - int(1.8 * d)):xr + int(1.8 * d)] = 0
    for b in bars:
        m[:, max(0, int(b["x0"] - 2)):int(b["x1"] + 3)] = 0
        if b["kind"].startswith("repeat"):     # tekrar noktaları yalnız bir yanda: sağdaki/soldaki ilk sus silinmesin
            lft = 1.9 * d if b["kind"] in ("repeat_end", "repeat_both") else 0.5 * d
            rgt = 1.9 * d if b["kind"] in ("repeat_start", "repeat_both") else 0.5 * d
            m[:, max(0, int(b["x0"] - lft)):int(b["x1"] + rgt)] = 0
    n, _, st, _ = cv2.connectedComponentsWithStats(m)
    out = []
    for i in range(1, n):
        x, y, w, h, a = st[i]
        if a < 0.55 * d * d: continue
        cy = y + h / 2; cx = x + w / 2
        if w / max(h, 1) > 4.0 and h < 0.5 * d: continue            # kiriş artığı / yatay çizgi
        if not (top + 0.9 * d <= cy <= top + 3.2 * d) and h >= 0.9 * d: continue   # sus işareti porte ortasında durur
        if 0.6 * d <= w <= 1.7 * d and h >= 2.4 * d and h <= 3.8 * d: dur, kind = 1.0, "quarter"
        elif 0.6 * d <= w <= 1.9 * d and 0.9 * d <= h < 2.4 * d and top <= cy <= bot: dur, kind = 0.5, "eighth"
        elif 0.7 * d <= w <= 1.9 * d and 0.25 * d <= h <= 0.8 * d and a >= 0.7 * w * h:
            if abs(y - (top + d)) <= 0.3 * d: dur, kind = 4.0, "whole"           # 4. çizgiden aşağı sarkar
            elif abs((y + h) - (top + 2 * d)) <= 0.3 * d: dur, kind = 2.0, "half"   # orta çizginin üstüne oturur
            else: continue
        else: continue
        out.append(dict(x=float(cx), y=float(cy), dur=dur, rest=kind, conf=0.8, box=[int(x), int(y), int(x + w), int(y + h)]))
    return out


def pitch_of(step, clef, key):
    dn = (30 if clef == "G" else 18) + step
    letter = "CDEFGAB"[dn % 7]; octv = dn // 7
    midi = 12 * (octv + 1) + [0, 2, 4, 5, 7, 9, 11][dn % 7]
    acc = key_alter(key).get(letter, 0)
    return letter + ("♭" if acc < 0 else "♯" if acc > 0 else "") + str(octv), midi + acc, acc


def pitch_conf(y, staff, d, margin):
    """Perde güveni. Baş merkezi tam çizgi/aralık hizasındaysa yüksek; arada kalıyorsa karar tam porte taramasının
    iki komşu perde arasındaki puan farkına (margin) göre verilir. Fark büyükse perde yine nettir."""
    sp = (float(staff[4]) - y) / (d / 2); frac = abs(sp - round(sp))
    geo = 1.0 - max(0.0, frac - 0.15) * 1.6                # 0.15'e kadar kayma cezasız, 0.5'te 0.44
    if margin is None: return max(0.3, geo)
    sweep = float(np.clip(0.55 + 3.0 * margin, 0.2, 1.0))  # fark 0.15 -> 1.0, fark 0 -> 0.55, ters -> düşük
    return float(np.clip(max(geo, sweep) if frac >= 0.25 else max(geo, 0.5 * (geo + sweep)), 0.2, 1.0))


def read_staff(nl, bw, gray, staff, d, clef=None, key_override=None, x_left=None):
    hx, key, clef_found = read_header(nl, bw, staff, d, x_left)
    if clef is None: clef = clef_found
    if key_override is not None: key = key_override
    nl_full = nl
    # portenin gerçek sağ ucu: 5 çizginin en az 4'ünde mürekkep olan en sağdaki sütun. Sağındaki her şey (logo, yazı) okunmaz.
    B_ = bw > 0
    rows_ = [B_[max(0, int(round(y)) - 1):int(round(y)) + 2].any(0) for y in staff]
    on_ = np.sum(rows_, axis=0) >= 4
    # başlıktan sağa doğru porte çizgileri kesintisiz (en çok 2d boşlukla) sürdüğü yere kadar
    x_right, gap_ = int(hx), 0
    for xx in range(int(hx), len(on_)):
        if on_[xx]: x_right, gap_ = xx, 0
        else:
            gap_ += 1
            if gap_ > 2 * d: break
    if x_right > hx + 4 * d:
        nl = nl.copy(); nl[:, x_right + int(0.6 * d):] = 0
    nl, accs = find_accidentals(nl, staff, d, hx)      # ♯ ♭ ♮ silinir: sap/baş/sus bulmayı bozmasınlar
    stems = find_stems(nl, staff, d, hx)
    heads = durations(nl, attach_heads(nl, gray, stems, d, staff), d, staff)
    for h in heads: h["sx"] = h["stem"]["x"]
    bars = classify_bars(nl, find_barlines(nl, staff, d, hx), staff, d, heads)
    wholes = whole_heads(nl, gray, staff, d, hx, heads, bars)
    # ilk sapın solundaki başlık sonrası tekrar/çift çizgi işaretleri başlıkla karışmasın
    bars = [b for b in bars if b["x"] > hx]
    ties = find_ties(nl, staff, d, hx, heads + wholes)
    nl_r = nl.copy()
    for t in ties:                                       # yaylar sus sanılmasın
        i, lab, x, y, w, h_ = t.pop("lab")
        if not t["curved"]: continue
        nl_r[y:y + h_, x:x + w][lab[y:y + h_, x:x + w] == i] = 0
    rests = find_rests(nl_r, staff, d, hx, heads + wholes, bars)
    # tam porte taraması: her perde satırı soldan sağa taranır (puanlar bir kez hesaplanır)
    _SWEEP.clear()
    _SWEEP["sc"] = sweep_scores(bw, staff, d, hx + 0.5 * d, nl.shape[1] - 5)
    refine_steps(_SWEEP["sc"], heads + [e for h in heads for e in h.get("extra", [])] + wholes, staff, d)
    # sap aramasının kaçırdığı başlar (çizgi üstündeki bütün nota, ♯'ye yapışık baş ...)
    add_f, add_w = sweep_heads(nl, bw, gray, staff, d, hx, stems, heads, wholes, rests, bars, accs)
    if add_w:
        wholes = wholes + add_w
        rests = [r for r in rests if not any(abs(r["x"] - w["x"]) < 1.2 * d for w in add_w)]
    if add_f:
        heads = durations(nl, sorted(heads + add_f, key=lambda h: h["x"]), d, staff)
        for h in heads: h["sx"] = h["stem"]["x"]
    voltas = find_voltas(bw, staff, d, hx)
    bot = float(staff[4])
    events = []
    for h in heads:
        sp = (bot - h["y"]) / (d / 2); step = int(round(sp)); frac = abs(sp - step)
        conf = h["conf"] * pitch_conf(h["y"], staff, d, h.get("pitch_margin"))
        name, midi, acc = pitch_of(step, clef, key)
        events.append(dict(type="note", x=h["x"], y=h["y"], step=step, name=name, midi=midi, acc=acc, dur=h["dur"],
                           hollow=h["kind"] == "hollow", stem=h["stemdir"], dot=bool(h["dot"]), beams=h["beams"], flags=h["flags"], conf=round(conf, 2),
                           group=h.get("group", 0)))
        for ex in h.get("extra", []):
            sp2 = (bot - ex["y"]) / (d / 2); st2 = int(round(sp2)); fr2 = abs(sp2 - st2)
            nm2, mi2, ac2 = pitch_of(st2, clef, key)
            events.append(dict(type="note", x=h["x"], y=ex["y"], step=st2, name=nm2, midi=mi2, acc=ac2, dur=h["dur"],
                               hollow=h["kind"] == "hollow", stem=h["stemdir"], dot=bool(h["dot"]), beams=h["beams"], flags=h["flags"],
                               conf=round(ex["conf"] * pitch_conf(ex["y"], staff, d, ex.get("pitch_margin")), 2), chord=True))
    for w_ in wholes:
        sp = (bot - w_["y"]) / (d / 2); step = int(round(sp)); fr_ = abs(sp - step)
        name, midi, acc = pitch_of(step, clef, key)
        events.append(dict(type="note", x=w_["x"], y=w_["y"], step=step, name=name, midi=midi, acc=acc, dur=4.0, hollow=True, stem=None,
                           dot=False, beams=0, flags=0, conf=round(w_["conf"] * pitch_conf(w_["y"], staff, d, w_.get("pitch_margin")), 2)))
    for r in rests:
        events.append(dict(type="rest", x=r["x"], y=r["y"], dur=r["dur"], rest=r["rest"], conf=r["conf"]))
    for b in bars:
        events.append(dict(type="bar", x=b["x"], kind=b["kind"]))
    events.sort(key=lambda e: e["x"])
    apply_accidentals(events, accs, d, clef, key)
    ties = link_ties(events, ties, d)
    for e in events:
        for v in voltas:
            if v["x0"] - 0.5 * d <= e["x"] <= v["x1"] + 0.5 * d: e["volta"] = v["n"]
    return dict(key=key, clef=clef, header_end=hx, events=events, voltas=voltas, accidentals=accs,
                ties=[dict(x0=t["x0"], x1=t["x1"], y0=t["y0"], y1=t["y1"]) for t in ties])


# ------------------------------------------------------------------ 6. ölçü denetimi
def measure_report(rows, beats=None, ds=None):
    """rows: [events,...] (porte başına). Ölçüleri çizgilere göre böler, toplam süreyi vuruşla karşılaştırır.
    ds: porte başına porte aralığı (piksel). Boş ölçü eşiği buna göre ölçeklenir (önceden sabit 40 pikseldi:
    büyük porteli görüntüde iki yakın çizgi arası "boş ölçü", küçükte gerçek boş ölçü gözden kaçabiliyordu)."""
    meas = []
    for si, ev in enumerate(rows):
        cur = dict(staff=si, total=0.0, items=0, start_x=None); first = True
        for e in ev:
            if e["type"] == "bar":
                if cur["items"]:
                    cur["end_x"] = e["x"]; cur["end_bar"] = e["kind"]; meas.append(cur)
                elif cur["start_x"] is not None and e["x"] - cur["start_x"] > (3.0 * ds[si] if ds else 40):
                    # iki çizgi arası geniş ama hiçbir şey okunmadı: kaçan nota/sus var demektir, sessizce atlanmaz
                    cur["end_x"] = e["x"]; cur["end_bar"] = e["kind"]; cur["empty"] = True; meas.append(cur)
                cur = dict(staff=si, total=0.0, items=0, start_x=e["x"], start_bar=e["kind"])
                first = False
            else:
                if cur["start_x"] is None: cur["start_x"] = e["x"]
                cur["total"] += e["dur"] if not e.get("chord") else 0; cur["items"] += 1   # akorun ek sesleri süre eklemez
                cur.setdefault("ev", []).append(e)
        if cur["items"]:
            cur["end_x"] = None; cur["end_bar"] = "row_end"; meas.append(cur)
    if beats is None:
        full = [round(m["total"] * 2) / 2 for m in meas if m["total"] >= 2 and m["items"] >= 2]
        full = [t for t in full if t in (2.0, 2.5, 3.0, 3.5, 4.0, 5.0, 6.0)] or [4.0]
        beats = max(set(full), key=full.count) if full else 4.0
    for i, m in enumerate(meas):
        m["index"] = i + 1
        diff = m["total"] - beats
        m["status"] = "empty" if m.get("empty") else "ok" if abs(diff) < 0.01 else ("pickup" if (i == 0 and diff < 0) else ("short" if diff < 0 else "long"))
        m["total"] = round(m["total"], 3)
        # bağlam kanıtı: ölçünün toplamı tam vuruş ediyorsa içindeki notaların süre/perde okuması birbirini doğruluyor
        if m["status"] in ("ok", "pickup"):
            for e in m.get("ev", []):
                if e["type"] == "note" and "conf_raw" not in e:
                    e["conf_raw"] = e["conf"]; e["conf"] = round(1 - (1 - e["conf"]) * 0.6, 2)
    # öncü ölçü (anacrusis): ilk ölçü eksikse eserin son ölçüsü de genelde o kadar eksik yazılır; ikisi birlikte tam
    # ölçü ediyorsa son ölçü de "tutuyor" sayılır (önceden "kısa" diye işaretleniyordu)
    if len(meas) >= 2 and meas[0]["status"] == "pickup" and meas[-1]["status"] == "short" \
            and abs(meas[-1]["total"] + meas[0]["total"] - beats) < 0.01:
        meas[-1]["status"] = "pickup"; meas[-1]["pickup_end"] = True
    return beats, meas


def consensus_key(keys):
    """Donanım her portede tekrarlanır: bir portede okunamayan (0) donanım diğerlerinden alınır."""
    nz = [k for k in keys if k != 0]
    if not nz: return 0
    return max(set(nz), key=lambda k: (nz.count(k), -abs(k)))
