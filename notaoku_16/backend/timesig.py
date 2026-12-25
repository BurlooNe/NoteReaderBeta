"""Ölçü hanesi (time signature) okuma.

Daha önce ölçü hanesi hiç okunmuyordu: rowreader.read_header rakamları yalnız "anahtar/donanım değil" diye atlıyor,
ölçünün vuruş sayısı ölçü toplamlarının en sık değerinden TAHMİN ediliyordu (measure_report). Ölçülerin çoğu yanlış
okunduğunda tahmin de yanlış çıkıyor, bu kez doğru ölçüler "tutmuyor", yanlışlar "tutuyor" görünüyordu.

Yöntem:
  1. Porte başındaki anahtar/donanımdan sonra, üst ve alt yarıda birlikte mürekkep olan sütun kümesi ölçü hanesidir.
  2. Bu bölge yalnız porte çizgisi satırları silinerek (rakamı kesmeden) alınır, porte ortasından üst/alt diye bölünür.
  3. Her yarıdaki bağlı bileşenler rakamdır; 24x32 boyuta getirilip şablonlarla karşılaştırılır (en yakın komşu, IoU).
     Şablonlar: tools/build_timesig_templates.py ile Verovio'nun 5 SMuFL müzik yazı tipinden (Leipzig, Bravura, Leland,
     Petaluma, Gootville; hepsi SIL OFL) ve 3 metin yazı tipinden (DejaVu Serif Bold, Liberation Serif Bold,
     Crimson Text SemiBold) üretilip backend/timesig_templates.npz'ye kaydedildi.
  Desteklenmeyen: C (ortak zaman) ve kesik C (¢) işaretleri; rakam olmadıkları için okunmaz, ölçü süresi tahmin edilir.
Güven düşükse sonuç döndürülmez (None): ölçü süresi tahmine kalır ve arayüz bunu "tahmin" diye gösterir."""
import os
import cv2
import numpy as np

TPL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "timesig_templates.npz")
GW, GH = 24, 32
_TPL = None


def norm_glyph(mask):
    """İkili glif -> sabit boyutlu (en-boy oranı korunarak ortalanmış) float dizi."""
    ys, xs = np.nonzero(mask)
    if len(ys) == 0: return np.zeros((GH, GW), np.float32)
    m = mask[ys.min():ys.max() + 1, xs.min():xs.max() + 1].astype(np.uint8) * 255
    h, w = m.shape; k = min((GH - 2) / h, (GW - 2) / w)
    r = cv2.resize(m, (max(1, int(round(w * k))), max(1, int(round(h * k)))), interpolation=cv2.INTER_AREA)
    out = np.zeros((GH, GW), np.float32); y0 = (GH - r.shape[0]) // 2; x0 = (GW - r.shape[1]) // 2
    out[y0:y0 + r.shape[0], x0:x0 + r.shape[1]] = r / 255.0
    return out


def holes(mask):
    """Glifteki kapalı boşluk sayısı (8: 2, 6/9/0/4: 1, diğerleri 0)."""
    m = (mask > 0).astype(np.uint8)
    pad = np.pad(m, 1); inv = (1 - pad).astype(np.uint8)
    n, lab = cv2.connectedComponents(inv, connectivity=4)
    small = sum(1 for i in range(1, n) if (lab == i).sum() >= max(3, 0.01 * m.size) and not (lab[0, :] == i).any())
    return small


def templates():
    global _TPL
    if _TPL is None:
        if not os.path.exists(TPL_PATH): _TPL = ([], np.zeros((0, GH, GW), np.float32), [])
        else:
            z = np.load(TPL_PATH, allow_pickle=False)
            _TPL = (list(z["labels"]), z["glyphs"].astype(np.float32), list(z["holes"]))
    return _TPL


def classify(mask):
    """-> (etiket, benzerlik 0-1, ikinci en iyi farklı etiketle fark)"""
    labels, G, H = templates()
    if not labels: return None, 0.0, 0.0
    g = norm_glyph(mask); hn = holes(mask)
    inter = np.minimum(G, g).sum((1, 2)); uni = np.maximum(G, g).sum((1, 2)) + 1e-6
    sc = inter / uni
    sc = sc - 0.05 * (np.array(H) != hn)          # boşluk sayısı tutmayan şablona küçük ceza (porte çizgisi boşluk kapatabilir)
    best = {}
    for l, s in zip(labels, sc): best[l] = max(best.get(l, -1), float(s))
    ranked = sorted(best.items(), key=lambda kv: -kv[1])
    top = ranked[0]; second = ranked[1][1] if len(ranked) > 1 else 0.0
    return top[0], top[1], top[1] - second


def _line_free(bw, staff, d, x0, x1):
    """Bölgedeki ikili görüntü; porte çizgisi satırları yalnız üstünde ve altında mürekkep yoksa silinir (rakam kesilmez)."""
    y0 = int(staff[0] - 0.6 * d); y1 = int(staff[4] + 0.6 * d)
    H, W = bw.shape; y0 = max(0, y0); y1 = min(H, y1); x0 = max(0, int(x0)); x1 = min(W, int(x1) + 1)
    reg = (bw[y0:y1, x0:x1] > 0).copy()
    t = max(1, int(round(0.1 * d)))
    for ly in staff:
        r0 = int(round(ly)) - t - y0; r1 = int(round(ly)) + t + 1 - y0
        if r0 < 1 or r1 >= reg.shape[0]: continue
        above = reg[r0 - 1]; below = reg[r1]
        keep = above & below
        reg[r0:r1, ~keep] = False
    return reg, y0


def halves(reg, mid, d):
    """Bölgeyi porte ortasından (3. çizgi) ikiye ayırıp her yarıdaki rakam parçalarını verir.
    Üst ve alt rakam orta çizgide birbirine değebildiği için bileşenler yarılar AYRI ayrı aranır."""
    out = []
    cut = int(round(mid))
    for part, y_off in ((reg[:cut], 0), (reg[cut + 1:], cut + 1)):
        n, lab, st, _ = cv2.connectedComponentsWithStats(part.astype(np.uint8), 8)
        comps = []
        for i in range(1, n):
            x, y, w, h, a = st[i]
            if a < 0.15 * d * d or h < 0.8 * d or h > 2.4 * d: continue     # rakam yüksekliği ~2d (iki aralık)
            m = np.zeros(reg.shape, bool); m[y_off:y_off + part.shape[0]] = lab == i
            comps.append((x, m))
        out.append(sorted(comps, key=lambda c: c[0]))
    return out


def read_region(bw, staff, d, x0, x1):
    """Ölçü hanesi bölgesini okur -> dict(num, den, text, conf, kind) ya da None."""
    reg, y0 = _line_free(bw, staff, d, x0 - 0.2 * d, x1 + 0.2 * d)
    mid = staff[2] - y0
    top, bot = halves(reg, mid, d)
    if not top or not bot: return None
    def number(parts):
        digs, confs = [], []
        for x, m in parts:
            l, s, mg = classify(m)
            if l is None or not l.isdigit(): return None, 0
            digs.append(l); confs.append(min(s, 0.5 + mg))
        return int("".join(digs)), min(confs)
    num, c1 = number(top); den, c2 = number(bot)
    if num is None or den is None: return None
    conf = min(c1, c2)
    if den not in (1, 2, 4, 8, 16) or not (1 <= num <= 16) or conf < 0.42: return None
    return dict(num=num, den=den, text=f"{num}/{den}", conf=round(conf, 2), kind="digits")


def beats_of(ts):
    """Ölçü hanesi -> çeyrek nota cinsinden ölçü süresi (6/8 -> 3,0; 2/2 -> 4,0)."""
    return ts["num"] * 4.0 / ts["den"]


def consensus(found):
    """Portelerden okunan hanelerden en sık olanı (ilk portede hane genelde yalnız bir kez yazılır)."""
    f = [t for t in found if t]
    if not f: return None
    texts = [t["text"] for t in f]
    best = max(set(texts), key=lambda t: (texts.count(t), max(x["conf"] for x in f if x["text"] == t)))
    return max((x for x in f if x["text"] == best), key=lambda x: x["conf"])


def choose_beats(rows, meter, measure_report):
    """Okunan ölçü hanesini ölçü toplamlarıyla çapraz denetler.
    Hane okunmuşsa kullanılır; ANCAK hanenin vuruşuyla tutan ölçü sayısı, toplamlardan tahmin edilen vuruşla tutanların
    yarısından azsa (ve tahmin ölçülerin en az %40'ında tutuyorsa) okuma şüphelidir, tahmin kullanılır.
    -> (beats, meas, kaynak)"""
    est_beats, est_meas = measure_report(rows)
    if not meter: return est_beats, est_meas, "tahmin"
    b = beats_of(meter)
    if abs(b - est_beats) < 1e-6: return est_beats, est_meas, "ölçü hanesi"
    beats, meas = measure_report(rows, b)
    ok_read = sum(m["status"] in ("ok", "pickup") for m in meas)
    ok_est = sum(m["status"] in ("ok", "pickup") for m in est_meas)
    if ok_est >= 0.4 * max(1, len(est_meas)) and ok_read < 0.5 * ok_est:
        return est_beats, est_meas, "tahmin (okunan hane ölçülerle çelişti)"
    return beats, meas, "ölçü hanesi"
