"""Ekran görüntüsündeki (birden çok pencere / sayfa) partisyonları bulup ayırır.

1. Uzun yatay çizgiler bulunur (porte çizgileri); x aralığı benzer olanlar aynı sütundadır.
2. Her sütunda çizgiler 5'li porteler olarak gruplanır (silik çizgi aralık düzenliliğinden tamamlanır).
3. Üst üste duran porteler aynı eserdir; aralarındaki boşluk çok büyükse, ölçek ya da genişlik değişiyorsa yeni eser başlar.
4. Her eser kırpılıp ayrı analiz edilir (donanım, ölçü, sistem bilgisi eser başına çıkar)."""
import time
import cv2, numpy as np
from .detect import binarize, analyze_image, fit_grid


def _lines_mask(bw):
    h, w = bw.shape
    return cv2.morphologyEx(bw, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (max(w // 40, 30), 1)))


def find_staff_boxes(img):
    """-> [dict(x0,x1,top,bot,d)] ; ekranın tamamında porte çizgisi arar (çizgiler tüm genişliği kaplamak zorunda değil)."""
    bw = binarize(img); H, W = bw.shape
    lines = _lines_mask(bw)
    n, lab, st, _ = cv2.connectedComponentsWithStats(lines)
    # Bir bileşen tek çizgi olmayabilir: porte çizgisi üstüne oturan kiriş/ölçü çizgisi onu komşu çizgiyle birleştirir,
    # büyütülmüş sayfada çizgi 5-7 px kalınlaşır. (Önceden yüksekliği 8 px'i aşan bileşen tümden atılıyordu; büyük
    # gösterilen sayfalarda bütün porteler kayboluyordu.) Bu yüzden bileşenin satır profiline bakılır: genişliğinin
    # %60'ından fazlası dolu olan ardışık satırlar bir çizgidir. Koyu masaüstü gibi kalın dolu alanlar (>10 px) çizgi değildir.
    segs = []
    minw = max(W * 0.03, 60)
    for i in range(1, n):
        x, y, w, h, a = st[i]
        if w < minw: continue
        sub = lab[y:y + h, x:x + w] == i
        full = np.where(sub.sum(1) >= 0.6 * w)[0]
        if len(full) == 0: continue
        runs = np.split(full, np.where(np.diff(full) > 1)[0] + 1)
        for r in runs:
            if len(r) > 10: continue
            ya, yb = y + r.min() - 2, y + r.max() + 2
            if ya < 0 or yb >= H: continue
            # çizgi açık zemin üzerinde olmalı: hemen üstü ve altı çoğunlukla boş (koyu kenar şeritleri, pencere çerçeveleri elenir)
            if (bw[ya, x:x + w] > 0).mean() > 0.5 or (bw[yb, x:x + w] > 0).mean() > 0.5: continue
            segs.append((int(x), int(x + w), float(y + r.mean())))
    if not segs: return []
    # sütun: x aralıkları ÇAKIŞAN çizgiler. (Önceden sol/sağ uçların 0,02·W içinde olması aranıyordu; ama porte çizgisinin
    # sol ucu anahtar/akolad yüzünden her çizgide farklı yerde kesiliyor (60+ px), aynı porte birkaç "sütuna" bölünüp
    # 5 çizgiye ulaşamıyor ve atlanıyordu.)
    def overlap(a0, a1, b0, b1):
        return max(0, min(a1, b1) - max(a0, b0)) / max(1, min(a1 - a0, b1 - b0))
    cols = []
    for sg in sorted(segs, key=lambda q: -(q[1] - q[0])):          # uzun çizgiler önce sütunu kurar
        for c in cols:
            if overlap(c["x0"], c["x1"], sg[0], sg[1]) >= 0.6:
                c["ys"].append(sg[2]); c["x0"] = min(c["x0"], sg[0]); c["x1"] = max(c["x1"], sg[1]); break
        else: cols.append(dict(x0=sg[0], x1=sg[1], ys=[sg[2]]))
    boxes = []
    for c in cols:
        ys = sorted(c["ys"])
        if len(ys) < 4: continue
        diffs = np.diff(ys)
        small = np.sort(diffs)[:max(3, len(diffs) // 2)]
        dest = float(np.median(small))
        if dest < 3: continue
        cur = [ys[0]]; groups = []
        for y, df in zip(ys[1:], diffs):
            if df > 2.5 * dest: groups.append(cur); cur = [y]
            else: cur.append(y)
        groups.append(cur)
        for g in groups:
            grid = fit_grid(g, dest, lambda y: 1.0)
            if grid is None: continue
            boxes.append(dict(x0=c["x0"], x1=c["x1"], top=grid[0], bot=grid[4], d=(grid[4] - grid[0]) / 4))
    return sorted(boxes, key=lambda b: (b["x0"] // max(1, W // 8), b["top"]))


def group_pieces(boxes):
    """Porte kutularını eserlere ayırır. -> [[box,...], ...]
    Aynı eser: aynı sütunda (x aralıkları büyük ölçüde çakışıyor; ilk satırın girintili, son satırın kısa olması
    eseri bölmez), aynı porte aralığı ve aralarında makul boşluk."""
    def overlap(a, b):
        return max(0, min(a["x1"], b["x1"]) - max(a["x0"], b["x0"])) / max(1, min(a["x1"] - a["x0"], b["x1"] - b["x0"]))
    pieces = []
    for b in sorted(boxes, key=lambda b: (b["top"], b["x0"])):
        best = None
        for p in pieces:
            last = p[-1]
            same_col = overlap(last, b) >= 0.6
            same_scale = abs(last["d"] - b["d"]) < 0.2 * last["d"]
            gap = b["top"] - last["bot"]
            if same_col and same_scale and 0 < gap < 16 * last["d"] and (best is None or last["bot"] > best[-1]["bot"]): best = p
        (best.append(b) if best is not None else pieces.append([b]))
    return pieces


def light_regions(img, min_frac=0.02):
    """Ekrandaki açık renkli büyük alanlar (nota sayfası / görüntüleyici penceresi). -> [(x0, y0, x1, y1)]"""
    H, W = img.shape[:2]; k = 4
    g = cv2.cvtColor(cv2.resize(img, (W // k, H // k), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
    m = (g >= 190).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))       # yazı/nota delikleri sayfayı bölmesin
    n, lab, st, _ = cv2.connectedComponentsWithStats(m, 8)
    out = []
    for i in range(1, n):
        x, y, w, h, a = st[i]
        if a >= min_frac * m.size and w * k >= 200 and h * k >= 150: out.append((x * k, y * k, min(W, (x + w) * k), min(H, (y + h) * k)))
    return out


def merge_by_region(pieces, regions):
    """Aynı açık alandaki (aynı sayfadaki) ve aynı sütundaki porte grupları tek eserdir. Küçük gösterilen sayfada bazı
    porte çizgileri ekran görüntüsünde kaybolur; aradaki boşluk büyür ve sayfa birkaç "esere" bölünürdü."""
    def reg_of(p):
        cx = (p[0]["x0"] + p[0]["x1"]) / 2; cy = (p[0]["top"] + p[-1]["bot"]) / 2
        return next((i for i, r in enumerate(regions) if r[0] <= cx <= r[2] and r[1] <= cy <= r[3]), None)
    def ov(a, b):
        a0, a1 = min(x["x0"] for x in a), max(x["x1"] for x in a); b0, b1 = min(x["x0"] for x in b), max(x["x1"] for x in b)
        return max(0, min(a1, b1) - max(a0, b0)) / max(1, min(a1 - a0, b1 - b0))
    out = []
    for p in sorted(pieces, key=lambda p: p[0]["top"]):
        r = reg_of(p)
        tgt = next((q for q in out if r is not None and q["reg"] == r and ov(q["boxes"], p) >= 0.6), None)
        if tgt: tgt["boxes"] = sorted(tgt["boxes"] + p, key=lambda b: b["top"])
        else: out.append(dict(reg=r, boxes=list(p)))
    return out


def crop_box(piece, shape, region=None):
    """Kırpım: yatayda portelerin genişliği (+ anahtar payı); dikeyde sayfanın görünen açık alanı (varsa).
    Böylece tarayıcının atladığı porteler de kırpımda kalır ve okuyucu onları kendi porte bulucusuyla yeniden bulur."""
    H, W = shape[:2]; d = piece[0]["d"]
    x0 = max(0, int(min(b["x0"] for b in piece) - 5 * d)); x1 = min(W, int(max(b["x1"] for b in piece) + 2 * d))
    y0 = max(0, int(piece[0]["top"] - 9 * d)); y1 = min(H, int(piece[-1]["bot"] + 9 * d))
    if region is not None:
        y0 = min(y0, max(0, region[1])); y1 = max(y1, min(H, region[3]))
        x0 = max(x0, region[0]); x1 = min(x1, region[2])
    return x0, y0, x1, y1


def dhash(img, n=16):
    g = cv2.resize(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), (n + 1, n), interpolation=cv2.INTER_AREA)
    return (g[:, 1:] > g[:, :-1]).flatten()


def same_piece(h1, h2, thr=0.12):
    return float(np.mean(h1 != h2)) < thr


def split_screen(img, min_notes=3, yolo=True, keep_ctx=False):
    """-> [dict(bbox, img, result, hash)] ; ekran görüntüsündeki tüm partisyonlar, yukarıdan aşağı / soldan sağa."""
    out = []
    regions = light_regions(img)
    for g in merge_by_region(group_pieces(find_staff_boxes(img)), regions):
        p = g["boxes"]
        x0, y0, x1, y1 = crop_box(p, img.shape, regions[g["reg"]] if g["reg"] is not None else None)
        crop = img[y0:y1, x0:x1]
        t0 = time.perf_counter()
        try: res = analyze_image(crop, use_yolo=yolo, keep_ctx=keep_ctx)
        except Exception as ex:
            import sys, traceback; print("[NotaOku] eser okunamadı:", repr(ex), file=sys.stderr); traceback.print_exc(); continue
        res["ms"] = round((time.perf_counter() - t0) * 1000, 1)       # bu eserin analiz süresi (FPS ölçümü için)
        nn = sum(1 for s in res["staves"] for e in s["events"] if e["type"] == "note")
        if nn < min_notes: continue
        out.append(dict(bbox=(x0, y0, x1, y1), img=crop, result=res, hash=dhash(crop)))
    out.sort(key=lambda r: (r["bbox"][0] // 400, r["bbox"][1]))
    return out
