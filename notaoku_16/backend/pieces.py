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
    segs = [(int(x), int(x + w), float(y + h / 2)) for x, y, w, h, a in st[1:] if h <= 8 and w >= max(W * 0.05, 60)]
    if not segs: return []
    # sütun: x aralığı (x0,x1) birbirine yakın olan çizgiler
    tol = max(12, 0.02 * W); cols = []
    for sg in sorted(segs):
        for c in cols:
            if abs(c["x0"] - sg[0]) <= tol and abs(c["x1"] - sg[1]) <= tol * 2:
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
    """Porte kutularını eserlere ayırır. -> [[box,...], ...]"""
    pieces = []
    for b in sorted(boxes, key=lambda b: (round(b["x0"] / 40), b["top"])):
        for p in pieces:
            last = p[-1]
            same_col = abs(last["x0"] - b["x0"]) < 0.04 * max(last["x1"], 1) + 30 and abs(last["x1"] - b["x1"]) < 0.04 * max(last["x1"], 1) + 60
            same_scale = abs(last["d"] - b["d"]) < 0.2 * last["d"]
            gap = b["top"] - last["bot"]
            if same_col and same_scale and 0 < gap < 16 * last["d"]: p.append(b); break
        else: pieces.append([b])
    return pieces


def crop_box(piece, shape):
    H, W = shape[:2]; d = piece[0]["d"]
    x0 = max(0, int(min(b["x0"] for b in piece) - 5 * d)); x1 = min(W, int(max(b["x1"] for b in piece) + 2 * d))
    y0 = max(0, int(piece[0]["top"] - 9 * d)); y1 = min(H, int(piece[-1]["bot"] + 9 * d))
    return x0, y0, x1, y1


def dhash(img, n=16):
    g = cv2.resize(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), (n + 1, n), interpolation=cv2.INTER_AREA)
    return (g[:, 1:] > g[:, :-1]).flatten()


def same_piece(h1, h2, thr=0.12):
    return float(np.mean(h1 != h2)) < thr


def split_screen(img, min_notes=3, yolo=True, keep_ctx=False):
    """-> [dict(bbox, img, result, hash)] ; ekran görüntüsündeki tüm partisyonlar, yukarıdan aşağı / soldan sağa."""
    out = []
    for p in group_pieces(find_staff_boxes(img)):
        x0, y0, x1, y1 = crop_box(p, img.shape)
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
