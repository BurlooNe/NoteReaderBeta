"""Sentetik, kesin etiketli nota veri seti üreticisi (YOLO detection + görev düzeyi referans).

Neden sentetik?  Bkz. datasets/README.md. Kısaca: lisansı uygun gerçek veri seti (DeepScoresV2, CC BY 4.0, 81,7 GB)
bu ortamdan indirilemedi; elimizdeki 3 gerçek görselin lisansı belirsiz. Sentetik sayfalarda her sembolün kutusu ve
her notanın perdesi/süresi üretim sırasında KESİN bilinir (insan doğrulaması gerekmez, motor çıktısı kullanılmaz).

Nasıl üretilir?
 1. Rastgele ama kurala uygun bir parça yazılır (anahtar, donanım, ölçü, ritim grupları, sus, ♯♭♮, akor, söz).
    Değiştirme işareti yalnız gerektiğinde yazılır (donanım + ölçü içi geçerli işaretler izlenir) -> görüntü ile
    referans perde aynı kuralı kullanır.
 2. ABC olarak Verovio'ya (LGPL-3.0 dizgi motoru, Leipzig yazı tipi SIL OFL) verilir, SVG üretilir.
 3. SVG iki kez görüntüye çevrilir: (a) normal siyah-beyaz sayfa, (b) her sembol örneği benzersiz renkte.
    (b)'deki tam renk eşleşmesinden her örneğin kutusu piksel düzeyinde çıkarılır.
 4. Porte aralığı d piksel olacak ölçekte çizilir (eğitimde d~U(10,15), okuyucu çıkarımda d=12'ye ölçekler).
 5. Koşul (bozulma) uygulanır: temiz / jpeg / bulanık / gürültü / düşük çözünürlük / eğik (±0,8°).
 6. Eğitim-doğrulama için 640x640 karolar (512 adım) kesilir; test sayfaları bütün olarak, her koşul ayrı saklanır.

Bölme parça (sayfa) bazındadır: her parça tek sayfadır ve yalnız bir kümeye girer; karolar sayfasının kümesinde kalır.

Kullanım:
  python -m tools.synth_dataset datasets/synth --train 160 --val 30 --test 40
Çıktı:
  datasets/synth/images/{train,val}/*.png, labels/{train,val}/*.txt, data.yaml
  datasets/synth/test/<koşul>/{images,labels}/*  + test/truth/*.json (perde/süre/ölçü referansı)
  datasets/synth/manifest.json (tohumlar, koşullar, sayılar)
"""
import argparse, json, math, os, random, re, sys, xml.etree.ElementTree as ET
import numpy as np, cv2

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from backend.omr_classes import CLASSES, CID, SMUFL

SVGNS = "http://www.w3.org/2000/svg"; XLINK = "http://www.w3.org/1999/xlink"
ET.register_namespace("", SVGNS); ET.register_namespace("xlink", XLINK)

LETTERS = "CDEFGAB"
SEMI = [0, 2, 4, 5, 7, 9, 11]
SHARP_ORDER, FLAT_ORDER = "FCGDAEB", "BEADGCF"
KEYS = {0: "C", 1: "G", 2: "D", 3: "A", 4: "E", -1: "F", -2: "Bb", -3: "Eb", -4: "Ab"}
SYL = ["la", "le", "na", "ne", "ki", "ko", "da", "dir", "ya", "lan", "ay", "gel", "sen", "ben", "yol", "su", "gül", "ka", "ra", "me"]
CONDITIONS = ["temiz", "jpeg", "bulanik", "gurultu", "dusuk_coz", "egik"]


# ------------------------------------------------------------------ 1. parça üretimi
def key_alt(key):
    a = {}
    for c in (SHARP_ORDER[:key] if key > 0 else FLAT_ORDER[:-key]): a[c] = 1 if key > 0 else -1
    return a


def abc_pitch(letter, octave, acc_mark):
    """letter 'C'..'B', octave 4 = orta Do oktavı. acc_mark: '', '^', '_', '='"""
    if octave >= 5:
        s = letter.lower() + "'" * (octave - 5)
    else:
        s = letter + "," * (4 - octave)
    return acc_mark + s


def gen_piece(rng):
    clef = "G" if rng.random() < 0.82 else "F"
    key = rng.choice([0, 0, 1, 1, 2, -1, -1, -2, 3, -3])
    num = rng.choice([4, 4, 4, 3, 3, 2])
    nmeas = rng.randint(10, 24)
    # diyatonik indeks (C0 = 0, C4 = 28): sol anahtarı A3..C6, fa anahtarı C2..E4 (ek çizgiler dahil)
    lo, hi = (26, 42) if clef == "G" else (14, 30)
    kalt = key_alt(key)
    lyrics = rng.random() < 0.6
    chord_p = 0.12 if clef == "G" else 0.0
    measures = []                     # her ölçü: [olay] olay: dict(kind='note'|'rest', dur16, pitches=[(letter,oct,alt,mark)])
    cur = rng.randint((lo + hi) // 2 - 3, (lo + hi) // 2 + 3)
    for m in range(nmeas):
        units = num * 4; groups = []
        if num == 4 and rng.random() < 0.10:          # tam ölçülük sus: 4/4'te birlik sus (z16). (ABC 'Z' Verovio'da numaralı çok ölçülük sus çiziyor)
            measures.append([[dict(kind="rest", dur16=16)]]); continue
        left = units
        # şarkılara yakın ritim dağılımı: dörtlük ve sekizlik ağırlıklı, uzun notalar ve onaltılıklar daha seyrek
        if num == 4 and rng.random() < 0.14: groups.append([16]); left = 0
        elif num == 3 and rng.random() < 0.12: groups.append([12]); left = 0
        while left > 0:
            opts = []
            if left >= 8: opts += [[8], [8], [6, 2]]
            opts += [[4]] * 5 + [[2, 2]] * 4 + [[1, 1, 2], [2, 1, 1], [1, 1, 1, 1], [3, 1]]
            opts = [o for o in opts if sum(o) <= left]
            g = rng.choice(opts); groups.append(g); left -= sum(g)
        state = {}                    # ölçü içi geçerli değiştirme: (harf, oktav) -> alt
        events = []
        for g in groups:
            ge = []
            for du in g:
                rest = du in (16, 8, 4, 2, 1) and rng.random() < (0.2 if du >= 8 else 0.1)
                if rest:
                    ge.append(dict(kind="rest", dur16=du)); continue
                cur = max(lo, min(hi, cur + rng.choice([-3, -2, -1, -1, 0, 1, 1, 2, 3, 4, -4])))
                idxs = [cur]
                if rng.random() < chord_p and du >= 4 and cur + 2 <= hi: idxs.append(cur + 2 if rng.random() < 0.6 else min(hi, cur + 4))
                pits = []
                for di in idxs:
                    letter, octv = LETTERS[di % 7], di // 7
                    want = kalt.get(letter, 0)
                    if rng.random() < 0.12: want = rng.choice([-1, 0, 1])
                    have = state.get((letter, octv), kalt.get(letter, 0))
                    mark = ""
                    if want != have:
                        mark = {1: "^", -1: "_", 0: "="}[want]; state[(letter, octv)] = want
                    pits.append((letter, octv, want, mark))
                ge.append(dict(kind="note", dur16=du, pitches=pits))
            events.append(ge)
        measures.append(events)
    return dict(clef=clef, key=key, num=num, measures=measures, lyrics=lyrics,
                title=rng.choice(["", "", "Etüt", "Küçük Şarkı", "Türkü", "Alıştırma"]))


def piece_to_abc(p, rng, per_line=4):
    lines = ["X:1", f"T:{p['title']}" if p["title"] else "T: ", f"M:{p['num']}/4", "L:1/16",
             f"K:{KEYS[p['key']]}" + (" clef=bass" if p["clef"] == "F" else "")]
    body, words, row, wrow = [], [], [], []
    for mi, m in enumerate(p["measures"]):
        parts = []
        for g in m:
            s = ""
            for e in g:
                if e["kind"] == "mrest": s += "Z"
                elif e["kind"] == "rest": s += f"z{e['dur16']}"
                else:
                    ps = [abc_pitch(l, o, mk) for l, o, a, mk in e["pitches"]]
                    # akor: Verovio'nun ABC okuyucusu [..]'dan sonraki uzunluğu uygulamıyor -> her sese ayrı uzunluk yazılır
                    s += ("[" + "".join(q + str(e["dur16"]) for q in ps) + "]") if len(ps) > 1 else ps[0] + str(e["dur16"])
                    wrow.append(rng.choice(SYL))
            parts.append(s)
        row.append(" ".join(parts))
        if (mi + 1) % per_line == 0 or mi == len(p["measures"]) - 1:
            bar = " |]" if mi == len(p["measures"]) - 1 else " |"
            body.append(" | ".join(row) + bar)
            words.append(" ".join(wrow)); row, wrow = [], []
    for b, w in zip(body, words):
        lines.append(b)
        if p["lyrics"] and w: lines.append("w: " + w)
    return "\n".join(lines) + "\n"


def truth_of(p):
    """Görev düzeyi referans: okuma sırasına göre notalar (perde, MIDI, süre) ve ölçü süreleri."""
    notes, meas = [], []
    for mi, m in enumerate(p["measures"]):
        tot = 0
        for g in m:
            for e in g:
                tot += e["dur16"]
                if e["kind"] in ("rest", "mrest"):
                    notes.append(dict(m=mi, kind="rest", dur=e["dur16"] / 4, full=e["kind"] == "mrest")); continue
                for k, (l, o, a, mk) in enumerate(e["pitches"]):
                    midi = 12 * (o + 1) + SEMI[LETTERS.index(l)] + a
                    name = l + ("♯" if a > 0 else "♭" if a < 0 else "") + str(o)
                    notes.append(dict(m=mi, kind="note", name=name, midi=midi, dur=e["dur16"] / 4, chord=k > 0))
        meas.append(tot / 4)
    return dict(clef=p["clef"], key=p["key"], beats=p["num"], notes=notes, measures=meas)


# ------------------------------------------------------------------ 2-3. çizim ve kutu çıkarımı
_TK = None


def render_svg(abc, rng):
    """Tek Verovio örneği yeniden kullanılır (her sayfada yeni örnek açmak birkaç düzine sayfadan sonra çöküyordu)."""
    global _TK
    import verovio
    if _TK is None:
        verovio.enableLog(verovio.LOG_OFF) if hasattr(verovio, "enableLog") else None
        _TK = verovio.toolkit()
    tk = _TK
    tk.resetOptions() if hasattr(tk, "resetOptions") else None
    tk.setOptions({"pageWidth": rng.choice([1900, 2100, 2300]), "pageHeight": 60000, "adjustPageHeight": True,
                   "scale": 50, "unit": rng.choice([8.0, 8.5, 9.0, 9.5]), "header": "none" if rng.random() < 0.3 else "auto",
                   "footer": "none", "breaks": "encoded" if rng.random() < 0.5 else "auto", "spacingSystem": rng.choice([10, 12, 14])})
    if not tk.loadData(abc): raise RuntimeError("verovio yükleyemedi")
    return tk.renderToSVG(1)


def _palette(i):
    # 8'in katları, uçlardan uzak: kenar yumuşatmasının karışık renkleri bir kimliğe denk gelmesin
    i += 1
    r, g, b = 16 + 8 * (i % 28), 16 + 8 * ((i // 28) % 28), 16 + 8 * ((i // 784) % 28)
    return r, g, b


TARGET = {"notehead", "rest", "accid", "keyAccid", "clef", "barLine", "dots", "flag"}


def color_svg(svg):
    """Hedef sembollerin her örneğine benzersiz renk verir. -> (renkli_svg, [(sınıf, (r,g,b))])"""
    root = ET.fromstring(svg); inst = []
    for g in root.iter(f"{{{SVGNS}}}g"):
        c = (g.get("class") or "").split()
        c = c[0] if c else ""
        if c not in TARGET: continue
        if c == "barLine": cls = "barline"
        elif c == "dots": cls = "aug_dot"
        else:
            u = g.find(f"{{{SVGNS}}}use")
            if u is None: continue
            code = (u.get(f"{{{XLINK}}}href") or "#")[1:5]
            cls = SMUFL.get(code)
            if cls is None: continue
        if c == "dots" and len(list(g)) == 0: continue
        rgb = _palette(len(inst)); hexc = "#%02x%02x%02x" % rgb
        g.set("style", f"fill:{hexc};stroke:{hexc};color:{hexc}")
        for ch in g.iter():
            if ch is not g:
                ch.set("fill", hexc); ch.set("stroke", hexc) if ch.tag.endswith("path") or ch.tag.endswith("ellipse") else None
        inst.append((cls, rgb))
    return ET.tostring(root, encoding="unicode"), inst


def svg_scale_for(svg, d_target):
    """Porte aralığı (SVG birimi 180) d_target piksel olacak cairosvg ölçeği."""
    m = re.search(r'class="definition-scale"[^>]*viewBox="0 0 (\d+) (\d+)"', svg)
    w_px = float(re.search(r'<svg width="([\d.]+)px"', svg).group(1))
    unit_px = w_px / float(m.group(1))
    sp = re.findall(r'class="staff">\s*<path d="M[\d.]+ ([\d.]+) L[\d. ]+"[^>]*/>\s*<path d="M[\d.]+ ([\d.]+) ', svg)
    space = float(sp[0][1]) - float(sp[0][0]) if sp else 180.0
    return d_target / (space * unit_px)


def rasterize(svg, scale):
    import cairosvg
    png = cairosvg.svg2png(bytestring=svg.encode(), scale=scale, background_color="white")
    img = cv2.imdecode(np.frombuffer(png, np.uint8), cv2.IMREAD_COLOR)
    return img


def boxes_from_colors(cimg, inst, pad=1):
    """Renkli çizimde her örneğin tam renkli piksellerinden kutu. -> [(sınıf, x0, y0, x1, y1)]"""
    rgb = cimg[:, :, ::-1].astype(np.int32)
    code = (rgb[:, :, 0] << 16) | (rgb[:, :, 1] << 8) | rgb[:, :, 2]
    want = {(r << 16) | (g << 8) | b: (k, cls) for k, (cls, (r, g, b)) in enumerate(inst)}
    flat = code.ravel(); sel = np.isin(flat, np.fromiter(want.keys(), np.int64))
    idx = np.nonzero(sel)[0]; vals = flat[idx]
    order = np.argsort(vals, kind="stable"); idx, vals = idx[order], vals[order]
    out = []
    if len(vals) == 0: return out
    cuts = np.nonzero(np.diff(vals))[0] + 1
    W = cimg.shape[1]
    for seg_i, seg_v in zip(np.split(idx, cuts), np.split(vals, cuts)):
        if len(seg_i) < 3: continue
        ys, xs = seg_i // W, seg_i % W
        k, cls = want[int(seg_v[0])]
        out.append((cls, int(xs.min()) - pad, int(ys.min()) - pad, int(xs.max()) + 1 + pad, int(ys.max()) + 1 + pad))
    return out


# ------------------------------------------------------------------ 5. koşullar
def degrade(img, boxes, cond, rng):
    if cond == "temiz": return img, boxes
    if cond == "jpeg":
        q = rng.randint(22, 40); ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, q]); return cv2.imdecode(buf, 1), boxes
    if cond == "bulanik":
        s = rng.uniform(0.9, 1.3); return cv2.GaussianBlur(img, (0, 0), s), boxes
    if cond == "gurultu":
        g = img.astype(np.float32) * rng.uniform(0.85, 0.95) + rng.uniform(8, 25)
        g += np.random.default_rng(rng.randint(0, 1 << 30)).normal(0, rng.uniform(8, 16), g.shape[:2])[:, :, None]
        return np.clip(g, 0, 255).astype(np.uint8), boxes
    if cond == "dusuk_coz":
        f = rng.uniform(0.5, 0.65); h, w = img.shape[:2]
        small = cv2.resize(img, (int(w * f), int(h * f)), interpolation=cv2.INTER_AREA)
        return cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR), boxes
    if cond == "egik":
        a = rng.uniform(-0.8, 0.8); h, w = img.shape[:2]
        M = cv2.getRotationMatrix2D((w / 2, h / 2), a, 1.0)
        out = cv2.warpAffine(img, M, (w, h), flags=cv2.INTER_LINEAR, borderValue=(255, 255, 255))
        nb = []
        for c, x0, y0, x1, y1 in boxes:
            pts = np.array([[x0, y0, 1], [x1, y0, 1], [x0, y1, 1], [x1, y1, 1]], float) @ M.T
            nb.append((c, int(pts[:, 0].min()), int(pts[:, 1].min()), int(math.ceil(pts[:, 0].max())), int(math.ceil(pts[:, 1].max()))))
        return out, nb
    raise ValueError(cond)


def yolo_lines(boxes, W, H, ox=0, oy=0, tw=None, th=None, min_keep=0.5):
    tw, th = tw or W, th or H; out = []
    for c, x0, y0, x1, y1 in boxes:
        a = (x1 - x0) * (y1 - y0)
        cx0, cy0, cx1, cy1 = max(x0, ox), max(y0, oy), min(x1, ox + tw), min(y1, oy + th)
        if cx1 <= cx0 or cy1 <= cy0: continue
        if (cx1 - cx0) * (cy1 - cy0) < min_keep * a: continue
        out.append(f"{CID[c]} {((cx0 + cx1) / 2 - ox) / tw:.6f} {((cy0 + cy1) / 2 - oy) / th:.6f} {(cx1 - cx0) / tw:.6f} {(cy1 - cy0) / th:.6f}")
    return out


def tiles(img, boxes, size=640, stride=512):
    H, W = img.shape[:2]
    ys = list(range(0, max(1, H - size) + 1, stride)) or [0]
    xs = list(range(0, max(1, W - size) + 1, stride)) or [0]
    if ys[-1] + size < H: ys.append(H - size)
    if xs[-1] + size < W: xs.append(W - size)
    for y in ys:
        for x in xs:
            t = np.full((size, size, 3), 255, np.uint8); crop = img[max(0, y):y + size, max(0, x):x + size]
            t[:crop.shape[0], :crop.shape[1]] = crop
            yield x, y, t, yolo_lines(boxes, W, H, max(0, x), max(0, y), size, size)


_SVG_CACHE = {}


def make_page(seed, d_target, cond):
    rng = random.Random(seed)
    p = gen_piece(rng); abc = piece_to_abc(p, rng, per_line=rng.choice([3, 4, 5]))
    if seed not in _SVG_CACHE:                  # aynı parçanın farklı koşulları tek çizimden üretilir
        _SVG_CACHE.clear(); _SVG_CACHE[seed] = render_svg(abc, rng)
    svg = _SVG_CACHE[seed]
    sc = svg_scale_for(svg, d_target)
    img = rasterize(svg, sc)
    csvg, inst = color_svg(svg)
    # renkli çizim 3 kat büyük: ince çizgilerin (ölçü çizgisi ~1,5 px) kenar yumuşatmasız iç pikselleri kalsın
    cimg = rasterize(csvg, sc * 3)
    boxes = [(c, int(x0 // 3), int(y0 // 3), int(-(-x1 // 3)), int(-(-y1 // 3))) for c, x0, y0, x1, y1 in boxes_from_colors(cimg, inst, pad=2)]
    H_, W_ = img.shape[:2]
    boxes = [(c, max(0, x0), max(0, y0), min(W_, x1), min(H_, y1)) for c, x0, y0, x1, y1 in boxes]
    img2, boxes2 = degrade(img, boxes, cond, random.Random(seed * 7 + 1))
    return img2, boxes2, truth_of(p), abc, len(inst)


def gen_trainval(out, split, man):
    counts = {c: 0 for c in CLASSES}; lost = 0
    for name in ("train", "val"):
        os.makedirs(f"{out}/images/{name}", exist_ok=True); os.makedirs(f"{out}/labels/{name}", exist_ok=True)
        nt = 0; conds = {}
        for s in split[name]:
            r = random.Random(s + 99)
            cond = "temiz" if r.random() < 0.45 else r.choice(CONDITIONS[1:])
            d = r.uniform(10.0, 15.0); conds[cond] = conds.get(cond, 0) + 1
            img, boxes, truth, abc, ninst = make_page(s, d, cond); lost += ninst - len(boxes)
            for c, *_ in boxes: counts[c] += 1
            for x, y, t, lines in tiles(img, boxes):
                if not lines and r.random() < 0.7: continue          # boş karoların çoğunu at (az sayıda negatif örnek kalsın)
                base = f"p{s}_{x}_{y}"
                cv2.imwrite(f"{out}/images/{name}/{base}.png", t)
                open(f"{out}/labels/{name}/{base}.txt", "w").write("\n".join(lines) + ("\n" if lines else ""))
                nt += 1
        man["splits"][name] = dict(pages=len(split[name]), tiles=nt, seeds=[split[name][0], split[name][-1]], conditions=conds,
                                   scale_d="U(10,15) piksel")
        print(name, "sayfa", len(split[name]), "karo", nt, flush=True)
    man["class_instances_trainval_pages"] = counts; man["instances_without_visible_pixels"] = lost


def gen_test(out, split):
    os.makedirs(f"{out}/test/truth", exist_ok=True); counts = {c: 0 for c in CLASSES}
    for s in split["test"]:
        for cond in CONDITIONS:
            img, boxes, truth, abc, ninst = make_page(s, 12.0, cond)
            if cond == "temiz":
                for c, *_ in boxes: counts[c] += 1
            os.makedirs(f"{out}/test/{cond}/images", exist_ok=True); os.makedirs(f"{out}/test/{cond}/labels", exist_ok=True)
            cv2.imwrite(f"{out}/test/{cond}/images/p{s}.png", img)
            H, W = img.shape[:2]
            open(f"{out}/test/{cond}/labels/p{s}.txt", "w").write("\n".join(yolo_lines(boxes, W, H)) + "\n")
        json.dump(truth, open(f"{out}/test/truth/p{s}.json", "w"), ensure_ascii=False)
        open(f"{out}/test/truth/p{s}.abc", "w").write(abc)
    return dict(pages=len(split["test"]), conditions=CONDITIONS, scale_d=12.0, seeds=[split["test"][0], split["test"][-1]],
                class_instances_per_condition=counts)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("out"); ap.add_argument("--train", type=int, default=160)
    ap.add_argument("--val", type=int, default=30); ap.add_argument("--test", type=int, default=40); ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--only", choices=["test"], default=None)
    a = ap.parse_args(); out = a.out
    seeds = list(range(a.seed * 1000, a.seed * 1000 + a.train + a.val + a.test))
    split = {"train": seeds[:a.train], "val": seeds[a.train:a.train + a.val], "test": seeds[a.train + a.val:]}
    if a.only == "test":                      # Verovio uzun süreçlerde çöktüğü için test ayrı süreçte üretilir
        json.dump(gen_test(out, split), open(f"{out}/.test_manifest.json", "w"), ensure_ascii=False); return
    man = dict(generator="tools/synth_dataset.py", renderer="Verovio (ABC -> SVG) + cairosvg", classes=CLASSES, splits={},
               conditions=CONDITIONS, seed=a.seed, split_rule="parça (sayfa) bazında; tohumlar ardışık ve çakışmasız")
    gen_trainval(out, split, man)
    import subprocess
    subprocess.run([sys.executable, "-m", "tools.synth_dataset", out, "--train", str(a.train), "--val", str(a.val), "--test", str(a.test),
                    "--seed", str(a.seed), "--only", "test"], check=True, cwd=os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
    man["splits"]["test"] = json.load(open(f"{out}/.test_manifest.json")); os.remove(f"{out}/.test_manifest.json")
    with open(f"{out}/data.yaml", "w") as fh:
        fh.write(f"path: {os.path.abspath(out)}\ntrain: images/train\nval: images/val\nnames:\n" + "".join(f"  {i}: {c}\n" for i, c in enumerate(CLASSES)))
    json.dump(man, open(f"{out}/manifest.json", "w"), ensure_ascii=False, indent=1)
    print("bitti:", json.dumps({k: {kk: vv for kk, vv in v.items() if kk in ("pages", "tiles")} for k, v in man["splits"].items()}, ensure_ascii=False))


if __name__ == "__main__":
    main()
