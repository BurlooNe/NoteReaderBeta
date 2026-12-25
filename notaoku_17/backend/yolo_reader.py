"""YOLO çıktısı üzerinde NotaOku'ya özgü işlem: tespit kutularından okunabilir müzik.

Girdi: YOLO tespitleri (sınıf, kutu, güven) + sayfanın porte geometrisi.
Çıktı: kural tabanlı motorla AYNI biçimde sonuç sözlüğü (porteler, olaylar, ölçüler); böylece inceleme, düzeltme,
MIDI/WAV dışa aktarma hiç değişmeden YOLO sonucuyla çalışır.

Adımlar (her biri YOLO kutularına uygulanır):
 1. Porteye atama: kutu merkezi hangi portenin bandındaysa (porte ±3 aralık) o porteye; en yakın porte seçilir.
 2. Anahtar ve donanım: portedeki en soldaki clef_g/clef_f kutusu anahtarı; anahtarın sağında, ilk notadan önceki
    sharp/flat kutularının sayısı donanımı verir.
 3. Perde: nota başı kutusunun merkezi porte çizgilerine göre yarım-aralık adımına çevrilir (adım 0 = alt çizgi),
    anahtar ve donanımla nota adına/MIDI'ye dönüştürülür. Aynı x'teki başlar akor olarak işaretlenir.
 4. Değiştirme işaretleri: ölçü içindeki sharp/flat/natural kutusu sağındaki ilk başa bağlanır ve ölçü sonuna kadar
    aynı perdeye uygulanır (rowreader.apply_accidentals).
 5. Süre: notehead_whole = 4, notehead_half = 2, notehead_filled = 1; flag_8th / flag_16th kutusu başın sapına
    değiyorsa 1/2 / 1/4; aug_dot başın sağındaysa x1,5. Kiriş YOLO sınıfı DEĞİLDİR: kirişli notaların süresi, YOLO'nun
    bulduğu başın sapından izlenen kiriş geometrisiyle ölçülür (kural tabanlı ölçüm, rowreader.durations).
 6. Sus: sınıftan süre. Ölçü çizgisi: barline kutuları; tekrar işareti türü ve volta parantezleri geometri ile.
 7. Ölçü denetimi: ölçüler barline'lara göre bölünür, süre toplamı vuruşla karşılaştırılır (rowreader.measure_report).
Olayların güveni YOLO güvenidir (kutunun 'conf' değeri); kaynak olay üzerinde src="yolo" olarak yazılır.
"""
import numpy as np, cv2

from . import rowreader as R
from .omr_classes import RESTS, ACCIDENTALS

HEAD_DUR = {"notehead_whole": 4.0, "notehead_half": 2.0, "notehead_filled": 1.0}


def _c(b):  # kutu merkezi
    return (b[0] + b[2]) / 2.0, (b[1] + b[3]) / 2.0


def assign_staff(dets, staves):
    per = [[] for _ in staves]
    for det in dets:
        cx, cy = _c(det["box"]); best = None
        for i, s in enumerate(staves):
            d = (s[4] - s[0]) / 4
            if s[0] - 3.2 * d <= cy <= s[4] + 3.2 * d:
                dist = abs(cy - (s[0] + s[4]) / 2)
                if best is None or dist < best[0]: best = (dist, i)
        if best is not None: per[best[1]].append(det)
    return per


def _stem_for(stems, hx, hy, d):
    """YOLO başına bitişik sap (attach_heads ile aynı geometri: sap yukarıysa başın sağında, aşağıysa solunda)."""
    best = None
    for s in stems:
        side = hx - s["x"]
        up_ok = -1.6 * d < side < 0.2 * d and abs(s["y2"] - hy) < 0.9 * d and s["y1"] < hy - 1.5 * d
        dn_ok = -0.2 * d < side < 1.6 * d and abs(s["y1"] - hy) < 0.9 * d and s["y2"] > hy + 1.5 * d
        for ok, up in ((up_ok, True), (dn_ok, False)):
            if not ok: continue
            err = abs(side - (-0.55 * d if up else 0.55 * d))
            if best is None or err < best[0]: best = (err, s, up)
    return (best[1], best[2]) if best else (None, None)


def _tip(st, up):
    return st["y1"] if up else st["y2"]


def _count_layers(ink, x, y_outer, inward, d, line_rows):
    """Bir sütunda kirişin dış kenarından içeri doğru kiriş katmanlarını sayar.
    Porte çizgisi silinince kirişte açılan 1-3 piksellik delikler kapatılır."""
    H = ink.shape[0]; n = int(1.9 * d); col = []
    for k in range(-2, n):
        y = int(round(y_outer + inward * k))
        col.append(bool(0 <= y < H and 0 <= x < ink.shape[1] and ink[y, x]))
    raw = list(col)
    for k in range(1, len(col) - 1):              # silinmiş porte çizgisi satırı köprülenir
        y = int(round(y_outer + inward * (k - 2)))
        if not col[k] and y in line_rows and any(col[max(0, k - 4):k]) and any(col[k + 1:k + 5]): col[k] = True
    runs, cur, start = [], 0, 0                   # (başlangıç, uzunluk)
    for k, v in enumerate(col + [False]):
        if v:
            if not cur: start = k
            cur += 1
        elif cur:
            runs.append((start, cur)); cur = 0
    # Kiriş katmanları dış kenardan başlar ve aralarında en fazla ~yarım aralık boşluk olur. Daha içeride kalan ince
    # çizgiler (silinmemiş porte çizgisi, ek çizgi, söz) katman sayılmaz.
    # Bir kiriş ~0,5d kalınlıktadır. Çok uzun bir parça, araya düşen porte çizgisinin iki kirişi (ör. ana kiriş + kesik
    # onaltılık kirişi) birleştirdiği durumdur: parça porte çizgisi satırlarından bölünür.
    split = []
    for st, ln in runs:
        if ln > 0.85 * d:
            sub, c0 = [], None
            for k in range(st, st + ln + 1):
                y = int(round(y_outer + inward * (k - 2)))
                on = k < st + ln and y not in line_rows
                if on and c0 is None: c0 = k
                if not on and c0 is not None: sub.append((c0, k - c0)); c0 = None
            sub = [q for q in sub if q[1] >= max(2, 0.22 * d)]
            if len(sub) >= 2: split += sub; continue
        split.append((st, ln))
    n_l, end = 0, 2 + int(round(0.6 * d))
    for st, ln in split:
        if ln < max(2, 0.22 * d) or sum(raw[st:st + ln]) < max(2, 0.22 * d): continue   # yalnız köprüyle büyüyen parça sayılmaz
        if st > end: break
        n_l += 1; end = st + ln + int(round(0.6 * d))
    return n_l


def link_lonely_beams(geo, d):
    """Kirişi izlenebilen ama grubu kurulamayan nota: kiriş eğik/kalın olduğunda komşu notanın sap ucunda kiriş
    algılanmayabiliyor (rowreader.beam_info). İzlenen kiriş komşu sapa ulaşıyorsa komşu da aynı kirişe bağlanır;
    aksi halde ikinci nota kirişsiz dörtlük okunup ölçü toplamını bozuyordu (sentetik testte en sık 2. hata türü)."""
    gid = max([h.get("group", 0) or 0 for h in geo] + [0])
    for h in sorted(geo, key=lambda h: h["stem"]["x"]):
        if not h.get("beamed") or h.get("group"): continue
        best = None
        for n in geo:
            if n is h or n.get("beamed") or n["up"] != h["up"]: continue
            nx = n["stem"]["x"]
            reach = (nx > h["stem"]["x"] and h.get("_reach_r", -1e9) >= nx - 0.5 * d) or (nx < h["stem"]["x"] and h.get("_reach_l", 1e9) <= nx + 0.5 * d)
            if reach and (best is None or abs(nx - h["stem"]["x"]) < abs(best["stem"]["x"] - h["stem"]["x"])): best = n
        if best is None: continue
        gid += 1
        for x in (h, best):
            x["beamed"] = True; x["group"] = gid; x["beams"] = max(1, h.get("beams", 1)); x["flags"] = 0
            x["dur"] = (0.5 ** x["beams"]) * (1.5 if x.get("dot") else 1.0)


def recount_beams(nl, geo, d, staff):
    """Kirişli gruplarda her notanın kiriş sayısı: komşu sapların uçlarını birleştiren (eğik) doğru kirişin dış kenarıdır;
    notanın iki yanındaki birkaç sütunda bu kenardan içeri katman sayılır, büyük olan alınır (yarım kiriş de görülür)."""
    ink = nl > 0
    line_rows = {int(round(y)) + k for y in staff for k in (-1, 0, 1)}
    groups = {}
    for h in geo:
        if h.get("beamed") and h.get("group"): groups.setdefault(h["group"], []).append(h)
    for g in groups.values():
        g.sort(key=lambda h: h["stem"]["x"])
        if len(g) < 2: continue
        up = g[0]["up"]; inward = 1 if up else -1
        for i, h in enumerate(g):
            best = 0
            for j in (i - 1, i + 1):
                if not (0 <= j < len(g)): continue
                a, b = h["stem"], g[j]["stem"]
                gap = abs(b["x"] - a["x"])
                if gap < 0.8 * d: continue
                ta, tb = _tip(a, up), _tip(b, up)
                cnt = []
                for f in (0.25, 0.35, 0.45):
                    off = min(f * gap, 1.3 * d) if f * gap > 0.3 * d else 0.3 * d
                    x = a["x"] + (off if b["x"] > a["x"] else -off)
                    t = (x - a["x"]) / (b["x"] - a["x"])
                    cnt.append(_count_layers(ink, int(round(x)), ta + t * (tb - ta), inward, d, line_rows))
                best = max(best, int(np.median(cnt)))
                # yarım (kesik) kiriş: noktalı sekizlik + onaltılık gibi gruplarda onaltılığın ikinci kirişi yalnız kendi sapının
                # yanında kısa bir çıkıntıdır (~1 baş genişliği). Aradaki ölçüm noktaları ona ulaşmaz; sapa yakın da ölçülür.
                near = []
                for off_d in (0.5, 0.7, 0.9):          # sapın kendi sütunlarından (≈0,3d) uzak dur
                    off = min(off_d * d, 0.45 * gap)
                    x = a["x"] + (off if b["x"] > a["x"] else -off)
                    t = (x - a["x"]) / (b["x"] - a["x"])
                    near.append(_count_layers(ink, int(round(x)), ta + t * (tb - ta), inward, d, line_rows))
                best = max(best, int(np.median(near)))
            if best >= 1:
                h["beams"] = min(3, best)
                h["dur"] = (0.5 ** h["beams"]) * (1.5 if h.get("dot") else 1.0)


def read_staff_yolo(dets, staff, d, nl, bw, base_staff, nl_beam=None):
    top, bot = float(staff[0]), float(staff[4])
    heads = sorted([x for x in dets if x["cls"] in HEAD_DUR], key=lambda x: _c(x["box"])[0])
    clefs = sorted([x for x in dets if x["cls"] in ("clef_g", "clef_f")], key=lambda x: x["box"][0])
    accs = [x for x in dets if x["cls"] in ACCIDENTALS]
    bars = sorted([x for x in dets if x["cls"] == "barline"], key=lambda x: _c(x["box"])[0])
    first_x = min([_c(h["box"])[0] for h in heads] + [_c(x["box"])[0] for x in dets if x["cls"] in RESTS] + [1e9])
    # 2. anahtar + donanım
    if clefs and clefs[0]["box"][0] < first_x:
        clef = "G" if clefs[0]["cls"] == "clef_g" else "F"; hx0 = clefs[0]["box"][2]
    else:
        clef = base_staff.get("clef", "G"); hx0 = base_staff.get("x0", 0) + 2.5 * d
    def _before_head(a):            # hemen sağında aynı yükseklikte nota başı olan işaret o notanındır, donanımın değil
        ax, ay = a["box"][2], _c(a["box"])[1]
        return any(0 <= _c(h["box"])[0] - ax <= 2.0 * d and abs(_c(h["box"])[1] - ay) <= 0.7 * d for h in heads)
    keyset = [a for a in accs if a["cls"] in ("sharp", "flat") and hx0 - 0.5 * d <= a["box"][0] <= min(first_x - 0.3 * d, hx0 + 6.5 * d)
              and not _before_head(a)]
    ks = sum(1 for a in keyset if a["cls"] == "sharp"); kf = sum(1 for a in keyset if a["cls"] == "flat")
    key = ks if ks >= kf else -kf
    header_end = max([a["box"][2] for a in keyset] + [hx0])
    inmeasure = [a for a in accs if a not in keyset and a["box"][0] > header_end]
    # 5. süre için sap/kiriş geometrisi (YOLO başına bağlanır)
    stems = R.find_stems(nl, staff, d, header_end)
    flags = [x for x in dets if x["cls"] in ("flag_8th", "flag_16th")]
    dots = [x for x in dets if x["cls"] == "aug_dot"]
    hd = []
    for h in heads:
        hx, hy = _c(h["box"])
        st, up = _stem_for(stems, hx, hy, d) if h["cls"] != "notehead_whole" else (None, None)
        hd.append(dict(det=h, x=hx, y=hy, stem=st, up=up))
    # akor: aynı sapa / aynı x'e bağlı başlar tek olay grubu
    groups = []
    for h in hd:
        def same_stem(a, b):
            return a is b or a is None or b is None or abs(a["x"] - b["x"]) <= 0.5 * d
        # aynı x'te ve aynı sapta (ya da sapı bulunamayan) başlar akordur; sap nesnesi farklı bulunsa da konumu aynıysa
        # (ör. üçlü aralıklı noktalı ikilik akor) tek olaydır — aksi halde ölçüye fazladan bir nota süresi ekleniyordu
        g = next((g for g in groups if abs(g[0]["x"] - h["x"]) < 0.7 * d
                  and (same_stem(g[0]["stem"], h["stem"]) or min(abs(q["y"] - h["y"]) for q in g) <= 1.6 * d)), None)
        (g.append(h) if g else groups.append([h]))
    geo = []                                       # rowreader.durations biçiminde baş listesi (yalnız saplı dolu başlar)
    for g in groups:
        # akorun sapı: başın yanında duran (|sap x - baş x| <= 0.8d) en uzun sap. Yakındaki bir ♯'nin dikey çizgisi
        # kısa ve başa uzak olduğundan seçilmez.
        def stem_score(q):
            st_ = q["stem"]
            return -1 if st_ is None or abs(st_["x"] - q["x"]) > 0.8 * d else st_["y2"] - st_["y1"]
        main = max(g, key=stem_score)
        if stem_score(main) < 0: main = g[0]
        for q in g:                                  # akordaki bütün başlar aynı sapı paylaşır
            if q is not main and main["stem"] is not None: q["stem"], q["up"] = main["stem"], main["up"]
        if main["det"]["cls"] == "notehead_filled" and main["stem"] is not None:
            # sap yukarıysa en alttaki, aşağıysa en üstteki baş sapın ucundadır
            st0, up0 = main["stem"], main["up"]          # akordaki diğer başın sapı bulunmamış olabilir: grubun sapı kullanılır
            main = max(g, key=lambda h: h["y"]) if up0 else min(g, key=lambda h: h["y"])
            geo.append(dict(kind="filled", x=main["x"], y=main["y"], conf=main["det"]["conf"], up=up0, stem=st0, _g=g))
    if geo:
        R.durations(nl, geo, d, staff)
        link_lonely_beams(geo, d)
        recount_beams(nl if nl_beam is None else nl_beam, geo, d, staff)
    gdur = {id(x["_g"]): x for x in geo}
    events = []
    for g in groups:
        g_sorted = sorted(g, key=lambda h: h["y"], reverse=True)
        cls = g_sorted[0]["det"]["cls"]
        base = HEAD_DUR[cls]; beams = flags_n = 0; group_id = 0
        gi = gdur.get(id(g))
        x_mean = float(np.mean([h["x"] for h in g]))
        # bayrak: YOLO flag kutusu sapın ucundaysa
        st = g_sorted[0]["stem"]
        fl = None
        if st is not None:
            for f in flags:
                fx0, fy0, fx1, fy1 = f["box"]
                if fx0 - 0.4 * d <= st["x"] <= fx1 + 0.2 * d and fy0 - 0.8 * d <= (st["y1"] if g_sorted[0]["up"] else st["y2"]) <= fy1 + 0.8 * d:
                    if fl is None or f["conf"] > fl["conf"]: fl = f
        if cls == "notehead_filled":
            if fl is not None:
                flags_n = 1 if fl["cls"] == "flag_8th" else 2; base = 0.5 ** flags_n
            elif gi is not None and gi.get("beamed"):
                beams = gi["beams"]; base = 0.5 ** beams; group_id = gi.get("group", 0)
        dot = any(min(abs(_c(o["box"])[1] - h["y"]) for h in g) < 0.9 * d and 0.4 * d <= _c(o["box"])[0] - x_mean <= 2.4 * d for o in dots)
        dur = base * (1.5 if dot else 1.0)
        for k, h in enumerate(g_sorted):
            step = int(round((bot - h["y"]) / (d / 2))); name, midi, acc = R.pitch_of(step, clef, key)
            events.append(dict(type="note", x=float(h["x"]), y=float(bot - step * d / 2), step=step, name=name, midi=midi, acc=acc, dur=dur,
                               hollow=cls != "notehead_filled", stem=None if h["stem"] is None else ("up" if h["up"] else "down"),
                               dot=dot, beams=beams, flags=flags_n, conf=round(float(h["det"]["conf"]), 2), group=group_id,
                               chord=k > 0, src="yolo", box=[round(v, 1) for v in h["det"]["box"]], cls=h["det"]["cls"]))
    for r_ in dets:
        if r_["cls"] in RESTS:
            cx, cy = _c(r_["box"])
            events.append(dict(type="rest", x=float(cx), y=float(cy), dur=RESTS[r_["cls"]], rest=r_["cls"][5:], conf=round(float(r_["conf"]), 2),
                               src="yolo", box=[round(v, 1) for v in r_["box"]], cls=r_["cls"]))
    # 6. ölçü çizgileri: tür (tekrar/çift/bitiş) aynı yerdeki geometri sonucundan
    bkinds = [(e["x"], e["kind"]) for e in base_staff.get("events", []) if e["type"] == "bar"]
    for b in bars:
        cx, _ = _c(b["box"])
        if cx <= header_end: continue
        kind = next((k for x, k in bkinds if abs(x - cx) < 1.2 * d), "bar")
        events.append(dict(type="bar", x=float(cx), kind=kind, conf=round(float(b["conf"]), 2), src="yolo", box=[round(v, 1) for v in b["box"]], cls="barline"))
    events.sort(key=lambda e: e["x"])
    # 4. ölçü içi değiştirme işaretleri
    acc_boxes = [dict(kind=a["cls"], x0=a["box"][0], x1=a["box"][2], y0=a["box"][1], y1=a["box"][3]) for a in inmeasure]
    R.apply_accidentals(events, acc_boxes, d, clef, key)
    # bağ yayları (geometri): YOLO başlarıyla
    try:
        ties = R.find_ties(nl, staff, d, header_end, [dict(x=e["x"], y=e["y"], stem=None) for e in events if e["type"] == "note"])
        for t in ties: t.pop("lab", None)
        R.link_ties(events, ties, d)
    except Exception:
        ties = []
    for e in events:
        for v in base_staff.get("voltas", []):
            if v["x0"] - 0.5 * d <= e["x"] <= v["x1"] + 0.5 * d: e["volta"] = v["n"]
    return dict(clef=clef, key=key, header_end=header_end, events=events,
                accidentals=[dict(a, kind=a["kind"]) for a in acc_boxes],
                ties=[dict(x0=t["x0"], x1=t["x1"], y0=t["y0"], y1=t["y1"]) for t in ties])


def staff_only_removal(bw, staves):
    """Porte çizgilerini YALNIZ çizgi satırlarında siler. Genel çizgi silme (detect.remove_lines) uzun yatay parça
    içeren eğik/kalın kirişleri de şeritlere böler; sap ve kiriş ölçümü bu görüntüde yapılır."""
    nl = bw.copy(); H, W = bw.shape
    for s in staves:
        d = (s[4] - s[0]) / 4; t = max(1, int(round(0.12 * d)))
        for y in s:
            y0, y1 = max(0, int(round(y)) - t), min(H, int(round(y)) + t + 1)
            if y0 >= y1: continue                     # porte çizgisi görüntü sınırının dışında (kırpılmış sayfa)
            y0 = min(y0, H - 1)
            band = bw[y0:y1] > 0
            above = bw[max(0, y0 - 1)] > 0 if y0 > 0 else np.zeros(W, bool)
            below = bw[min(H - 1, y1)] > 0 if y1 < H else np.zeros(W, bool)
            # çizgi pikseli: üstünde ve altında mürekkep yoksa (bir sembolün içinden geçmiyorsa) silinir
            kill = band & ~(above & below)[None, :]
            nl[y0:y1][kill] = 0
    return nl


DOT_MIN = 0.08   # uzatma noktası için alt güven sınırı (yalnız geometrik doğrulamayla birlikte)


def dot_blob_ok(nl, box, d):
    """Kutunun içinde uzatma noktasına benzeyen tek, küçük, yuvarlağa yakın bir mürekkep lekesi var mı?
    Nokta küçük bir semboldür; gerçek görüntülerde YOLO güveni düşük kalabiliyor. Düşük güvenli nokta yalnız bu
    geometrik sınamayı geçerse kabul edilir (sınıfa özgü eşik + doğrulama)."""
    x0, y0, x1, y1 = [int(round(v)) for v in box]; m = int(round(0.25 * d))
    H, W = nl.shape
    roi = (nl[max(0, y0 - m):min(H, y1 + m), max(0, x0 - m):min(W, x1 + m)] > 0).astype(np.uint8)
    if roi.size == 0: return False
    n, lab, stt, _ = cv2.connectedComponentsWithStats(roi, 8)
    for i in range(1, n):
        w, h, a = stt[i, 2], stt[i, 3], stt[i, 4]
        if 0.18 * d <= w <= 0.75 * d and 0.18 * d <= h <= 0.75 * d and a >= 0.55 * w * h and max(w, h) <= 1.6 * min(w, h):
            return True
    return False


def build_result(base, staves, nl, bw, dets, conf):
    """base: kural tabanlı sonuç (yalnız porte geometrisi, sistemler, volta ve tekrar türü için).
    dets: tüm ham YOLO tespitleri; conf eşiğinin altındakiler atılır."""
    nl_beam = staff_only_removal(bw, staves)   # kiriş KATMANI sayımı için: eğik kirişleri parçalamayan çizgi silme
    dmed = float(np.median([np.diff(s_).mean() for s_ in staves]))
    use = [x for x in dets if x["conf"] >= conf
           or (x["cls"] == "aug_dot" and min(conf, DOT_MIN) <= x["conf"] < conf and dot_blob_ok(nl, x["box"], dmed))]
    use = [dict(x, low_conf_verified=True) if x["conf"] < conf else x for x in use]
    per = assign_staff(use, staves)
    rows, st_out, notes = [], [], []
    keys = []
    for si, s in enumerate(staves):
        d = (s[4] - s[0]) / 4
        bs = base["staves"][si] if si < len(base["staves"]) else {}
        r = read_staff_yolo(per[si], s, d, nl, bw, bs, nl_beam)
        keys.append(r["key"])
        for e in r["events"]: e["staff"] = si
        rows.append(r["events"])
        st_out.append(dict(lines=[float(v) for v in s], clef=r["clef"], key=int(r["key"]), events=r["events"],
                           x0=bs.get("x0", 0.0), x1=bs.get("x1", float(nl.shape[1])), voltas=bs.get("voltas", []),
                           accidentals=r["accidentals"], ties=r["ties"], time=bs.get("time")))
    for row in rows:                              # YOLO güveni ölçü bağlamıyla değiştirilmez (conf_raw varsa measure_report dokunmaz)
        for e in row: e.setdefault("conf_raw", e.get("conf", 1.0))
    from . import timesig as TS
    meter = TS.consensus([st_.get("time") for st_ in base.get("staves", [])])
    import functools
    mr = functools.partial(R.measure_report, ds=[(s_[4] - s_[0]) / 4 for s_ in staves])
    beats, meas, bsrc = TS.choose_beats(rows, meter, mr)       # YOLO okumasının ölçüleriyle yeniden denetlenir
    # birlik sus tam ölçü susudur: ölçüde tek başınaysa süresi ölçü süresi kadardır (3/4'te 3 vuruş)
    changed = False
    for row in rows:
        seg = []
        for e in row + [dict(type="bar", x=1e9)]:
            if e["type"] == "bar":
                if len(seg) == 1 and seg[0]["type"] == "rest" and seg[0].get("rest") == "whole" and seg[0]["dur"] != beats:
                    seg[0]["dur"] = float(beats); changed = True
                seg = []
            else: seg.append(e)
    if changed: beats, meas = mr(rows, beats)
    for st in st_out:
        for e in st["events"]:
            if e["type"] == "note":
                notes.append(dict(x=e["x"], y=e["y"], staff=e["staff"], step=int(e["step"]), name=e["name"], midi=int(e["midi"]), acc=int(e["acc"]),
                                  conf=float(e["conf"]), dur=float(e["dur"]), hollow=bool(e["hollow"]), stem=e["stem"], dot=bool(e["dot"])))
    measures = [dict(index=m["index"], staff=m["staff"], total=float(m["total"]), status=m["status"],
                     start_x=None if m.get("start_x") is None else float(m["start_x"]),
                     end_x=None if m.get("end_x") is None else float(m["end_x"])) for m in meas]
    return dict(width=base["width"], height=base["height"], mode="yolo", engine="yolo", staves=st_out, notes=notes,
                beats=float(beats), measures=measures, systems=base.get("systems", [[i] for i in range(len(staves))]),
                meter=meter["text"] if meter and bsrc == "ölçü hanesi" else None, meter_read=meter["text"] if meter else None, beats_source=bsrc,
                symbols=use)
