"""Okunan sonucun elle düzeltilmesi.

Arayüz yalnız bu modülü çağırır; sonuç sözlüğü (detect.analyze_image çıktısı) yerinde değişir,
ardından ölçü denetimi ve düz nota listesi yeniden hesaplanır. Kaydetme / çalma her zaman bu güncel
sonucu kullanır, yani ekranda görülen ile kaydedilen aynıdır.
"""
import copy
from . import rowreader

SOLFEJ = dict(C="Do", D="Re", E="Mi", F="Fa", G="Sol", A="La", B="Si")
DUR_NAMES = {4.0: "birlik", 3.0: "noktalı ikilik", 2.0: "ikilik", 1.5: "noktalı dörtlük", 1.0: "dörtlük",
             0.75: "noktalı sekizlik", 0.5: "sekizlik", 0.25: "onaltılık"}


def solfej(name):
    """'F♯5' -> 'Fa♯5'"""
    return SOLFEJ.get(name[:1], name[:1]) + name[1:] if name else ""


def dur_name(d):
    return DUR_NAMES.get(round(float(d), 3), f"{d:g} vuruş")


def ensure_ids(result):
    """Her olaya kalıcı bir kimlik verir (arayüzdeki çizimle olay arasındaki bağ)."""
    nxt = max([e.get("id", 0) for s in result["staves"] for e in s["events"]] + [0]) + 1
    for si, s in enumerate(result["staves"]):
        for e in s["events"]:
            e["staff"] = si
            if "id" not in e:
                e["id"] = nxt; nxt += 1
    result["_next_id"] = nxt
    return result


def find(result, eid):
    for s in result["staves"]:
        for e in s["events"]:
            if e.get("id") == eid: return e
    return None


def staff_geom(result, si):
    L = result["staves"][si]["lines"]
    return float(L[0]), float(L[4]), (float(L[4]) - float(L[0])) / 4


def staff_at(result, y, margin=4.0):
    """Görüntü y'sine en yakın porte (ek çizgi bölgesi dahil, ±margin aralık) -> indeks ya da None."""
    best = None
    for si in range(len(result["staves"])):
        top, bot, d = staff_geom(result, si)
        if top - margin * d <= y <= bot + margin * d:
            dist = 0 if top <= y <= bot else min(abs(y - top), abs(y - bot))
            if best is None or dist < best[0]: best = (dist, si)
    return None if best is None else best[1]


def snap(result, si, y):
    """y -> (step, y_snapped). step 0 = alt çizgi, her yarım aralık bir adım."""
    top, bot, d = staff_geom(result, si)
    step = int(round((bot - y) / (d / 2)))
    step = max(-8, min(16, step))
    return step, bot - step * d / 2


def _repitch(result, e, step, alt=None):
    st = result["staves"][e["staff"]]
    name, midi, acc = rowreader.pitch_of(step, st.get("clef", "G"), st.get("key", 0))
    if alt is not None:                        # elle verilen ♯ / ♭ / ♮
        midi = midi - acc + alt; acc = alt
        name = name[0] + ("♭" if alt < 0 else "♯" if alt > 0 else "") + name[-1]
    _, bot, d = staff_geom(result, e["staff"])
    e.update(step=step, name=name, midi=midi, acc=acc, y=bot - step * d / 2)


def recompute(result):
    """Ölçü denetimini ve düz nota listesini yeniden üretir."""
    rows = [sorted(s["events"], key=lambda e: e["x"]) for s in result["staves"]]
    for s, r in zip(result["staves"], rows): s["events"] = r
    beats, meas = rowreader.measure_report(rows, result.get("beats"), ds=[(s["lines"][4] - s["lines"][0]) / 4 for s in result["staves"]])
    result["beats"] = float(beats)
    result["measures"] = [dict(index=m["index"], staff=m["staff"], total=float(m["total"]), status=m["status"],
                               start_x=None if m.get("start_x") is None else float(m["start_x"]),
                               end_x=None if m.get("end_x") is None else float(m["end_x"])) for m in meas]
    result["notes"] = [dict(x=e["x"], y=e["y"], staff=e["staff"], step=int(e["step"]), name=e["name"], midi=int(e["midi"]),
                            acc=int(e.get("acc", 0)), conf=float(e["conf"]), dur=float(e["dur"]), hollow=bool(e.get("hollow")),
                            stem=e.get("stem"), dot=bool(e.get("dot")))
                       for s in result["staves"] for e in s["events"] if e["type"] == "note"]
    return result


def set_meter(result, text):
    """Kullanıcının seçtiği ölçü hanesi ("3/4", "6/8") ya da None (otomatik: okunan/tahmin edilen) -> ölçüler yeniden denetlenir."""
    if "auto_beats" not in result:
        result["auto_beats"] = result.get("beats", 4.0); result["auto_meter"] = result.get("meter"); result["auto_source"] = result.get("beats_source", "tahmin")
    if text:
        n, dn = (int(v) for v in text.split("/"))
        result["beats"] = n * 4.0 / dn; result["meter"] = text; result["beats_source"] = "kullanıcı"
    else:
        result["beats"] = result["auto_beats"]; result["meter"] = result["auto_meter"]; result["beats_source"] = result["auto_source"]
    return recompute(result)


# ------------------------------------------------------------------ değişiklikler
class History:
    """Basit geri al / yinele: her değişiklikten önce portelerin olay listeleri saklanır."""
    def __init__(self): self.undo, self.redo = [], []
    def push(self, result):
        self.undo.append(copy.deepcopy([s["events"] for s in result["staves"]])); self.redo.clear()
        del self.undo[:-50]
    def _swap(self, result, src, dst):
        if not src: return False
        dst.append(copy.deepcopy([s["events"] for s in result["staves"]]))
        for s, ev in zip(result["staves"], src.pop()): s["events"] = ev
        recompute(result); return True
    def undo_(self, result): return self._swap(result, self.undo, self.redo)
    def redo_(self, result): return self._swap(result, self.redo, self.undo)


def delete(result, eid):
    for s in result["staves"]:
        for i, e in enumerate(s["events"]):
            if e.get("id") == eid:
                del s["events"][i]; recompute(result); return e
    return None


def confirm(result, eid):
    e = find(result, eid)
    if e is None: return None
    e.setdefault("conf_auto", e.get("conf", 1.0)); e["conf"] = 1.0; e["reviewed"] = True
    recompute(result); return e


def move(result, eid, dstep):
    e = find(result, eid)
    if e is None or e["type"] != "note": return None
    _repitch(result, e, int(e["step"]) + dstep)
    e["edited"] = True; e["conf"] = 1.0; e["reviewed"] = True
    recompute(result); return e


def set_accidental(result, eid, alt):
    """alt: +1 ♯, -1 ♭, 0 ♮, None: anahtar donanımına dön."""
    e = find(result, eid)
    if e is None or e["type"] != "note": return None
    _repitch(result, e, int(e["step"]), alt)
    e["edited"] = True; e["conf"] = 1.0; e["reviewed"] = True
    recompute(result); return e


def set_duration(result, eid, dur):
    e = find(result, eid)
    if e is None or e["type"] == "bar": return None
    e["dur"] = float(dur); e["dot"] = float(dur) in (3.0, 1.5, 0.75)
    e["hollow"] = float(dur) >= 2.0 if e["type"] == "note" else e.get("hollow")
    e["edited"] = True; e["conf"] = 1.0; e["reviewed"] = True
    recompute(result); return e


def add_note(result, si, x, y, dur=1.0):
    step, ys = snap(result, si, y)
    e = dict(type="note", x=float(x), y=ys, staff=si, dur=float(dur), hollow=float(dur) >= 2.0, stem=None,
             dot=float(dur) in (3.0, 1.5, 0.75), beams=0, flags=0, conf=1.0, reviewed=True, added=True,
             id=result.get("_next_id", 1))
    result["_next_id"] = e["id"] + 1
    _repitch(result, e, step)
    result["staves"][si]["events"].append(e)
    recompute(result); return e


def add_rest(result, si, x, dur=1.0):
    top, bot, d = staff_geom(result, si)
    e = dict(type="rest", x=float(x), y=(top + bot) / 2, staff=si, dur=float(dur), rest="elle", conf=1.0, reviewed=True,
             added=True, id=result.get("_next_id", 1))
    result["_next_id"] = e["id"] + 1
    result["staves"][si]["events"].append(e)
    recompute(result); return e


# ------------------------------------------------------------------ inceleme listesi
def measure_of(result, e):
    for m in result.get("measures", []):
        if m["staff"] != e["staff"]: continue
        x0 = m["start_x"] if m["start_x"] is not None else -1e9
        x1 = m["end_x"] if m.get("end_x") is not None else 1e9
        if x0 - 1 <= e["x"] <= x1 + 1: return m
    return None


def review_items(result, threshold=0.6):
    """Kullanıcının bakması gerekenler: eşiğin altındaki semboller ve vuruşu tutmayan ölçüler. Önem sırasına göre."""
    out = []
    for s in result["staves"]:
        for e in s["events"]:
            if e["type"] in ("note", "rest") and e.get("conf", 1) < threshold and not e.get("reviewed"):
                m = measure_of(result, e)
                out.append(dict(kind="symbol", id=e["id"], conf=float(e["conf"]), event=e, measure=m["index"] if m else None))
    out.sort(key=lambda r: r["conf"])
    for m in result.get("measures", []):
        if m["status"] not in ("ok", "pickup"):
            out.append(dict(kind="measure", measure=m["index"], staff=m["staff"], status=m["status"], total=m["total"],
                            beats=result.get("beats", 4.0), x=m.get("start_x") or 0.0, x1=m.get("end_x")))
    return out
