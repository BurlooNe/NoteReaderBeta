"""Çalma sırası: sistemdeki portelar aynı anda çalar; tekrar (:||) ve volta (1./2.) açılır.
Arayüzdeki JavaScript sequence() ile aynı mantık (Python'da, dışa aktarma için)."""


def hand_of(systems, si):
    for g in systems:
        if si in g: return "L" if len(g) > 1 and g.index(si) > 0 else "R"
    return "R"


def sequence(result, hands=("R", "L")):
    """-> [dict(s=başlangıç vuruşu, dur, midis=[...], staff, hand)] ; vuruş = çeyrek nota."""
    staves = result["staves"]
    systems = result.get("systems") or [[i] for i in range(len(staves))]
    E, base = [], 0.0
    for g in systems:
        length = 0.0
        for gi, si in enumerate(g):
            d = (staves[si]["lines"][4] - staves[si]["lines"][0]) / 4
            tol = 0.5 * d; hand = hand_of(systems, si); play = hand in hands
            t = 0.0; last = None
            for e in sorted(staves[si]["events"], key=lambda e: e["x"]):
                if e["type"] == "bar":
                    if gi == 0: E.append(dict(bar=e["kind"], t=base + t))
                    last = None
                elif e["type"] == "rest":
                    E.append(dict(dur=e["dur"], midis=[], t=base + t, staff=si, hand=hand, volta=e.get("volta", 0))); t += e["dur"]; last = None
                else:
                    if last is not None and abs(last["x"] - e["x"]) < tol:
                        if play: last["midis"].append(e["midi"])
                    else:
                        ev = dict(dur=e["dur"], midis=[e["midi"]] if play else [], x=e["x"], t=base + t, staff=si, hand=hand, volta=e.get("volta", 0),
                                  tie=bool(e.get("tie")), legato=bool(e.get("group")) or bool(e.get("slur_start")) or bool(e.get("tie")))
                        E.append(ev); last = ev; t += e["dur"]
            length = max(length, t)
        base += length
    E.sort(key=lambda e: (e["t"], 0 if "bar" in e else 1))
    out, i, rs, skipV, reI, shift, skipT, vis = [], 0, 0, False, -1, 0.0, None, set()
    while i < len(E):
        e = E[i]
        if i > reI: skipV = False
        if "bar" in e:
            k = e["bar"]
            if k in ("repeat_start", "repeat_both"): rs = i + 1
            if k in ("repeat_end", "repeat_both") and i not in vis:
                vis.add(i); reI = i; skipV = True
                shift += e["t"] - (E[rs]["t"] if rs < len(E) else e["t"]); i = rs; skipT = None; continue
            i += 1; continue
        if skipV and e.get("volta") == 1:
            if skipT is None: skipT = e["t"]
            i += 1; continue
        if skipT is not None: shift -= e["t"] - skipT; skipT = None
        o = dict(e); o["s"] = e["t"] + shift; out.append(o); i += 1
    return merge_ties(out)


def merge_ties(seq):
    """Bağlı (tie) notalar tek nota olarak çalınır: ilk notanın süresi, aynı perdeden hemen sonra gelen notanın süresi kadar uzar
    ve ikinci nota yeniden vurulmaz. Kirişli / legato notalar arasında boşluk bırakılmaz (bkz. exporter)."""
    seq = sorted(seq, key=lambda e: e["s"])
    drop = set()
    for i, e in enumerate(seq):
        if i in drop or not e.get("tie") or not e.get("midis"): continue
        cur = e
        j = i + 1
        while j < len(seq):
            n = seq[j]
            if j in drop or n.get("hand") != cur.get("hand") or n.get("staff") != cur.get("staff"): j += 1; continue
            if n["s"] > cur["s"] + cur["dur"] + 1e-3: break
            if abs(n["s"] - (cur["s"] + cur["dur"])) < 1e-3 and set(n["midis"]) & set(cur["midis"]):
                cur["dur"] += n["dur"]; drop.add(j)
                if not n.get("tie"): break
                j += 1; continue
            j += 1
    return [e for k, e in enumerate(seq) if k not in drop]


def total_beats(seq):
    return max((e["s"] + e["dur"] for e in seq), default=0.0)


def sounding(g):
    """Notanın duyulan süresi (vuruş). Kirişli/bağlı/legato notalar tam süre, diğerleri %92 (notalar arasında kısa nefes).
    MIDI ve WAV aynı değeri kullanır."""
    return g["dur"] * (1.0 if g.get("legato") else 0.92)


class Timeline:
    """Çalma sırasının tek zaman kaynağı. WAV bu sıradan üretilir (sound.render, başta sessizlik yok), görüntüdeki
    vurgulama da aynı sıradan, ses oynatıcısının KONUMUNA (ms) göre seçilir. Böylece tempo, tekrar, volta, bağ, sus ve
    aynı anda çalan porteler ses ve görüntüde aynı biçimde ele alınır.

    entries: [(başlangıç vuruşu, bitiş vuruşu, [görüntüdeki olay kimlikleri])]"""

    def __init__(self, result, bpm, seq=None):
        self.bpm = float(bpm); self.seq = seq if seq is not None else sequence(result)
        idx = {}
        for si, s in enumerate(result["staves"]):
            for e in s["events"]:
                if e["type"] in ("note", "rest") and "id" in e:
                    idx.setdefault((si, round(e["x"])), []).append(e["id"])
        self.entries = []
        for q in self.seq:
            # sus olaylarında x yoktur: görüntüde vurgulanmaz, zaman çizelgesinde sessiz aralık olarak yer tutar
            ids = idx.get((q["staff"], round(q["x"])), []) if "x" in q else []
            self.entries.append((q["s"], q["s"] + q["dur"], ids))
        self.beats = total_beats(self.seq)
        self.seconds = self.beats * 60.0 / self.bpm

    def beat_at(self, ms):
        return ms / 1000.0 * self.bpm / 60.0

    def ms_at(self, beat):
        return beat * 60000.0 / self.bpm

    def active(self, ms):
        b = self.beat_at(ms)
        return [i for a, e, ids in self.entries if a <= b < e for i in ids]

    def first_beat_of(self, ids):
        """Verilen olaylardan birinin ilk çalındığı vuruş (ölçüye git / buradan çal için)."""
        ids = set(ids)
        return min((a for a, e, ii in self.entries if ids & set(ii)), default=None)
