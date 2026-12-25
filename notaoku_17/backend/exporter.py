"""Dışa aktarma: MIDI (el başına ayrı iz, seçili GM enstrümanı), WAV (SoundFont ile gerçek enstrüman sesi), işaretli PNG, JSON rapor."""
import json, struct, wave
import numpy as np
import cv2
from .playback import sequence, total_beats, sounding


def _vlq(v):
    b = [v & 127]; v >>= 7
    while v: b.insert(0, (v & 127) | 128); v >>= 7
    return bytes(b)


def write_midi(result, path, bpm=100, instrument="piyano"):
    """MIDI: el başına ayrı iz ve kanal; her kanalın başına seçili enstrümanın General MIDI program numarası yazılır.
    Sınır: MIDI ses içermez; dosyayı açan program kendi ses bankasıyla çalar (aynı GM enstrümanı, farklı tını olabilir)."""
    from .sound import PROGRAM
    program = PROGRAM.get(instrument, instrument if isinstance(instrument, int) else 0)
    T = 480
    seq = sequence(result)
    tracks = []
    mpq = int(6e7 / bpm)
    tracks.append(b"\x00\xff\x51\x03" + mpq.to_bytes(3, "big") + b"\x00\xff\x2f\x00")
    for ch, hand in enumerate(("R", "L")):
        ev = []
        for g in seq:
            if g["hand"] != hand: continue
            t, d = int(round(g["s"] * T)), int(round(sounding(g) * T))
            for m in g["midis"]: ev += [(t, 1, m), (t + d, 0, m)]
        if not ev: continue
        ev.sort(key=lambda e: (e[0], e[1])); data = bytes([0, 0xC0 | ch, program]); last = 0
        for t, on, m in ev:
            data += _vlq(t - last) + bytes([(0x90 if on else 0x80) | ch, m, 90 if on else 0]); last = t
        tracks.append(data + b"\x00\xff\x2f\x00")
    out = b"MThd" + struct.pack(">IHHH", 6, 1, len(tracks), T)
    for tr in tracks: out += b"MTrk" + struct.pack(">I", len(tr)) + tr
    open(path, "wb").write(out)
    return len(seq)


def write_wav(result, path, bpm=100, instrument="piyano", seq=None):
    """WAV: seçili enstrümanın gerçek örneklenmiş sesiyle (backend/sound.py). Uygulama içi çalma da bu fonksiyonu kullanır.
    -> süre (sn, son notanın bitişi; dosyada ayrıca ~1,5 sn sönüm kuyruğu vardır)."""
    from .sound import render, write_wav as _ww
    seq = sequence(result) if seq is None else seq
    buf, sr = render(seq, bpm, instrument)
    _ww(buf, sr, path)
    return total_beats(seq) * 60.0 / bpm


def annotate(img, result, path=None):
    """Tespitleri görüntü üzerine çizer. Çizimler ince ve yarı saydamdır; notanın kendisi kutunun altında görünür kalır.
    yeşil halka: nota, turuncu: emin değil, mor: sus, mavi: ♯/♭/♮ işareti, kırmızı çizgi: ölçü,
    altta koyu sarı parantez: aynı kirişe bağlı nota grubu, pembe yay: bağ (iki nota tek ses olarak çalınır)."""
    from .detect import align_to_result
    vis = align_to_result(img, result).copy()
    layer = vis.copy()
    labels = []
    for s in result["staves"]:
        L = s["lines"]
        for e in s["events"]:
            x = int(e["x"])
            if e["type"] == "note":
                c = (43, 130, 217) if e["conf"] < .6 else (91, 154, 46)
                cv2.circle(layer, (x, int(e["y"])), 10, c, 1, cv2.LINE_AA)
                ty = int(L[0]) - 10 - (8 if e.get("chord") else 0) if e["y"] < L[0] + 3 * (L[4] - L[0]) / 4 else int(L[4]) + 22
                labels.append((e["name"], (x - 8, int(min(max(ty, 10), 10 ** 6)))))
            elif e["type"] == "rest":
                cv2.rectangle(layer, (x - 9, int(e["y"]) - 15), (x + 9, int(e["y"]) + 15), (214, 59, 162), 1, cv2.LINE_AA)
                labels.append(("sus", (x - 10, int(L[4]) + 22)))
            else:
                cv2.line(layer, (x, int(L[0]) - 6), (x, int(L[4]) + 6), (59, 69, 214), 1, cv2.LINE_AA)
        for a in s.get("accidentals", []):
            cv2.rectangle(layer, (int(a["x0"]) - 2, int(a["y0"]) - 2), (int(a["x1"]) + 2, int(a["y1"]) + 2), (200, 140, 30), 1, cv2.LINE_AA)
        # kiriş grupları: aynı kirişe bağlı notalar portenin altında tek bir köşeli parantezle gösterilir
        notes = [e for e in s["events"] if e["type"] == "note" and not e.get("chord")]
        gy = int(L[4]) + 8
        for g in sorted({e.get("group", 0) for e in notes} - {0}):
            xs = [int(e["x"]) for e in notes if e.get("group") == g]
            if len(xs) < 2: continue
            cv2.line(layer, (min(xs), gy), (max(xs), gy), (160, 120, 0), 2, cv2.LINE_AA)
            for x in xs: cv2.line(layer, (x, gy - 4), (x, gy), (160, 120, 0), 1, cv2.LINE_AA)
        # bağ (tie): birleşen iki nota arasına pembe yay; legato yayı: kesikli
        notes.sort(key=lambda e: e["x"])
        for i, e in enumerate(notes):
            if not (e.get("tie") or e.get("slur_start")): continue
            nxt = next((n for n in notes[i + 1:] if (n.get("tied") if e.get("tie") else n.get("slur_end"))), None)
            if nxt is None: continue
            cx, cy = (int(e["x"]) + int(nxt["x"])) // 2, int(min(e["y"], nxt["y"])) - 12
            ax = max(4, (int(nxt["x"]) - int(e["x"])) // 2)
            col = (180, 60, 220) if e.get("tie") else (120, 120, 120)
            cv2.ellipse(layer, (cx, cy + 6), (ax, 6), 0, 180, 360, col, 2, cv2.LINE_AA)
    # vuruş toplamı tutmayan (ya da boş kalan) ölçü: portenin üstünde turuncu şerit
    for m in result.get("measures", []):
        if m.get("status") in ("ok", "pickup") or m["staff"] >= len(result["staves"]): continue
        L = result["staves"][m["staff"]]["lines"]
        x0 = int(m.get("start_x") or result["staves"][m["staff"]].get("x0", 0)); x1 = int(m.get("end_x") or result["width"] - 5)
        cv2.rectangle(layer, (x0 + 2, int(L[0]) - 26), (x1 - 2, int(L[0]) - 22), (0, 140, 255), -1)
    # YOLO motoru kullanıldıysa: her tespit kutusu, sınıf adı ve güven değeri
    for det in (result.get("symbols") or []) if result.get("engine") == "yolo" else []:
        x0, y0, x1, y1 = [int(round(v)) for v in det["box"]]
        cv2.rectangle(layer, (x0, y0), (x1, y1), (160, 110, 20), 1, cv2.LINE_AA)
        labels.append((f"{det['cls'].replace('notehead_', '').replace('rest_', 'sus_')} {det['conf']:.2f}", (x0, max(9, y0 - 2)), 0.28))
    vis = cv2.addWeighted(layer, 0.7, vis, 0.3, 0)
    for lab in labels:   # OpenCV ♯/♭ çizemez
        t, p = lab[0], lab[1]; sc = lab[2] if len(lab) > 2 else 0.38
        cv2.putText(vis, t.replace("♯", "#").replace("♭", "b"), p, 0, sc, (0, 0, 200) if len(lab) == 2 else (140, 90, 10), 1, cv2.LINE_AA)
    if path: cv2.imwrite(path, vis)
    return vis


def summary(result):
    notes = [e for s in result["staves"] for e in s["events"] if e["type"] == "note"]
    rests = [e for s in result["staves"] for e in s["events"] if e["type"] == "rest"]
    bars = [e for s in result["staves"] for e in s["events"] if e["type"] == "bar"]
    ms = result.get("measures", [])
    return dict(staves=len(result["staves"]), systems=len(result.get("systems", [])), notes=len(notes), rests=len(rests), bars=len(bars),
                uncertain=sum(1 for n in notes if n["conf"] < .6), measures=len(ms), measures_ok=sum(1 for m in ms if m["status"] in ("ok", "pickup")),
                beats=result.get("beats", 4.0), mode=result.get("mode", "klasik"), engine=result.get("engine", "klasik"),
                yolo_state=result.get("yolo", {}).get("state"), yolo_conf=result.get("yolo", {}).get("conf"),
                yolo_counts=result.get("yolo", {}).get("counts"))


def save_piece(img, result, folder, name, formats=("mid", "wav", "png", "json"), bpm=100, instrument="piyano"):
    import os
    os.makedirs(folder, exist_ok=True); files = []
    base = os.path.join(folder, name)
    if "mid" in formats: write_midi(result, base + ".mid", bpm, instrument); files.append(base + ".mid")
    if "wav" in formats: write_wav(result, base + ".wav", bpm, instrument); files.append(base + ".wav")
    if "png" in formats: annotate(img, result, base + "_algilanan.png"); files.append(base + "_algilanan.png")
    if "json" in formats:
        from .sound import LABEL, PROGRAM, status
        light = dict(summary=summary(result), meter=dict(meter=result.get("meter"), beats=result.get("beats"), source=result.get("beats_source", "tahmin"),
                     read_from_page=result.get("meter_read")), audio=dict(instrument=instrument, instrument_name=LABEL.get(instrument, instrument),
                     gm_program=PROGRAM.get(instrument, 0), bpm=bpm, engine=status()["engine"]), yolo={k: v for k, v in (result.get("yolo") or {}).items()}, staves=[dict(clef=s["clef"], key=s["key"], events=s["events"]) for s in result["staves"]], systems=result.get("systems"))
        json.dump(light, open(base + ".json", "w"), ensure_ascii=False, indent=1); files.append(base + ".json")
    return files
