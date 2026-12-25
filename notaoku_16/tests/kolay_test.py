"""Kolay Değildir sayfası: 9 satırın hepsi (solfej), 48 ölçünün hepsi (vuruş), 1-2-4. satır oktavlı, kiriş grupları ve bağlar: diyez/bemol işaretleri, bütün nota, kirişli/bayraklı ritimler.
Beklenen perde ve süreler elle görüntüden okunmuştur."""
import os
os.environ.setdefault("OMR_ENGINE", "klasik")   # bu test kural tabanlı motorun regresyon testidir; YOLO motoru tools/evaluate.py ile ölçülür
import os, sys, cv2
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from backend.detect import analyze_image

ROW1 = "D5 E5 E5 E5 | D5 D5 D5 C♯5 B4 | D5 C♯5 D5 C♯5 | B4 | D5 E5 E5 E5 | D5 D5 C♯5 D5 C♯5 B4"
ROW2 = "D5 C♯5 D5 C♯5 | B4 | F♯4 G4 A4 A4 | A4 A4 B♭4 A4 G4 | A4 A4 B♭4 A4 | G4 F♯4 G4 A4 F♯4 E4"
ROW4 = "F♯4 F♯4 G4 F♯4 G4 | E4 | F♯4 G4 F♯4 G4 | F♯4 G4 F♯4 G4 | F♯4 F♯4 G4 F♯4 E4 | E4"

def names(staff):
    out, cur = [], []
    for e in staff["events"]:
        if e["type"] == "bar":
            out.append(" ".join(cur)); cur = []
        elif e["type"] == "note": cur.append(e["name"])
    out.append(" ".join(cur))
    return " | ".join(m for m in out if m)

img = cv2.imread(os.path.join(os.path.dirname(__file__), "data", "kolay_degildir.jpg"))
r = analyze_image(img, use_yolo=False)
ok = True
# 9 satırın hepsi: notaların üstündeki solfej yazısıyla aynı olmalı (oktav olmadan)
SOLFEJ = [
 "Re Mi Mi Mi | Re Re Re Do# Si | Re Do# Re Do# | Si | Re Mi Mi Mi | Re Re Do# Re Do# Si",
 "Re Do# Re Do# | Si | Fa# Sol La La | La La Sib La Sol | La La Sib La | Sol Fa# Sol La Fa# Mi",
 "Sol Sol Sol Fa# | Sol Sol La Sol Fa# | Sol Sol Sol Fa# Mi | Mi | Sol Sol Sol Fa# | Sol Sol La Sol Fa#",
 "Fa# Fa# Sol Fa# Sol | Mi | Fa# Sol Fa# Sol | Fa# Sol Fa# Sol | Fa# Fa# Sol Fa# Mi | Mi",
 "Fa# Sol Sol Fa# | Sol Sol La Sol Fa# Sol | Fa# Fa# Sol Fa# | Mi | Re Mi Mi Mi | Re Do# Re Do# Si",
 "Si Re Do# Re Do# Si | Si Si Si | Fa# Sol La La | La La Sib La Sol | La La Sib La Sol Fa#",
 "Sol Fa# Sol La Fa# Sol Fa# | Mi Fa# Sol Sol Sol | Sol La Fa# Sol Fa# Mi | Sol Fa# Sol Fa# Mi | Mi Mi Mi",
 "Fa# Sol Fa# Sol | Fa# Sol Fa# Sol | Fa# Fa# Sol Fa# Mi | Mi | Fa# Sol Sol Fa# | Sol Sol La Sol Fa# Sol",
 "Fa# Fa# Sol Fa# | Mi"]
TR = dict(C="Do", D="Re", E="Mi", F="Fa", G="Sol", A="La", B="Si")
def solfej(staff):
    out, cur = [], []
    for e in staff["events"]:
        if e["type"] == "bar": out.append(" ".join(cur)); cur = []
        elif e["type"] == "note": cur.append(TR[e["name"][0]] + ("#" if "♯" in e["name"] else "b" if "♭" in e["name"] else ""))
    out.append(" ".join(cur))
    return " | ".join(m for m in out if m)

for i, exp in ((0, ROW1), (1, ROW2), (3, ROW4)):
    got = names(r["staves"][i]); good = got == exp; ok &= good
    print("satır", i + 1, "OK" if good else "HATA\n  beklenen: %s\n  bulunan : %s" % (exp, got))
for i, exp in enumerate(SOLFEJ):
    got = solfej(r["staves"][i]); good = got == exp; ok &= good
    if not good: print("satır", i + 1, "solfej HATA\n  beklenen: %s\n  bulunan : %s" % (exp, got))
print("solfej: 9 satır kontrol edildi")
for m in r["measures"]:
    if m["status"] != "ok":
        ok = False; print("ölçü hatası", m)
# yapı: kiriş grubu ve bağlar
r4 = [e for e in r["staves"][3]["events"] if e["type"] == "note"]
g = [e.get("group", 0) for e in r4[2:4]]
if not (g[0] and g[0] == g[1]): ok = False; print("kiriş grubu HATA (19. ölçü Sol-Fa#)", g)
ties = [(i, e["name"]) for i, s_ in enumerate(r["staves"]) for e in s_["events"] if e.get("tie")]
if (5, "B4") not in ties or (6, "E4") not in ties: ok = False; print("bağ HATA", ties)
from backend.playback import sequence
long_b4 = [q for q in sequence(r) if q["midis"] == [71] and abs(q["dur"] - 3.5) < 1e-6]
if not long_b4: ok = False; print("bağlı Si (0.5+3) tek nota olarak çalınmıyor")
print("kabul" if ok else "BAŞARISIZ")
sys.exit(0 if ok else 1)
