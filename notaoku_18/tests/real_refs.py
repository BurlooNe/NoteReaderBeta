"""Gerçek görseller için elle yazılmış referanslar (YALNIZ değerlendirme; eğitimde kullanılmaz).

Kaynak/lisans: tests/data/README.md. Bu görseller kural tabanlı motor geliştirilirken de kullanıldı; bu yüzden
kural tabanlı motorun bu görsellerdeki başarısı iyimserdir (geliştirme kümesi). YOLO bu görselleri hiç görmedi.

ali_baba.jpeg       : nota nota perde (MIDI) + süre        -> sayfadaki yazımdan elle
kolay_degildir.jpg  : 9 satırın solfeji (perde sınıfı, oktavsız) -> sayfada notaların üstüne basılı solfejden
piyano_duman.jpeg   : referans YOK -> yalnız ölçü denetimi (vuruşu tutan ölçü oranı) raporlanır
"""
import numpy as np

LET = dict(C=0, D=2, E=4, F=5, G=7, A=9, B=11)
SOL = dict(Do="C", Re="D", Mi="E", Fa="F", Sol="G", La="A", Si="B")


def _midi(name):
    acc = 1 if "♯" in name else -1 if "♭" in name else 0
    return 12 * (int(name[-1]) + 1) + LET[name[0]] + acc


ALI = ("C4:0.5 F4:1 F4:1 F4:1 A4:1 G4:0.5 F4:0.5 E4:0.5 F4:0.5 G4:2 G4:1 G4:1 G4:1 B♭4:1 A4:0.5 G4:0.5 F4:0.5 G4:0.5 A4:2 "
       "C5:2 C5:2 D5:0.5 C5:0.5 B♭4:0.5 A4:0.5 B♭4:2 B♭4:0.5 A4:0.5 G4:0.5 F4:0.5 G4:1 C5:1 A4:1 G4:1 F4:1 R0.5 C4:0.5 A4:1 G4:1 F4:1 R1")

KOLAY = [
    "Re Mi Mi Mi | Re Re Re Do# Si | Re Do# Re Do# | Si | Re Mi Mi Mi | Re Re Do# Re Do# Si",
    "Re Do# Re Do# | Si | Fa# Sol La La | La La Sib La Sol | La La Sib La | Sol Fa# Sol La Fa# Mi",
    "Sol Sol Sol Fa# | Sol Sol La Sol Fa# | Sol Sol Sol Fa# Mi | Mi | Sol Sol Sol Fa# | Sol Sol La Sol Fa#",
    "Fa# Fa# Sol Fa# Sol | Mi | Fa# Sol Fa# Sol | Fa# Sol Fa# Sol | Fa# Fa# Sol Fa# Mi | Mi",
    "Fa# Sol Sol Fa# | Sol Sol La Sol Fa# Sol | Fa# Fa# Sol Fa# | Mi | Re Mi Mi Mi | Re Do# Re Do# Si",
    "Si Re Do# Re Do# Si | Si Si Si | Fa# Sol La La | La La Sib La Sol | La La Sib La Sol Fa#",
    "Sol Fa# Sol La Fa# Sol Fa# | Mi Fa# Sol Sol Sol | Sol La Fa# Sol Fa# Mi | Sol Fa# Sol Fa# Mi | Mi Mi Mi",
    "Fa# Sol Fa# Sol | Fa# Sol Fa# Sol | Fa# Fa# Sol Fa# Mi | Mi | Fa# Sol Sol Fa# | Sol Sol La Sol Fa# Sol",
    "Fa# Fa# Sol Fa# | Mi"]


def _align_pairs(a, b):
    n, m = len(a), len(b); D = np.zeros((n + 1, m + 1), np.int32); D[:, 0] = range(n + 1); D[0, :] = range(m + 1)
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            D[i, j] = min(D[i - 1, j] + 1, D[i, j - 1] + 1, D[i - 1, j - 1] + (0 if a[i - 1][0] == b[j - 1][0] else 1))
    i, j, P = n, m, []
    while i and j:
        if a[i - 1][0] == b[j - 1][0] and D[i, j] == D[i - 1, j - 1]: P.append((i - 1, j - 1)); i -= 1; j -= 1
        elif D[i, j] == D[i - 1, j - 1] + 1: i -= 1; j -= 1
        elif D[i, j] == D[i - 1, j] + 1: i -= 1
        else: j -= 1
    return P


def _olcu(res):
    ms = res.get("measures", []); return round(sum(m["status"] in ("ok", "pickup") for m in ms) / max(1, len(ms)), 4)


def score_ali(res):
    ref = [(("R",), float(t[1:])) if t.startswith("R") else ((_midi(t.split(":")[0]),), float(t.split(":")[1])) for t in ALI.split()]
    got = [(("R",), e["dur"]) if e["type"] == "rest" else ((int(e["midi"]),), e["dur"]) for s in res["staves"] for e in s["events"] if e["type"] in ("note", "rest")]
    P = _align_pairs(got, ref)
    nn = [p for p in P if ref[p[1]][0] != ("R",)]
    rn = sum(1 for r in ref if r[0] != ("R",)); gn = sum(1 for g in got if g[0] != ("R",))
    return dict(referans="nota+süre", nota_recall=round(len(nn) / rn, 4), nota_precision=round(len(nn) / max(1, gn), 4),
                sure_dogru=round(sum(abs(got[i][1] - ref[j][1]) < 1e-6 for i, j in nn) / max(1, len(nn)), 4), olcu_tamam=_olcu(res))


def score_kolay(res):
    ref = []
    for row in KOLAY:
        for t in row.replace("|", " ").split():
            ref.append(((SOL[t.rstrip("#b")] + ("♯" if t.endswith("#") else "♭" if t.endswith("b") and t != "Sib" or t == "Sib" else "")),))
    got = []
    for s in res["staves"]:
        for e in s["events"]:
            if e["type"] == "note": got.append((e["name"][:-1],))
    P = _align_pairs(got, ref)
    return dict(referans="solfej (oktavsız perde)", nota_recall=round(len(P) / len(ref), 4), nota_precision=round(len(P) / max(1, len(got)), 4),
                sure_dogru=None, olcu_tamam=_olcu(res))


def score_piano(res):
    return dict(referans="yok (yalnız ölçü denetimi)", nota_recall=None, nota_precision=None, sure_dogru=None, olcu_tamam=_olcu(res))


REFS = {"ali_baba.jpeg": dict(score=score_ali), "kolay_degildir.jpg": dict(score=score_kolay), "piyano_duman.jpeg": dict(score=score_piano)}
