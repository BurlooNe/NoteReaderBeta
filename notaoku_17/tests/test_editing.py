"""Elle düzeltme API'si: sil / onayla / perde taşı / ekle / geri al; ölçü denetimi her adımda güncellenmeli."""
import os, sys, cv2
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from backend.detect import analyze_image
from backend import editing as ED

r = ED.ensure_ids(analyze_image(cv2.imread(os.path.join(os.path.dirname(__file__), "data", "kolay_degildir.jpg")), use_yolo=False))
H = ED.History(); ok = True
ok_before = sum(m["status"] == "ok" for m in r["measures"])
first = next(e for e in r["staves"][0]["events"] if e["type"] == "note")
H.push(r); ED.delete(r, first["id"])
if sum(m["status"] == "ok" for m in r["measures"]) != ok_before - 1: ok = False; print("silince ölçü bozulmalıydı")
H.undo_(r)
if sum(m["status"] == "ok" for m in r["measures"]) != ok_before: ok = False; print("geri alma ölçüyü düzeltmedi")
e = next(e for e in r["staves"][0]["events"] if e["type"] == "note")
H.push(r); ED.move(r, e["id"], +1)
if ED.find(r, e["id"])["name"] != "E5": ok = False; print("perde taşıma", ED.find(r, e["id"])["name"])
H.undo_(r)
top, bot, d = ED.staff_geom(r, 2)
n = ED.add_note(r, 2, 900.0, bot, 4.0)
if n["name"] != "E4" or ED.find(r, n["id"]) is None: ok = False; print("ekleme", n["name"])
ED.set_accidental(r, n["id"], +1)
if ED.find(r, n["id"])["name"] != "E♯4": ok = False; print("işaret", ED.find(r, n["id"])["name"])
print("inceleme öğesi:", len(ED.review_items(r)), "| örnek solfej:", ED.solfej("F♯5"), ED.dur_name(1.5))
print("OK" if ok else "BAŞARISIZ"); sys.exit(0 if ok else 1)
