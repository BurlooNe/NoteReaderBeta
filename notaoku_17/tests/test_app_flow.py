"""Masaüstü arayüzü akışı (ekransız): Göster / Onayla / Sil / Geri al / Nota ekle / perde / katman / kaydet.
Her adımda sayfa üstündeki canlı çizimin de güncellendiği denetlenir. PySide6 yoksa atlanır."""
import os
os.environ.setdefault("OMR_ENGINE", "klasik")   # beklenen inceleme öğeleri kural tabanlı okumaya göre yazıldı
import sys, os, cv2, tempfile
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, ROOT)
try:
    import PySide6  # noqa
except ImportError:
    print("PySide6 yok, atlandı"); sys.exit(0)
from PySide6.QtWidgets import QApplication
app = QApplication([])
from app import theme as T; T.load_fonts(); app.setStyleSheet(T.QSS)
from app.main import MainWindow
from backend import editing as ED
w = MainWindow(); w.resize(1440, 900); w.show()
w.process(cv2.imread(os.path.join(ROOT, 'tests', 'data', 'kolay_degildir.jpg')), auto=False, sync=True, source='kolay.jpg', whole=True)
app.processEvents()
R = w.cur["result"]; ok = True
def chk(c, m):
    global ok
    if not c: ok = False; print("HATA:", m)
w.review.sl.setValue(95); app.processEvents()
n0 = len(w.review.items); sym = [i for i in w.review.items if i["kind"] == "symbol"]
a, b = sym[0], sym[1]
# Göster: seçili, vurgulu (halo) ve inspector açık
w.show_item(a); app.processEvents()
chk(w.view.sel == a["id"] and w.view.halo is not None and w.insp.isVisible(), "Göster vurgusu")
# Onayla: listeden düşmeli, çizim rengi kırmızıdan yeşile, sıradakine geçmeli
w.confirm_id(a["id"], advance=True); app.processEvents()
item, ev = w.view.by_id[a["id"]]
chk(item.pen().color().name().lower() == T.GREEN.lower(), "onaylanan nota yeşile dönmeli: " + item.pen().color().name())
chk(len(w.review.items) == n0 - 1, "liste bir azalmalı")
chk(w.view.sel == b["id"], "sıradaki öğe gösterilmeli")
# Sil: sayfadaki çizimden de kalkmalı, ölçü bozulmalı
bad0 = sum(m["status"] != "ok" for m in R["measures"])
w.delete_id(b["id"], advance=True); app.processEvents()
chk(b["id"] not in w.view.by_id, "silinen sembol çizimden kalkmalı")
chk(sum(m["status"] != "ok" for m in R["measures"]) == bad0 + 1, "silince ölçü değişmeli")
# Geri al: geri gelmeli
w.undo(); app.processEvents()
mid = [e for e in R["staves"][2]["events"] if e["type"]=="note"][3]
w.delete_id(mid["id"]); app.processEvents()
chk(any(i["kind"] == "measure" for i in w.review.items), "tutmayan ölçü listede görünmeli")
chk(any(m["status"] == "short" for m in R["measures"]), "ölçü eksik olmalı")
w.undo(); app.processEvents()
chk(mid["id"] in w.view.by_id, "geri al")
chk(b["id"] in w.view.by_id, "geri alınca çizime dönmeli")
# Nota ekle: aracın tıklama yolu
top, bot, d = ED.staff_geom(R, 2)
w.set_tool("add"); w.view.add_dur = 0.5; w.add_note(2, 300.0, bot - d); app.processEvents()
new = [e for e in R["staves"][2]["events"] if e.get("added")]
chk(new and new[0]["id"] in w.view.by_id and new[0]["name"] == "G4" and new[0]["dur"] == 0.5, "ekleme")
it_, _ = w.view.by_id[new[0]["id"]]; chk(it_.pen().color().name().lower() == T.COBALT.lower(), "eklenen kobalt")
# perde yukarı
w.select(new[0]["id"]); w._edit_sel(ED.move, 1); app.processEvents()
chk(ED.find(R, new[0]["id"])["name"] == "A4", "perde yukarı")
# katman kapatma
w._layer("names", False); app.processEvents()
chk(w.view.layers["names"] is False, "katman")
# çalma yolu (ses aygıtı olmasa da takip zamanlayıcısı çalışmalı)
w.play_current(); app.processEvents(); w._play_tick(); w.stop_play()
# kaydetme
out = tempfile.mkdtemp(); w.out_dir = out; w.save_current(); app.processEvents()
files = os.listdir(out); chk(any(f.endswith('.mid') for f in files), "kaydetme")
print("OK" if ok else "BAŞARISIZ"); sys.exit(0 if ok else 1)
