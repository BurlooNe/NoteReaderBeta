"""results/ altındaki ölçüm dosyalarından rapor tablolarını (Markdown) üretir. Sayılar elle yazılmaz.
Kullanım:  python -m tools.report_tables > docs/SONUC_TABLOLARI.md"""
import csv, json, os, sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
R = os.path.join(ROOT, "results")
COND = ["temiz", "jpeg", "bulanik", "gurultu", "dusuk_coz", "egik"]


def rows(name, base=R):
    p = os.path.join(base, name)
    return list(csv.DictReader(open(p))) if os.path.exists(p) else []


def pct(v):
    return "–" if v in (None, "", "None") else f"{100 * float(v):.1f}"


def main():
    out = []
    s = json.load(open(os.path.join(R, "summary.json")))
    tr = rows("results.csv", os.path.join(ROOT, "runs", "omr"))
    if tr:
        k = {c.strip(): c for c in tr[0]}
        out += ["## Eğitim (runs/omr/results.csv)", "", "| epoch | süre (dk, toplam) | box loss | cls loss | val P | val R | val mAP50 | val mAP50-95 |", "|---|---|---|---|---|---|---|---|"]
        for r in tr:
            g = lambda n: float(r[k[n]])
            out.append(f"| {int(g('epoch'))} | {g('time') / 60:.1f} | {g('train/box_loss'):.3f} | {g('train/cls_loss'):.3f} | {g('metrics/precision(B)'):.3f} | "
                       f"{g('metrics/recall(B)'):.3f} | {g('metrics/mAP50(B)'):.3f} | {g('metrics/mAP50-95(B)'):.3f} |")
        out.append("")
    out += ["## Tespit: koşullara göre mAP (bağımsız sentetik test, 30 sayfa × 6 koşul)", "", "| koşul | mAP50 | mAP50-95 |", "|---|---|---|"]
    for c in COND + ["HEPSI"]:
        m = s["map"][c]; out.append(f"| {c} | {m['mAP50']:.3f} | {m['mAP50_95']:.3f} |")
    out += ["", "## Tespit: sınıf bazında AP (tüm koşullar)", "", "| sınıf | referans | AP50 | AP50-95 |", "|---|---|---|---|"]
    for r in rows("detection_ap.csv"):
        if r["kosul"] == "HEPSI": out.append(f"| {r['sinif']} | {r['referans']} | {float(r['AP50']):.3f} | {float(r['AP50_95']):.3f} |")
    out += ["", "## Güven eşiği karşılaştırması (tüm sınıflar, IoU ≥ 0,5)", "", "| koşul | eşik | precision | recall | F1 | yanlış pozitif | kaçan |", "|---|---|---|---|---|---|---|"]
    for r in rows("detection_thresholds.csv"):
        if r["sinif"] == "TUMU" and r["kosul"] in ("HEPSI", "temiz", "bulanik", "dusuk_coz", "egik"):
            out.append(f"| {r['kosul']} | {r['esik']} | {float(r['precision']):.3f} | {float(r['recall']):.3f} | {float(r['f1']):.3f} | {r['fp']} | {r['fn']} |")
    out += ["", "## Sınıf bazında eşik etkisi (tüm koşullar): az örnekli ve küçük sınıflar", "", "| sınıf | eşik | precision | recall |", "|---|---|---|---|"]
    for r in rows("detection_thresholds.csv"):
        if r["kosul"] == "HEPSI" and r["sinif"] in ("aug_dot", "rest_whole", "rest_half", "barline") and r["esik"] in ("0.1", "0.25", "0.5", "0.7"):
            out.append(f"| {r['sinif']} | {r['esik']} | {float(r['precision']):.3f} | {float(r['recall']):.3f} |")
    out += ["", f"## Uçtan uca okuma (sentetik test; uygulama eşiği {s['app_conf']})", "",
            "nota recall/precision: perde (MIDI) eşleşmesi, düzenleme uzaklığı hizalamasıyla; süre: eşleşen notalarda süre doğru; ölçü: vuruşu tutan ölçü oranı.", "",
            "| koşul | motor | nota recall | nota precision | süre doğru | ölçü tamam | sayfa süresi (ms) |", "|---|---|---|---|---|---|---|"]
    orc = json.load(open(os.path.join(R, "oracle", "summary.json")))["task"] if os.path.exists(os.path.join(R, "oracle", "summary.json")) else {}
    for c in COND:
        for m, src in (("yolo", s["task"]), ("klasik", s["task"]), ("kahin-etiket", orc)):
            v = src.get(f"{m}|{c}")
            if not v: continue
            name = {"yolo": "YOLO + işlem", "klasik": "kural tabanlı", "kahin-etiket": "kahin (etiket=tespit)"}[m]
            out.append(f"| {c} | {name} | {pct(v['nota_recall'])} | {pct(v['nota_precision'])} | {pct(v['sure_dogru'])} | {pct(v['olcu_tamam'])} | {v['ms']:.0f} |")
    out += ["", "## Gerçek görseller (eğitimde kullanılmadı; lisansı belirsiz, yalnız değerlendirme)", "",
            "| görsel | referans | motor | nota recall | nota precision | süre doğru | ölçü tamam | süre (ms) |", "|---|---|---|---|---|---|---|---|"]
    for r in s.get("real", []):
        out.append(f"| {r['gorsel']} | {r['referans']} | {r['motor']} | {pct(r['nota_recall'])} | {pct(r['nota_precision'])} | {pct(r['sure_dogru'])} | {pct(r['olcu_tamam'])} | {r['ms']:.0f} |")
    t = s["timing"]
    out += ["", "## Süre / FPS", "", f"Donanım: {t['hardware']['cpu']}, {t['hardware']['cores']} çekirdek, GPU yok, torch iş parçacığı {t['hardware']['torch_threads']}.", "",
            "| ölçüm | değer |", "|---|---|",
            f"| YOLO tespiti, sayfa başına (ölçek + {t['yolo_tiles_mean']:.0f} karo + NMS) | {t['yolo_ms_mean']:.0f} ms ({t['yolo_fps']} sayfa/sn) |",
            f"| Uçtan uca okuma, YOLO motoru | {t['page_ms_mean']['yolo']:.0f} ms ({t['page_fps']['yolo']} sayfa/sn) |",
            f"| Uçtan uca okuma, kural tabanlı | {t['page_ms_mean']['klasik']:.0f} ms ({t['page_fps']['klasik']} sayfa/sn) |", ""]
    print("\n".join(out))


if __name__ == "__main__":
    main()
