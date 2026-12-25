"""ÖN ETİKETLEME aracı (pre-label). Kural tabanlı motorun okumasını YOLO formatında kutulara çevirir.

!! Bu çıktılar GERÇEK ETİKET DEĞİLDİR. Kural tabanlı motorun hatalarını (kaçırılan/yanlış nota, yanlış süre sınıfı,
   yaklaşık kutu boyutu) aynen taşır. Eğitimde veya değerlendirmede kullanılmadan önce her sayfa bir etiketleme
   aracında (ör. CVAT, Label Studio) İNSAN TARAFINDAN tek tek düzeltilmeli ve onaylanmalıdır.
!! Bu nedenle araç bilerek data.yaml YAZMAZ ve train/val/test ayrımı yapmaz; çıktı klasörüne NEEDS_REVIEW.txt koyar.
!! Kural tabanlı motor sembolün yalnız merkezini bilir; kutu boyutları porte aralığından tahmin edilir.
!! Lisansı belirsiz görselleri (ör. internetten indirilen nota sayfaları) izinsiz eğitim verisi yapmayın.

Kapsam: omr_classes.CLASSES'tan yalnız motorun gerçekten bulduğu sınıflar yazılır (nota başı, sus, ♯♭♮, anahtar, ölçü çizgisi,
nokta). Bayrak (flag_8th/16th) motor tarafından kutu olarak bulunmadığından YAZILMAZ: o sınıfların etiketleri düzeltme sırasında
elle eklenmelidir; aksi halde model onları arka plan olarak öğrenir.

Kullanım:  python -m tools.export_yolo_labels GÖRSEL_KLASÖRÜ prelabels/"""
import os, sys, glob, json, argparse
import cv2, numpy as np
from backend.detect import analyze_image, prepare
from backend.omr_classes import CLASSES, CID

MISSING = ["flag_8th", "flag_16th"]


def boxes_for(res):
    out = []
    for s in res["staves"]:
        L = s["lines"]; d = (L[4] - L[0]) / 4
        for e in s["events"]:
            if e["type"] == "note":
                c = "notehead_whole" if e["hollow"] and e["dur"] >= 4 else "notehead_half" if e["hollow"] else "notehead_filled"
                out.append((CID[c], e["x"], e["y"], 1.3 * d, 1.0 * d))
                if e.get("dot"): out.append((CID["aug_dot"], e["x"] + 1.2 * d, e["y"] - (0.5 * d if e["step"] % 2 == 0 else 0), .45 * d, .45 * d))
            elif e["type"] == "rest":
                name = "rest_" + e.get("rest", "quarter")
                if name not in CID: continue
                h = {"quarter": 2.8, "eighth": 1.9, "sixteenth": 2.8}.get(name[5:], 0.6)
                out.append((CID[name], e["x"], e["y"], 1.1 * d, h * d))
            elif e["type"] == "bar":
                out.append((CID["barline"], e["x"], (L[0] + L[4]) / 2, 0.5 * d, 4.2 * d))
        for a in s.get("accidentals", []):
            k_ = a.get("kind"); c = k_ if k_ in ("sharp", "flat", "natural") else None
            if c and "x0" in a: out.append((CID[c], (a["x0"] + a["x1"]) / 2, (a["y0"] + a["y1"]) / 2, a["x1"] - a["x0"], a["y1"] - a["y0"]))
        out.append((CID["clef_g" if s["clef"] == "G" else "clef_f"], s["x0"] + 1.9 * d, (L[0] + L[4]) / 2, 3.0 * d, (7.5 if s["clef"] == "G" else 3.6) * d))
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("src"); ap.add_argument("dst"); a = ap.parse_args()
    files = sorted(sum([glob.glob(os.path.join(a.src, e)) for e in ("*.png", "*.jpg", "*.jpeg", "*.webp")], []))
    os.makedirs(os.path.join(a.dst, "images"), exist_ok=True); os.makedirs(os.path.join(a.dst, "labels"), exist_ok=True)
    report = []
    for f in files:
        img = cv2.imdecode(np.fromfile(f, np.uint8), cv2.IMREAD_COLOR)
        if img is None: continue
        pimg = prepare(img)[0]                                # analyze_image aynı ölçeklemeyi yapar; koordinatlar bu görüntüdedir
        res = analyze_image(img, engine="klasik")
        ms = res["measures"]; ok = sum(1 for m in ms if m["status"] in ("ok", "pickup")) / max(1, len(ms))
        base = os.path.splitext(os.path.basename(f))[0]; H, W = pimg.shape[:2]
        cv2.imwrite(os.path.join(a.dst, "images", base + ".png"), pimg)
        with open(os.path.join(a.dst, "labels", base + ".txt"), "w") as fh:
            for c, x, y, w, h in boxes_for(res):
                fh.write(f"{c} {min(max(x / W, 0), 1):.6f} {min(max(y / H, 0), 1):.6f} {min(w / W, 1):.6f} {min(h / H, 1):.6f}\n")
        report.append(dict(file=base, olcu_uyumu=round(ok, 3), durum="insan_dogrulamasi_gerekir")); print(f"{base}: ölçü uyumu %{ok*100:.0f} (ön etiket)")
    with open(os.path.join(a.dst, "classes.txt"), "w") as fh: fh.write("\n".join(CLASSES) + "\n")
    with open(os.path.join(a.dst, "NEEDS_REVIEW.txt"), "w", encoding="utf-8") as fh:
        fh.write("Bu klasördeki etiketler kural tabanlı motorun ÖN ETİKETLERİDİR, gerçek etiket değildir.\n"
                 "Eğitim/değerlendirmede kullanmadan önce her sayfa insan tarafından düzeltilip onaylanmalıdır.\n"
                 f"Yazılmayan sınıflar (elle eklenmeli): {', '.join(MISSING)}\n"
                 "Ayrım: aynı sayfanın kırpımları/kopyaları farklı kümelere düşmesin diye train/val/test ayrımını SAYFA bazında yapın.\n")
    json.dump(report, open(os.path.join(a.dst, "prelabel_report.json"), "w"), ensure_ascii=False, indent=1)
    print(f"{len(report)} sayfa ön etiketlendi -> {a.dst} (NEEDS_REVIEW.txt'ye bakın)")


if __name__ == "__main__": main()
