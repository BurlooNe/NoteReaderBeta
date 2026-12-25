"""YOLO nota sembolü tespit modeli eğitimi (Ultralytics, detection görevi).

Kullanım (proje kökünden):
  python -m tools.train_yolo datasets/synth/data.yaml --epochs 20 --device cpu
  python -m tools.train_yolo datasets/synth/data.yaml --epochs 60 --device 0      # GPU / Colab
Sonuç: runs/omr/weights/best.pt  ->  models/omr.pt  (--install ile otomatik kopyalanır)

Seçimler ve nedenleri
  * Görev: detection (sınırlayıcı kutu). Okuyucunun ihtiyacı sembolün sınıfı ve merkezi; perde, kutu merkezinin
    porte çizgilerine göre konumundan hesaplanır. Segmentation maskesi bu bilgiye bir şey katmaz, etiketlemesi ve
    çıkarımı daha pahalıdır.
  * Model: YOLO11n (COCO ön-eğitimli, 2,6 M parametre). Hedef donanım CPU; küçük model saniyeler içinde sayfa okur.
  * Girdi: 640x640 karolar. Sayfa, porte aralığı ~12 piksel olacak ölçekte karolara bölünür (nota başı ~14x11 px).
    Bütün sayfayı 640'a küçültmek nota başlarını 4-5 piksele indirip tespiti imkânsızlaştırırdı.
  * Artırma: yatay/dikey çevirme KAPALI (anahtar, bayrak ve ♭ yönü anlam taşır), küçük ölçek/öteleme, mozaik açık.
"""
import argparse, os, shutil

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("data"); ap.add_argument("--model", default="yolo11n.pt")
    ap.add_argument("--epochs", type=int, default=20); ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=8); ap.add_argument("--device", default="cpu")
    ap.add_argument("--name", default="omr"); ap.add_argument("--resume", action="store_true")
    ap.add_argument("--install", action="store_true", help="bitince best.pt'yi models/omr.pt olarak kopyala")
    a = ap.parse_args()
    from ultralytics import YOLO
    if a.resume:
        m = YOLO(os.path.join(ROOT, "runs", a.name, "weights", "last.pt")); m.train(resume=True)
    else:
        m = YOLO(a.model)
        m.train(data=a.data, epochs=a.epochs, imgsz=a.imgsz, batch=a.batch, device=a.device, workers=2,
                project=os.path.join(ROOT, "runs"), name=a.name, exist_ok=True, seed=0, deterministic=True,
                fliplr=0.0, flipud=0.0, mosaic=0.5, close_mosaic=3, scale=0.2, translate=0.05, degrees=0.0,
                hsv_h=0.0, hsv_s=0.0, hsv_v=0.3, cache="ram", plots=True, amp=False, patience=100)
    best = os.path.join(ROOT, "runs", a.name, "weights", "best.pt")
    if a.install and os.path.exists(best):
        os.makedirs(os.path.join(ROOT, "models"), exist_ok=True)
        shutil.copy(best, os.path.join(ROOT, "models", "omr.pt")); print("kopyalandı: models/omr.pt")


if __name__ == "__main__":
    main()
