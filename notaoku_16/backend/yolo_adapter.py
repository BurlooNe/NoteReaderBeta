"""YOLO sembol tespiti (Ultralytics, detection): durum bilgisi + ölçeklenmiş, karolu sayfa çıkarımı.

Durumlar (arayüz ve rapor bunları aynen gösterir; model yokken uygulama YOLO kullanıyormuş gibi görünmez):
  etkin          models/omr.pt yüklendi, çıkarım yapılıyor
  model_yok      ağırlık dosyası yok  -> kural tabanlı motor çalışır
  kutuphane_yok  ultralytics kurulu değil -> kural tabanlı motor çalışır
  hata           ağırlık yüklenemedi (ayrıntı 'detail' içinde)

Çıkarım: sayfa, porte aralığı d=12 piksel olacak şekilde ölçeklenir (eğitim verisi d~10-15 ile üretildi), 640x640
karolara (512 adım) bölünür, her karo modelden geçer, kutular sayfa koordinatına döndürülür ve karoların örtüştüğü
yerlerdeki yinelenen tespitler sınıf içi NMS (IoU>0,5) ile, aynı yerdeki farklı nota başı sınıfları ise sınıflar arası
NMS ile tekilleştirilir.
"""
import os, time
import numpy as np
import cv2

from .omr_classes import CLASSES, NOTEHEADS

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
DEFAULT_WEIGHTS = os.environ.get("OMR_WEIGHTS", os.path.join(ROOT, "models", "omr.pt"))
TILE, STRIDE, D_MODEL = 640, 512, 12.0


class SymbolDetector:
    def __init__(self, weights=None):
        self.weights = weights or DEFAULT_WEIGHTS
        self.model = None; self.last_ms = 0.0; self.last_tiles = 0; self._status = None

    def status(self):
        """-> dict(state, detail, weights)"""
        if self._status is None:
            if not os.path.exists(self.weights):
                self._status = dict(state="model_yok", detail="models/omr.pt bulunamadı (bkz. README › YOLO)")
            else:
                try:
                    from ultralytics import YOLO
                except Exception as ex:
                    self._status = dict(state="kutuphane_yok", detail=f"ultralytics yüklenemedi: {ex}")
                else:
                    try:
                        self.model = YOLO(self.weights)
                        names = [self.model.names[i] for i in range(len(self.model.names))]
                        if names != CLASSES:
                            self._status = dict(state="hata", detail=f"modelin sınıfları proje sınıflarıyla aynı değil: {names[:5]}…")
                            self.model = None
                        else:
                            self._status = dict(state="etkin", detail=os.path.basename(self.weights))
                    except Exception as ex:
                        self._status = dict(state="hata", detail=f"ağırlık yüklenemedi: {ex}")
        return dict(self._status, weights=os.path.relpath(self.weights, ROOT) if self.weights.startswith(ROOT) else self.weights)

    @property
    def available(self):
        return self.status()["state"] == "etkin"

    def detect_page(self, img, d, conf=0.05, iou=0.5):
        """Sayfadaki semboller. img: BGR sayfa, d: ölçülen porte aralığı (piksel).
        -> [dict(cls, box=[x1,y1,x2,y2], conf)] sayfa koordinatında. Süre self.last_ms (ölçek+karo+model+NMS)."""
        if not self.available: return []
        t0 = time.perf_counter()
        f = D_MODEL / float(d)
        if abs(f - 1) <= 0.03: f = 1.0        # ölçek farkı küçükse yeniden örnekleme yapılmaz; geri dönüşüm de 1 olmalı
        work = cv2.resize(img, None, fx=f, fy=f, interpolation=cv2.INTER_AREA if f < 1 else cv2.INTER_CUBIC) if f != 1.0 else img
        if work.ndim == 2: work = cv2.cvtColor(work, cv2.COLOR_GRAY2BGR)
        H, W = work.shape[:2]
        ys = list(range(0, max(1, H - TILE) + 1, STRIDE)); xs = list(range(0, max(1, W - TILE) + 1, STRIDE))
        if ys[-1] + TILE < H: ys.append(H - TILE)
        if xs[-1] + TILE < W: xs.append(W - TILE)
        crops, offs = [], []
        for y in ys:
            for x in xs:
                t = np.full((TILE, TILE, 3), 255, np.uint8); c = work[max(0, y):y + TILE, max(0, x):x + TILE]
                t[:c.shape[0], :c.shape[1]] = c; crops.append(t); offs.append((max(0, x), max(0, y)))
        boxes, scores, cls = [], [], []
        for i in range(0, len(crops), 8):
            rs = self.model.predict(crops[i:i + 8], conf=conf, iou=iou, imgsz=TILE, verbose=False, device="cpu", max_det=600)
            for (ox, oy), r in zip(offs[i:i + 8], rs):
                if r.boxes is None or len(r.boxes) == 0: continue
                b = r.boxes.xyxy.cpu().numpy(); b[:, [0, 2]] += ox; b[:, [1, 3]] += oy
                # karo kenarına yapışık kutular (yarım sembol) atılır; komşu karo o sembolü bütün görür
                keep = []
                for k, bb in enumerate(b):
                    edge = (bb[0] <= ox + 1 and ox > 0) or (bb[1] <= oy + 1 and oy > 0) or \
                           (bb[2] >= ox + TILE - 1 and ox + TILE < W) or (bb[3] >= oy + TILE - 1 and oy + TILE < H)
                    if not edge: keep.append(k)
                boxes.append(b[keep]); scores.append(r.boxes.conf.cpu().numpy()[keep]); cls.append(r.boxes.cls.cpu().numpy().astype(int)[keep])
        self.last_tiles = len(crops)
        if not boxes:
            self.last_ms = (time.perf_counter() - t0) * 1000; return []
        B, S, C = np.concatenate(boxes), np.concatenate(scores), np.concatenate(cls)
        keep = _nms_by_class(B, S, C, iou)
        B, S, C = B[keep], S[keep], C[keep]
        # aynı yerde iki farklı nota başı sınıfı: yüksek güvenli kalır
        head = np.array([CLASSES[c] in NOTEHEADS for c in C])
        if head.any():
            hi = np.nonzero(head)[0]
            k2 = _nms(B[hi], S[hi], 0.5)
            drop = set(hi) - set(hi[k2])
            sel = np.array([i for i in range(len(B)) if i not in drop], int)
            B, S, C = B[sel], S[sel], C[sel]
        B = B / f
        self.last_ms = (time.perf_counter() - t0) * 1000
        return [dict(cls=CLASSES[int(c)], box=[float(v) for v in b], conf=round(float(s), 3)) for b, s, c in zip(B, S, C)]


def _nms(b, s, thr):
    order = np.argsort(-s); keep = []
    area = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    while len(order):
        i = order[0]; keep.append(i)
        xx1 = np.maximum(b[i, 0], b[order[1:], 0]); yy1 = np.maximum(b[i, 1], b[order[1:], 1])
        xx2 = np.minimum(b[i, 2], b[order[1:], 2]); yy2 = np.minimum(b[i, 3], b[order[1:], 3])
        inter = np.clip(xx2 - xx1, 0, None) * np.clip(yy2 - yy1, 0, None)
        iou = inter / (area[i] + area[order[1:]] - inter + 1e-9)
        order = order[1:][iou <= thr]
    return np.array(keep, int)


def _nms_by_class(b, s, c, thr):
    keep = []
    for k in np.unique(c):
        idx = np.nonzero(c == k)[0]; keep += list(idx[_nms(b[idx], s[idx], thr)])
    return np.array(sorted(keep), int)


def class_counts(dets):
    out = {}
    for d in dets: out[d["cls"]] = out.get(d["cls"], 0) + 1
    return out


_DET = None


def detector():
    global _DET
    if _DET is None: _DET = SymbolDetector()
    return _DET
