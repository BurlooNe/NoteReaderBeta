"""Kamera fotoğrafı için sayfa düzleştirme.

Kamerayla çekilen nota sayfası genelde eğik ve perspektiflidir (sayfanın üstü altından dar görünür); okuyucu ise
düz, yatay porteler bekler. Burada sayfanın dört köşesi bulunup görüntü dikdörtgene açılır (perspektif dönüşümü).

Yöntem: gri görüntü -> Gauss bulanıklık -> Otsu eşikleme (açık kâğıt) -> en büyük dış kontur -> çokgen yaklaşımı
(approxPolyDP) ile 4 köşe -> getPerspectiveTransform + warpPerspective. Dört köşe bulunamazsa ya da sayfa görüntünün
çok küçük bir kısmıysa görüntü olduğu gibi bırakılır.
Sınır: kıvrık sayfa, güçlü gölge ve bulanık çekim düzeltilmez."""
import cv2
import numpy as np


def order_corners(pts):
    """4 nokta -> sol üst, sağ üst, sağ alt, sol alt."""
    pts = np.asarray(pts, np.float32).reshape(4, 2)
    s = pts.sum(1); d = np.diff(pts, axis=1).ravel()
    return np.array([pts[np.argmin(s)], pts[np.argmin(d)], pts[np.argmax(s)], pts[np.argmax(d)]], np.float32)


def find_page(img, min_frac=0.2):
    """Sayfanın dört köşesi (orijinal piksel koordinatı) ya da None."""
    H, W = img.shape[:2]; k = 800.0 / max(H, W) if max(H, W) > 800 else 1.0
    small = cv2.resize(img, None, fx=k, fy=k, interpolation=cv2.INTER_AREA) if k != 1.0 else img
    g = cv2.GaussianBlur(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY), (5, 5), 0)
    _, m = cv2.threshold(g, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))   # yazılar sayfayı delmesin
    cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cs: return None
    c = max(cs, key=cv2.contourArea)
    if cv2.contourArea(c) < min_frac * m.size: return None
    peri = cv2.arcLength(c, True)
    for eps in (0.02, 0.03, 0.05):
        ap = cv2.approxPolyDP(c, eps * peri, True)
        if len(ap) == 4 and cv2.isContourConvex(ap): return order_corners(ap) / k
    return None


def rectify_page(img):
    """-> (düzleştirilmiş görüntü, köşeler ya da None). Sayfa görüntünün neredeyse tamamıysa dokunulmaz."""
    q = find_page(img)
    if q is None: return img, None
    H, W = img.shape[:2]
    if cv2.contourArea(q) > 0.97 * H * W: return img, None
    tl, tr, br, bl = q
    w = int(round(max(np.linalg.norm(tr - tl), np.linalg.norm(br - bl))))
    h = int(round(max(np.linalg.norm(bl - tl), np.linalg.norm(br - tr))))
    M = cv2.getPerspectiveTransform(q, np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], np.float32))
    return cv2.warpPerspective(img, M, (w, h), flags=cv2.INTER_CUBIC, borderValue=(255, 255, 255)), q
