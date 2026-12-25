"""Ölçü hanesi rakam şablonlarını üretir -> backend/timesig_templates.npz

Kaynaklar (hepsi açık lisanslı; yalnız küçük ikili glif görüntüleri saklanır):
  * Verovio ile 5 SMuFL müzik yazı tipi: Leipzig, Bravura, Leland, Petaluma, Gootville (SIL OFL 1.1).
    Her yazı tipinde 2/2 2/4 3/4 4/4 5/4 6/4 3/8 6/8 9/8 12/8 7/8 çizilir; rakamlar uygulamanın kendi
    bölütleme kodu (rowreader.read_header + timesig.read_region'daki yöntem) ile kesilir.
  * Metin yazı tipleri: DejaVu Serif Bold, Liberation Serif Bold (sistemde varsa), Crimson Text SemiBold (app/fonts, OFL).
Gerekenler: pip install verovio cairosvg pillow
Kullanım:   python -m tools.build_timesig_templates"""
import os, sys
import numpy as np, cv2
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, ROOT)
from backend import detect as DT, rowreader as R
from backend.timesig import norm_glyph, holes, _line_free, halves, TPL_PATH

METERS = ["2/2", "2/4", "3/4", "4/4", "5/4", "6/4", "3/8", "6/8", "9/8", "12/8", "7/8"]
_TK = None
FONTS = ["Leipzig", "Bravura", "Leland", "Petaluma", "Gootville"]


def render(meter, font, scale, k=1.0):
    global _TK
    import verovio, cairosvg
    abc = f"X:1\nT: \nM:{meter}\nL:1/4\nK:C\nc d e f | g a b c' |]\n"
    if _TK is None: _TK = verovio.toolkit()      # tek örnek: her çizimde yeni örnek Verovio'yu çökertiyor
    tk = _TK; tk.setOptions({"font": font, "scale": scale, "pageWidth": 1200, "adjustPageHeight": True, "header": "none", "footer": "none"})
    tk.loadData(abc); svg = tk.renderToSVG(1)
    png = cairosvg.svg2png(bytestring=svg.encode(), background_color="white", scale=k)
    return cv2.imdecode(np.frombuffer(png, np.uint8), cv2.IMREAD_COLOR)


def glyphs_from_image(img):
    pimg, bw, staves, lines = DT.prepare(img)
    if not staves: return None
    s = staves[0]; d = (s[4] - s[0]) / 4; nl = DT.remove_lines(bw, lines, d)
    hx, key, clef, tr = R.read_header(nl, bw, s, d, want_time=True)
    if tr is None: return None
    reg, y0 = _line_free(bw, s, d, tr[0] - 0.2 * d, tr[1] + 0.2 * d)
    top, bot = halves(reg, s[2] - y0, d)
    return [m for _, m in top], [m for _, m in bot]


def main():
    labels, G, Hs, srcs = [], [], [], []
    for font in FONTS:
        # porte aralığı doğrudan ~12, ~14, ~17 piksel olacak boyutlarda çizilir (sonradan büyütme yok): ince boşlukların
        # porte çizgisiyle kapanması gibi küçük boyut bozulmaları şablonlarda da bulunsun
        for k in (1.25, 1.45, 1.75):
            for meter in METERS:
                try: img = render(meter, font, 40, k)
                except Exception as ex: print("çizilemedi", font, meter, ex); continue
                r = glyphs_from_image(img)
                if r is None: print("hane bulunamadı", font, meter); continue
                top, bot = r
                a, b = meter.split("/")
                if len(top) != len(a) or len(bot) != len(b): print("bölütleme tutmadı", font, meter, len(top), len(bot)); continue
                for ch, m in list(zip(a, top)) + list(zip(b, bot)):
                    labels.append(ch); G.append(norm_glyph(m)); Hs.append(holes(m)); srcs.append(font)
    # metin yazı tipleri (bazı nota yazılımları ölçü hanesini serif kalın rakamla yazar)
    from PIL import Image, ImageDraw, ImageFont
    tfonts = ["/usr/share/fonts/truetype/dejavu/DejaVuSerif-Bold.ttf", "/usr/share/fonts/truetype/liberation/LiberationSerif-Bold.ttf",
              os.path.join(ROOT, "app/fonts/CrimsonText-SemiBold.ttf")]
    for fp in tfonts:
        if not os.path.exists(fp): continue
        f = ImageFont.truetype(fp, 64)
        for ch in "123456789":
            im = Image.new("L", (90, 100), 0); ImageDraw.Draw(im).text((10, 0), ch, fill=255, font=f)
            m = np.array(im) > 127
            labels.append(ch); G.append(norm_glyph(m)); Hs.append(holes(m)); srcs.append(os.path.basename(fp))
    np.savez_compressed(TPL_PATH, labels=np.array(labels), glyphs=np.array(G, np.float16), holes=np.array(Hs), sources=np.array(srcs))
    from collections import Counter
    print(len(labels), "şablon:", dict(Counter(labels)), "->", TPL_PATH)


if __name__ == "__main__":
    main()
