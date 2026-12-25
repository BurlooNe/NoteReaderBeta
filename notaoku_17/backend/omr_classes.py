"""NotaOku YOLO sınıfları: tek kaynak (eğitim verisi üretici, eğitim, çıkarım ve değerlendirme bunu kullanır).

Kapsam: yalnız veri üreticisinin HER örnekte eksiksiz etiketleyebildiği semboller. Sap, kiriş, bağ yayı, ölçü hanesi
rakamları, şarkı sözü ve başlık yazısı kapsam DIŞINDADIR: etiketlenmez ve sınıf listesinde de yoktur (model bunları
arka plan sayar; okuyucu sap ve kiriş bilgisini görüntü geometrisinden alır).

Her kutu sembolün mürekkebinin tamamını sarar (porte çizgisi hariç). Etiket biçimi: YOLO txt,
"sınıf_no x_merkez y_merkez genişlik yükseklik" (0-1 aralığında, görüntü boyutuna göre).
"""

CLASSES = [
    "notehead_filled",   # 0  dolu nota başı (dörtlük, sekizlik, onaltılık); akordaki her baş ayrı kutu
    "notehead_half",     # 1  içi boş, saplı ikilik nota başı
    "notehead_whole",    # 2  içi boş, sapsız birlik nota başı
    "rest_whole",        # 3  birlik sus (çizgiden sarkan dolu dikdörtgen)
    "rest_half",         # 4  ikilik sus (çizgi üstüne oturan dolu dikdörtgen)
    "rest_quarter",      # 5  dörtlük sus
    "rest_eighth",       # 6  sekizlik sus
    "rest_sixteenth",    # 7  onaltılık sus
    "sharp",             # 8  diyez ♯ (donanımdaki ve ölçü içindeki; şekil sınıfı)
    "flat",              # 9  bemol ♭
    "natural",           # 10 natürel ♮
    "clef_g",            # 11 sol anahtarı
    "clef_f",            # 12 fa anahtarı
    "barline",           # 13 ölçü çizgisi (tek, çift ya da bitiş çizgisi tek kutu)
    "aug_dot",           # 14 uzatma noktası (notanın sağındaki nokta)
    "flag_8th",          # 15 sekizlik bayrağı (yukarı/aşağı)
    "flag_16th",         # 16 onaltılık bayrağı (yukarı/aşağı)
]
CID = {c: i for i, c in enumerate(CLASSES)}

NOTEHEADS = {"notehead_filled", "notehead_half", "notehead_whole"}
RESTS = {"rest_whole": 4.0, "rest_half": 2.0, "rest_quarter": 1.0, "rest_eighth": 0.5, "rest_sixteenth": 0.25}
ACCIDENTALS = {"sharp": 1, "flat": -1, "natural": 0}

# SMuFL glif kodu -> sınıf (Verovio çıktısındaki <use xlink:href="#E0A4-..."> için)
SMUFL = {
    "E0A4": "notehead_filled", "E0A3": "notehead_half", "E0A2": "notehead_whole",
    "E4E3": "rest_whole", "E4E4": "rest_half", "E4E5": "rest_quarter", "E4E6": "rest_eighth", "E4E7": "rest_sixteenth",
    "E262": "sharp", "E260": "flat", "E261": "natural",
    "E050": "clef_g", "E062": "clef_f",
    "E240": "flag_8th", "E241": "flag_8th", "E242": "flag_16th", "E243": "flag_16th",
}
