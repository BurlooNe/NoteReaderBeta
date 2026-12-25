# NotaOku veri seti: `datasets/synth`

## Neden sentetik veri

YOLO modeli için kutu düzeyinde etiketli, **lisansı eğitime izin veren** ve **bu makinede indirilebilen** bir basılı nota veri seti gerekiyordu. İncelenen hazır veri setleri:

| Veri seti | İçerik | Lisans | Durum |
|---|---|---|---|
| DeepScoresV2 (Zenodo, doi 10.5281/zenodo.4012193) | basılı nota, 135 sınıf, 255 385 görüntü (tam), 1714 görüntü ("dense") | CC BY 4.0 (ZHAW dijital koleksiyon kaydı) | **Kullanılmadı**: tamamı yaklaşık 82 GB. Ayrıca bu ortamın ağ politikası Zenodo'ya erişime izin vermedi. Bkz. "Gerçek veriye geçiş". |
| MUSCIMA++ | **el yazısı** nota, 140 sayfa | CC BY-NC-SA 4.0 | **Kullanılmadı**: proje basılı notayı hedefliyor; el yazısı desteklenmiyor. |
| `tests/data/*` (3 gerçek görsel) | internetten alınmış basılı nota sayfaları | **bilinmiyor** | **Eğitimde kullanılmadı**, yalnız değerlendirme ve hata analizi. Bkz. `tests/data/README.md`. |

Bu nedenle eğitim verisi **tamamen sentetik** üretildi. Bunun sınırlılığı raporda açıkça belirtilmiştir.

## Nasıl üretiliyor (`tools/synth_dataset.py`)

1. **Rastgele parça.** Programın kendisi rastgele bir parça üretir; hiçbir telifli eserden alınmamıştır.
   - Anahtar: sol (%82) veya fa.
   - Donanım: −3…+3 arası.
   - Ölçü: 4/4, 3/4 veya 2/4; 10–24 ölçü.
   - Ritim: dörtlük, sekizlik, onaltılık, ikilik, birlik, noktalılar, suslar.
   - Ölçü içi ♯ ♭ ♮ ve sol anahtarında akorlar.
   - Sayfaların %60'ında rastgele "söz" satırı. Söz etiketlenmez, model için bir arka plan çeldiricisidir.
2. **Dizgi.** Parça ABC notasyonuna yazılır ve **Verovio 6.4.1** ile SVG'ye dizilir. Nota yazı tipi Leipzig'dir.
3. **Rasterleştirme.** SVG, **cairosvg** ile PNG'ye çevrilir. Porte aralığı d, train/val'de U(10, 15) pikseldir; testte sabit 12 pikseldir.
4. **Etiket.** Aynı SVG bir de **her sembol örneği benzersiz bir renkle** boyanarak 3 kat çözünürlükte çizilir.
   - Her rengin piksellerinin sınır kutusu, o örneğin kutusunu verir.
   - Sınıf, SMuFL glif kodundan belirlenir (`backend/omr_classes.py`).
   - Etiketler programla, piksel düzeyinde üretilir; elle çizim veya tahmin yoktur.
   - "Pikseli görünmeyen örnek" sayısı manifestte 0'dır.
5. **Bozulma koşulları.** Her sayfaya şu koşullardan biri uygulanır:
   - `temiz`: bozulmasız
   - `jpeg`: JPEG kalitesi 22–40
   - `bulanik`: Gauss σ 0,9–1,3
   - `gurultu`: kontrast düşürme, gri zemin ve Gauss gürültüsü σ 8–16
   - `dusuk_coz`: %50–65 küçültüp geri büyütme
   - `egik`: ±0,8° döndürme; kutular dönüştürülür
6. **Karolama.** Train ve val sayfaları 640×640 karolara bölünür (adım 512). Kenarda yarısından azı kalan kutular atılır.

Yeniden üretmek için (yaklaşık 10 dakika, 2 CPU):

```
pip install verovio cairosvg
python -m tools.synth_dataset --train 100 --val 20 --test 30 --seed 2026
```

## Sınıflar (17) ve kapsam dışı semboller

```
0 notehead_filled   1 notehead_half    2 notehead_whole
3 rest_whole        4 rest_half        5 rest_quarter   6 rest_eighth   7 rest_sixteenth
8 sharp             9 flat             10 natural
11 clef_g           12 clef_f          13 barline       14 aug_dot      15 flag_8th   16 flag_16th
```

**Hiç etiketlenmeyen semboller:** sap, kiriş, bağ/legato yayı, ölçü rakamları, söz, başlık, ek çizgi, porte çizgisi.

- Bunlar sınıf listesinde **yoktur**. Yani "etiketsiz bırakılmış bir sınıf" değil, kapsam dışı arka plandır.
- Sap, kiriş ve bağ, YOLO çıktısı üzerindeki geometrik işlemle (`backend/yolo_reader.py`) bulunur.

## Bölme (split)

Bölme **sayfa (parça) bazındadır**. Her parça tek bir tohumla üretilir ve tohum aralıkları çakışmaz:

| Küme | Sayfa | Karo | Tohum |
|---|---|---|---|
| train | 100 | 664 | 2026000–2026099 |
| val | 20 | 130 | 2026100–2026119 |
| test | 30 sayfa × 6 koşul | karolanmaz, tam sayfa | 2026120–2026149 |

Aynı sayfanın karoları her zaman aynı kümededir.

Test kümesinde aynı 30 parça 6 farklı bozulmayla yer alır. Bu bilerek yapıldı: koşullar arasındaki farkı aynı içerik üzerinden ölçmek için. Bu parçalar train/val'de **yoktur**.

**Train+val sınıf örnek sayıları:**

| Sınıf | Sayı | Sınıf | Sayı |
|---|---|---|---|
| notehead_filled | 8626 | barline | 2135 |
| flat | 684 | sharp | 683 |
| aug_dot | 657 | flag_8th | 542 |
| notehead_half | 464 | clef_g | 397 |
| rest_eighth | 392 | rest_sixteenth | 307 |
| natural | 241 | rest_quarter | 163 |
| flag_16th | 139 | notehead_whole | 104 |
| rest_whole | 102 | rest_half | 91 |
| clef_f | 89 | | |

Veri dengesizdir; az örnekli sınıflarda (clef_f, rest_half, rest_whole, notehead_whole) sonuçlar daha az güvenilirdir.

## Sentetik ile gerçek görüntü arasındaki farklar

Sentetik veride bulunmayan, gerçek görüntülerde olan özellikler:

- **Tek yazı tipi.** Bütün semboller Leipzig ile çizilir. Gerçek notalarda farklı yayınevi yazı tipleri, Finale/Sibelius/MuseScore çıktıları ve taranmış eski baskılar vardır.
- **Kâğıt yok.** Gerçek taramalar ve fotoğraflarda kâğıt dokusu, gölge, perspektif bozulması, kıvrılma ve düzensiz ışık bulunur. Burada yalnız ±0,8° düzlem içi döndürme vardır; kamera perspektifi yoktur.
- **Sınırlı içerik.**
  - Tek porte; piyano akoladı (iki porte birlikte) yok.
  - Çok sesli yazım (aynı portede iki ses) yok.
  - Süsleme, triole, otuzikilik, tekrar işaretleri ve volta yok.
- **Sayfa öğeleri yok.** Filigran, logo ve sayfa numarası yoktur.

Bu nedenle sentetik test kümesindeki sayılar **gerçek görüntülerdeki başarımın üst sınırına yakın bir iyimser tahmin** olarak okunmalıdır.

## Gerçek veriye geçiş

Gerçek veriye geçmek için önerilen yol şudur:

1. DeepScoresV2 "dense" sürümü indirilir. Lisansı CC BY 4.0'dır; atıf gerekir.
2. Bu projenin 17 sınıfına bir eşleme tablosu yazılır.
3. Model, sentetik verinin üzerine ince ayarla eğitilir.

Kendi taradığınız sayfalar için: `python -m tools.export_yolo_labels` **yalnız ön etiket** üretir.

- Bu etiketler insan tarafından düzeltilmeden eğitimde kullanılmamalıdır.
- Aynı sayfanın kırpımları farklı kümelere dağıtılmamalıdır.

## Lisanslar

- **Üretilen görüntüler ve etiketler:** Bu projenin kendi çıktısıdır. Parçalar program tarafından rastgele üretilmiştir.
- **Verovio:** LGPL-3.0. Kütüphane yalnız üretim aracıdır; projeye gömülmez. Verovio lisansı atıf ister.
- **Leipzig yazı tipi:** SIL Open Font License 1.1.
- **cairosvg:** LGPL-3.0-or-later.
