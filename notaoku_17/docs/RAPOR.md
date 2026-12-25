# NotaOku: YOLO tabanlı nota okuma (ders raporu)

> **v16 güncellemesi:** ölçü hanesi okuma, kiriş düzeltmeleri ve ölçek normalleştirmesinden sonra bütün değerlendirme yeniden çalıştırıldı; tablolar yeni sonuçlardır.

> Bu rapordaki **bütün sayılar** `results/` ve `runs/omr/` altındaki çıktılardan alınmıştır. Tablolar `python -m tools.report_tables` ile üretilmiştir (bkz. `docs/SONUC_TABLOLARI.md`). Elle yazılmış sayı yoktur. Yeniden üretmek için README › "Adımlar".

## 1. Amaç ve kullanıcı akışı

NotaOku, basılı nota görüntüsünü (ekran görüntüsü, PDF'ten alınmış sayfa, taranmış sayfa) okur. Notaları perde ve süre olarak çıkarır, kullanıcıya düzelttirir, sonra çalar ve MIDI/WAV olarak kaydeder.

**Akış:**

1. Ekranı tara, görsel aç ya da panodan yapıştır.
2. Uygulama porteleri bulur. Ardından:
   - **YOLO** sembolleri bulur.
   - **Projeye özgü işlem** bu kutulardan müziği kurar.
3. İncele panelinde düşük güvenli semboller ve vuruşu tutmayan ölçüler listelenir. Kullanıcı bunları Göster, Onayla ya da Sil ile işler.
4. Çal; Kaydet (`.mid`, `.wav`, işaretli `.png`, `.json`).

## 2. Görev seçimi: tespit (detection)

Okuma için her sembolün **sınıfı** ve **konumu** yeterlidir:

- Perde, nota başı kutusunun merkezinin porte çizgilerine göre yüksekliğinden bulunur.
- Süre, baş sınıfı, bayrak, nokta ve kiriş geometrisinden bulunur.

Segmentasyon maskesi bu işe ek bilgi katmaz. Buna karşılık maske etiketi üretmek ve modeli eğitmek CPU'da daha pahalıdır. Sap, kiriş ve bağ gibi ince, uzun yapılar için kutu anlamsızdır. Bunlar sınıf olarak alınmadı; YOLO çıktısından sonra geometriyle bulunur (bölüm 5).

## 3. Veri seti

Ayrıntılar `datasets/README.md` dosyasındadır. Kısaca:

- **Kaynak:** `tools/synth_dataset.py` ile **tamamen sentetik** üretildi.
  - Rastgele parçalar program tarafından besteleniyor; telifli eser kullanılmadı.
  - Dizgi: Verovio (LGPL-3.0), Leipzig yazı tipi (SIL OFL 1.1).
  - Rasterleştirme: cairosvg (LGPL-3.0-or-later).
- **Etiketler:** her sembol örneği benzersiz bir renkle ikinci kez çizilir; etiketler bu çizimden **piksel düzeyinde, programla** çıkarılır. Pikselsiz örnek sayısı 0'dır.
  - Kural tabanlı motorun çıktısı etiket olarak **kullanılmadı**.
- **Neden sentetik:**
  - DeepScoresV2 (CC BY 4.0) bu ortamdan indirilemedi; ağ politikası engelledi, veri seti yaklaşık 82 GB.
  - MUSCIMA++ el yazısıdır ve lisansı CC BY-NC-SA'dır.
  - `tests/data` görsellerinin lisansı bilinmiyor; yalnız değerlendirmede kullanıldılar.
- **Sınıflar (17):**
  - nota başı: dolu, ikilik, birlik
  - 5 sus
  - ♯ ♭ ♮
  - sol ve fa anahtarı
  - ölçü çizgisi
  - uzatma noktası
  - 8'lik ve 16'lık bayrak
  - Sap, kiriş, bağ, söz, rakam: **kapsam dışıdır, sınıf listesinde yoktur**.
- **Bölme sayfa bazında yapıldı; tohum aralıkları çakışmaz:**

  | Küme | Sayfa | Karo |
  |---|---|---|
  | Eğitim | 100 | 664 |
  | Doğrulama | 20 | 130 |
  | Bağımsız test | 30 (her biri 6 koşulda) | – |

  Aynı sayfanın karoları farklı kümelere düşmez.
- **Koşullar:** temiz, JPEG (q 22–40), bulanık (σ 0,9–1,3), gürültülü, düşük çözünürlük (%50–65), eğik (±0,8°).
- **Sınırlılık:** veri azdır ve tek yazı tipindendir. Kâğıt, kamera, perspektif ve el yazısı yoktur.
  - Sentetik testteki sayılar gerçek görüntüler için **iyimser** bir tahmindir.
  - Gerçek görüntülerdeki fark bölüm 7.4'te ölçüldü.

## 4. Model ve eğitim

| | |
|---|---|
| Model | Ultralytics **YOLO11n** (`yolo11n.pt`, COCO ön eğitimli), ince ayar |
| Görev | detect, 17 sınıf |
| Girdi | 640×640 karo. Sayfa önce porte aralığı d = 12 px olacak şekilde ölçeklenir; eğitimde d ~ U(10, 15) |
| Ayarlar | 15 epoch · batch 8 · SGD/AdamW otomatik (`optimizer: auto`) · lr0 0,01 · seed 0 · `amp: false` · CPU |
| Artırma | mosaic 0,5 (son 3 epoch kapalı) · scale 0,2 · translate 0,05 · hsv_v 0,3 · **yatay/dikey çevirme kapalı** (çevrilmiş nota başka bir semboldür) |
| Donanım | 2 çekirdek Intel Xeon 2,1 GHz, GPU yok |
| Süre | **86,4 dakika** (15 epoch) |
| Ağırlık | `runs/omr/weights/best.pt` → `models/omr.pt` (5,5 MB) |
| Komut | `python -m tools.train_yolo datasets/synth/data.yaml --epochs 15 --device cpu --install` |

**Son epoch, doğrulama kümesi:** P 0,958 · R 0,950 · mAP50 0,966 · mAP50-95 0,812. Epoch epoch eğri `docs/SONUC_TABLOLARI.md` dosyasındadır.

Eğitim yalnız 15 epoch sürdü; mAP50-95 son epoch'larda hâlâ artıyordu. Model **doymuş değildir**; GPU ile daha uzun eğitim önerilir.

## 5. YOLO çıktısı üzerinde projeye özgü işlem (`backend/yolo_reader.py`)

YOLO yalnız kutu, sınıf ve güven verir. Müziği bu kutulardan şu adımlar kurar:

1. **Ön işlem (`detect.prepare`):**
   - Boyut normalleştirilir.
   - Porte eğimi yatay izdüşüm keskinliğiyle ölçülür. 0,3°'den büyükse düzeltilir.
   - Porteler bulunur.
2. **Karolu çıkarım (`yolo_adapter.detect_page`):**
   - Sayfa 640'lık karolara bölünür, adım 512.
   - Karo kenarına yapışık yarım kutular atılır.
   - Sınıf bazlı NMS uygulanır. Aynı yerde iki farklı baş sınıfı varsa yüksek güvenli olan kalır.
3. **Porte ataması:** her kutu dikey olarak en yakın porteye atanır. Porte dışındaki kutular (başlık, logo) okumaya girmez.
4. **Anahtar ve donanım:** anahtar kutusundan sonraki ♯/♭ kutuları donanımdır. Bir nota başının hemen önünde ve aynı yükseklikte duran işaret donanımdan ayrılır.
5. **Perde:** baş kutusunun merkezi, porte çizgilerine göre yarım aralık adımına yuvarlanır. Ardından anahtar ve donanımla nota adı ve MIDI numarası bulunur.
6. **Süre:**
   - Başın sınıfı: birlik 4, ikilik 2, dolu 1.
   - Sapın ucundaki YOLO bayrağı: ½ veya ¼.
   - Kirişli notalarda kiriş katmanı sap uçlarını birleştiren eğik doğru boyunca sayılır. Bu sayımda yalnız porte satırları silinmiş görüntü kullanılır, çünkü eğik kirişler bozulmamalıdır.
   - Uzatma noktası × 1,5.
   - **Sınıfa özgü eşik:** uzatma noktası küçük bir semboldür ve gerçek görüntülerde güveni düşük kalıyor. Bu yüzden 0,08–0,25 arası güvenli noktalar **yalnızca** kutuda küçük ve yuvarlağa yakın tek bir leke varsa kabul edilir.
7. **Akor ve bağ:** aynı sapa bağlı başlar akor olur. Aynı perdedeki yay bağ sayılır; bu notalar tek ses olarak çalınır.
8. **Ölçü:**
   - YOLO ölçü çizgileri ölçüleri ayırır.
   - Ölçü içi ♯♭♮ ölçü sonuna kadar uygulanır.
   - Her ölçünün toplamı vuruşla karşılaştırılır; tutmayanlar arayüzde kırmızı gösterilir.

Çıktı, kural tabanlı motorla **aynı sonuç biçimindedir**. Bu yüzden düzeltme, çalma ve dışa aktarma iki motorda da aynı çalışır. Her olayda şunlar bulunur:

- `src="yolo"`
- YOLO kutusu
- sınıf
- YOLO güveni

**Kahin deneyi (`--oracle`):** gerçek etiketler "kusursuz tespit" olarak verildiğinde okuyucunun ulaştığı sonuçlar şunlardır:

| Koşul | Nota recall | Süre doğru | Ölçü tamam |
|---|---|---|---|
| Temiz | %99,4 | %97,9 | %90,7 |
| Bulanık | %99,4 | %85,6 | %71,4 |
| Düşük çözünürlük | %99,4 | %85,9 | %71,3 |

Okuyucunun asıl zayıf noktası **kiriş geometrisidir**. v16'da kesik (yarım) kirişler, porte çizgisinin birleştirdiği iki kiriş ve kirişi yarım izlenen nota çiftleri düzeltildi (bkz. `docs/DEGISIKLIKLER_v16.md`); temizde süre doğruluğu %91,8'den %97,9'a çıktı. Bulanık ve düşük çözünürlüklü görüntüde kiriş katmanları hâlâ birbirine karışıyor.

## 6. Arayüzde YOLO

- **Alt çubuk:** "Motor: YOLO · eşik 0,25" ya da "Motor: kural tabanlı (YOLO modeli yok)".
- **Analiz sekmesi:**
  - YOLO durumu: *etkin / model bekliyor / kütüphane yok / hata*; model yolu, tespit ve karo sayısı, süre.
  - Motor seçimi.
  - Güven eşiği kaydırıcısı: model yeniden çalışmaz; ham tespitler yeni eşikle yeniden okunur ve geri alınabilir.
  - Eşik karşılaştırma tablosu.
  - Sınıf sayımı.
- **Katmanlar › "YOLO kutuları":** her kutu sınıf adı ve güven değeriyle çizilir.
- **Model yoksa** uygulama kural tabanlı motorla çalışır ve bunu açıkça yazar. YOLO kullanılmış gibi görünmez.
- **JSON raporu:** `summary.engine`, `yolo.state` ve `yolo.conf` alanlarını içerir.

## 7. Sonuçlar

Tam tablolar `docs/SONUC_TABLOLARI.md` dosyasındadır. Ham dosyalar `results/*.csv` ve `results/summary.json`'dır.

### 7.1 Tespit (bağımsız sentetik test, 30 sayfa × 6 koşul, IoU ≥ 0,5)

- **mAP50 = 0,975, mAP50-95 = 0,798** (tüm koşullar).
- **En kötü koşul eğik görüntüdür:** mAP50-95 0,761. Kutular döndürülmüş dikdörtgenin dış kutusu olduğu için IoU düşüyor.
- **En zayıf sınıflar (AP50-95):**
  - uzatma noktası 0,52
  - ölçü çizgisi 0,60
  - birlik sus 0,63
  - ikilik sus 0,64

  Bunlar çok küçük ya da ince semboller veya birbirine benzeyen sınıflar. Birlik sus ile ikilik sus yalnız porte çizgisine göre konumlarıyla ayrılır.

### 7.2 Güven eşiği karşılaştırması (tüm koşullar, tüm sınıflar)

| Eşik | Precision | Recall | F1 |
|---|---|---|---|
| 0,10 | 0,965 | 0,994 | 0,979 |
| **0,25** | 0,980 | 0,993 | 0,986 |
| 0,40 | 0,986 | 0,990 | **0,988** |
| 0,50 | 0,989 | 0,985 | 0,987 |
| 0,70 | 0,993 | 0,949 | 0,971 |

- F1, 0,25–0,50 arasında neredeyse düzdür.
- Uygulama **0,25** kullanır. Okumada kaçan sembol (recall), fazladan sembolden daha pahalıdır: fazlalık ölçü denetiminde görünür ve inceleme listesine düşer.
- 0,70'te recall 0,949'a düşer.
- Sınıf bazında: 0,25 eşiğinde birlik susun precision değeri 0,77'dir. Bu sınıfta yanlış alarm fazladır.

### 7.3 Uçtan uca okuma (sentetik test, eşik 0,25)

**Ölçütler:**

- *Nota recall / precision:* perde (MIDI) eşleşmesi. Okunan ve referans nota dizileri düzenleme uzaklığıyla hizalanır.
- *Süre doğru:* eşleşen notalarda sürenin doğru olma oranı.
- *Ölçü tamam:* vuruşu tutan ölçülerin oranı.

**Bu ölçütler gerçek etiketlere karşı hesaplanır.** İki motorun bulduğu sayıları birbiriyle karşılaştırmak doğruluk ölçümü olarak kullanılmadı.

| Koşul | YOLO + işlem: nota recall | Süre | Ölçü | Kural tabanlı: nota recall | Süre | Ölçü |
|---|---|---|---|---|---|---|
| Temiz | 95,0 | 98,0 | 90,4 | 68,3 | 63,3 | 33,9 |
| JPEG | 95,2 | 98,0 | 89,7 | 71,8 | 65,3 | 33,0 |
| Bulanık | 95,4 | 85,2 | 70,1 | 53,0 | 63,7 | 26,5 |
| Gürültü | 95,6 | 97,9 | 88,4 | 68,0 | 62,8 | 33,3 |
| Düşük çözünürlük | 95,3 | 85,3 | 69,4 | 54,9 | 64,0 | 26,1 |
| Eğik | 94,7 | 94,9 | 82,6 | 64,5 | 66,4 | 29,5 |

- **Uçtan uca tam doğru okunan sayfa çok az:** YOLO ile 30 sayfadan 1'i (temiz, JPEG, gürültü, eğik koşullarında), kural tabanlı motorla hiçbiri. Kalan sayfaların her birinde en az bir süre ya da perde hatası var.
- Kural tabanlı motor gerçek görsellere göre ayarlanmıştı. Leipzig dizgisinde zayıf kalıyor, bu yüzden bu tablodaki fark **dağılım içi** bir karşılaştırmadır. YOLO aynı dağılımdan veriyle eğitildi.

### 7.4 Gerçek görseller (eğitimde kullanılmadı)

| Görsel | Referans | YOLO + işlem | Kural tabanlı |
|---|---|---|---|
| Ali Babanın Çiftliği | perde + süre, elle | perde %100, süre %100, ölçü 10/10 | aynı |
| Kolay Değildir (9 satır) | solfej perde sınıfı | perde %99,5, **ölçü %75,0** | perde %100, ölçü %100 |
| Piyano (Duman) | referans yok | ölçü %66,7 | ölçü %29,2 |

- **Kolay Değildir sayfasında YOLO motoru kural tabanlı motordan kötüdür.**
  - Bazı bayraklar ve uzatma noktaları kaçıyor; birkaç sus ve ölçü çizgisi eksik.
  - "notanehri" logosu %50 güvenle sol anahtarı sanıldı; porte dışında olduğu için okumaya girmedi.
  - Sebep sentetik ve gerçek dizgi arasındaki farktır (alan kayması).
- Piyano sayfasında yalnız ölçü denetimi var. Bu bir doğruluk ölçümü **değildir**; vuruşu tutan ölçü yanlış notalarla da tutabilir.
- Gerçek görsel sayısı 3'tür. Genelleme iddiası için **yetersizdir**.

### 7.5 Süre / FPS

Ölçüm: 2 çekirdekli CPU, GPU yok, 180 sentetik sayfa.

| Ölçüm | Süre | Hız |
|---|---|---|
| YOLO tespiti (ortalama 7 karo + NMS) | **709 ms** | **1,41 sayfa/sn** |
| Uçtan uca okuma, YOLO motoru | 1874 ms | 0,53 sayfa/sn |
| Uçtan uca okuma, kural tabanlı | 830 ms | 1,21 sayfa/sn |

Gerçek görsellerde süre 1,2–4,1 sn'dir; sayfa büyüdükçe karo sayısı artar.

### 7.6 İyi ve kötü örnekler (`results/examples/`)

- **`*_en_iyi_p2026145.png`:** her koşulda en iyi sayfa. Gri: referans, yeşil: doğru tespit, kırmızı: yanlış tespit.
- **`*_en_kotu_p2026120.png`:** bazı portelerde donanım −2 yerine −3 okundu. Porte başında fazladan bir ♭ donanıma sayıldı; büyük olasılıkla ilk notanın değiştirme işareti. Sonuçta o portedeki bütün perdeler kaydı. Tek bir işaret hatasının pek çok notayı etkilediği bir hata türüdür.
- **`dusuk_coz_en_kotu_p2026136.png`:** 11 onaltılık nota sekizlik okundu; çözünürlük düşünce iki kiriş katmanı birleşiyor.
- **`gercek_*_yolo.png`:** gerçek görsellerde YOLO kutuları. Kolay Değildir sayfasında logo yanlış alarmı görülüyor.

## 8. Sınırlılıklar

- **El yazısı nota desteklenmez ve sınanmadı.** Kamera fotoğrafı (perspektif, kıvrık sayfa, gölge) da sınanmadı. Eğim düzeltmesi yalnız küçük düzlem içi dönmeyi (≤2°) düzeltir.
- **Eğitim verisi tamamen sentetiktir** ve tek yazı tipindendir. Gerçek görüntülerde başarım düşer (7.4).
- **Model kısa eğitildi** (15 epoch, CPU) ve doymadı.
- Tekrar işaretleri, volta, triole, 32'lik, süsleme ve çok sesli porte için YOLO sınıfı yok. Tekrar ve volta türleri geometriden alınır.
- Bulanık ve düşük çözünürlüklü görüntüde kiriş sayımı zayıf. Kahin deneyinde de süre doğruluğu %86'da kalıyor.
- Gerçek görsel referansları küçük (3 sayfa) ve elle yazılmış.

## 9. Lisanslar

- **Ultralytics YOLO:** AGPL-3.0. Onunla eğitilen ağırlıklar da AGPL-3.0 kapsamındadır. Ders projesi olarak açık paylaşım uygundur.
- **Verovio:** LGPL-3.0, atıf gerekir.
- **Leipzig yazı tipi:** SIL OFL 1.1.
- **cairosvg:** LGPL-3.0-or-later.
- **`tests/data`:** lisansı bilinmiyor. Yalnız değerlendirme için kullanıldı; yayımlamadan önce kaldırılmalı veya izin alınmalı.
