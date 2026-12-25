# NotaOku — ekrandaki notaları müziğe çeviren masaüstü uygulaması

## Başlatma (masaüstü uygulaması — tarayıcı gerekmez)
* **macOS:** `NotaOku.command` dosyasına çift tıkla. (İlk seferde «tanımlanamayan geliştirici» uyarısı çıkarsa sağ tık › Aç.)
* **Windows:** `NotaOku.bat` dosyasına çift tıkla.
* **Terminalden:** proje klasöründe `python3 NotaOku.py`

İlk açılışta proje klasöründe `.venv` ortamı kurulur ve paketler yüklenir (birkaç dakika, internet gerekir);
sonraki açılışlarda uygulama doğrudan açılır. Paketleri yeniden kurmak için: `python3 NotaOku.py --kur`.
**YOLO motoru** için bir kez `python3 NotaOku.py --yolo` çalıştır (ultralytics + PyTorch kurulur); `models/omr.pt` pakette gelir.
Kurulmazsa uygulama kural tabanlı motorla açılır ve bunu alt çubukta yazar.
Gerekli: Python 3.9–3.13 (önerilen 3.12 / 3.13). macOS'ta ekran taraması için Sistem Ayarları › Gizlilik ve Güvenlik ›
Ekran Kaydı bölümünde Terminal'e izin verilmeli.

> `uvicorn backend.server:app` komutu **eski web sürümünü** tarayıcıda açar; yeni arayüz orada değildir.

* **Ekranı tara**: ekrandaki (tüm monitörler) partisyonları bulur; her pencere/sayfa ayrı bir *eser* olur.
* **Otomatik izle**: her N saniyede ekranı tarar; yeni açılan eserleri otomatik kaydeder (aynı eser tekrar kaydedilmez).
* Her eser için: `.mid` (sağ/sol el ayrı iz, tekrar ve voltalar açılmış), `.wav`, işaretli `.png`, `.json` rapor.
* Windows .exe: `build_exe.bat` (PyInstaller).
* Not: `PySide6` tam paketi gerekir (uygulama içi «Çal» için QtMultimedia). Yalnız `PySide6-Essentials` kuruluysa ses dosyası sistem oynatıcısında açılır.

### Ekran düzeni ve iş akışı
| Bölge | Ne işe yarar |
|---|---|
| Üst çubuk | Kaynak (Ekranı tara · Görsel aç · Panodan · Otomatik izle), Geri al / Yinele, **Kaydet** |
| Sol: Eserler | Ekranda bulunan her nota sayfası; durum: «n yere bakılmalı» / «hazır» / «kaydedildi». Kutucukla birleştir, çıkar |
| Orta: sayfa | Görüntü + **canlı çizim katmanı** (hazır resim değil; her düzeltmede yeniden kurulur). Araçlar: Seç · Nota ekle · Sil, Katmanlar, yakınlık |
| Orta alt: dinle | 1. satır: **Çal / Duraklat / Devam et**, Durdur, Başa al, süre, Tempo, **Enstrüman** + Dinle (önizleme). 2. satır: **Ölçü** (otomatik = sayfadaki ölçü hanesi; elle değiştirilebilir) ve kaynağı, ölçü şeridi (kırmızı = vuruşu tutmayan ölçü; tıkla → git, çalarken oraya atlar) |
| Sağ: İncele | Güven eşiği + güven dağılımı, **eşiğin altındaki semboller ve tutmayan ölçüler**: Göster · Onayla · Sil. Altta seçili sembol: perde ▲▼, ♯ ♭ ♮, süre, noktalı |
| Sağ: Kaydet / Analiz | Biçimler, klasör · sınıf sayıları, güven, ölçü denetimi, analiz süresi / FPS (rapor için) |

Renkler yalnız anlam taşır: **yeşil** okundu/onaylandı · **terakota** bakılmalı · **kobalt** elle düzeltildi/eklendi · **sarı vurgu** «Göster» ile seçilen.
Palet: kum/parşömen yüzeyler, koyu sepya metin; **gri yok**. Bütün renkler `app/theme.py`'de; `tests/test_no_gray.py` kaynakta ve ekran
görüntüsünde gri arar, metin/zemin kontrastlarını (WCAG) ölçer.

### Kamera
* Üst çubukta ve açılış ekranında **Kamera** (Ctrl/⌘+K): canlı önizleme, kamera seçimi, «Kareyi al ve oku» (Boşluk).
* «Sayfa kenarlarını bul ve düzleştir» açıkken sayfanın 4 köşesi bulunup perspektif düzeltilir (`backend/camera.py`).
* macOS ilk açılışta kamera izni ister (Terminal için). Kıvrık sayfa, güçlü gölge, bulanık çekim düzeltilmez;
  kamera karesi ekran görüntüsünden daha zayıf okunur.

### Ses, enstrüman ve çalma eşzamanlaması
* Ses: **GeneralUser GS** SoundFont'u ile gerçek örneklenmiş enstrüman sesleri (`assets/sound/`, lisans ve ayrıntı: `assets/sound/README.md`).
  Pakette gelir, internetten bir şey indirilmez. Çalıcı: tinysoundfont (varsa) ya da yerleşik `backend/sf2.py`.
* Enstrüman alttaki çubukta ve Kaydet sekmesinde (ikisi aynı seçim). Çalma, Dinle önizlemesi, kaydedilen **WAV** bu enstrümanla;
  **MIDI**'ye enstrümanın GM program numarası yazılır (MIDI ses taşımaz, açan program kendi sesiyle çalar).
* Eşzamanlama: görüntüdeki vurgulama, ayrı bir saatle değil **ses oynatıcısının gerçek konumuyla** ilerler (`backend/playback.Timeline`;
  WAV aynı zaman çizelgesinden, başta sessizlik olmadan üretilir). Duraklat/devam, başa al, ölçüye atla, çalarken tempo/enstrüman
  değiştirme sesi ve vurgulamayı birlikte taşır. `tests/test_play_sync.py` bunu ölçer.

Kısayollar: `Ctrl/⌘+R` tara · `Ctrl/⌘+O` aç · `Ctrl/⌘+S` kaydet · `Ctrl/⌘+Z` geri al · `V` seç · `N` nota ekle · `D` sil aracı ·
`J`/`K` sonraki/önceki inceleme öğesi · `G` göster · `Enter` onayla (ve sıradakine geç) · `Delete` sil · `↑`/`↓` perde · `Boşluk` çal/duraklat · `Ctrl/⌘+0` sığdır · `Esc` bırak.

### Güven nasıl hesaplanıyor
güven = baş şekli (oval şablona uyum) × perde netliği (tam porte taramasında seçilen perdenin komşu perdeye üstünlüğü)
→ ölçü vuruşu tutuyorsa bağlam kanıtıyla artırılır. Baş çizgi ile aralık arasında kalsa bile tarama perdeyi açıkça
ayırıyorsa güven düşmez; yalnız gerçekten belirsiz semboller incelemeye düşer.

## YOLO: projede nerede ve nasıl kullanılıyor

Ayrıntılı rapor ve ölçüm sonuçları: **`docs/RAPOR.md`**. Veri setinin kaynağı, lisansı ve bölünmesi: **`datasets/README.md`**.

```
görüntü → prepare (ölçekle, porte eğimini düzelt, porteleri bul)
        → YOLO11n sembol tespiti (sayfa d=12 px'e ölçeklenir, 640×640 karolar, sınıf bazlı NMS)   backend/yolo_adapter.py
        → YOLO çıktısı üzerinde projeye özgü işlem                                                backend/yolo_reader.py
             kutu → porte ataması → perde (başın porte çizgilerine göre konumu) → anahtar/donanım
             → sap ve kiriş geometrisi (süre) + bayrak/nokta kutuları → akor → ♯♭♮'nin ölçü içinde uygulanması
             → bağ → ölçü toplamı denetimi
        → düzenleme, çalma, MIDI/WAV
```

* **Görev:** nesne tespiti (detection), segmentasyon değil.
  * Okuma için gereken şey her sembolün sınıfı ve konumudur. Perde başın merkezinden, süre sınıftan ve geometriden bulunur.
  * Piksel maskesi ek bilgi vermez; üstelik maske etiketi üretmek ve modeli eğitmek CPU'da çok daha pahalıdır.
* **Model:** `yolo11n.pt`'den (COCO ön eğitimli, Ultralytics) ince ayar; 17 sınıf (`backend/omr_classes.py`). Ağırlık: `models/omr.pt`.
* **Durum her zaman görünür:**
  * Arayüzde alt çubuk "Motor: YOLO · eşik 0,25" ya da "Motor: kural tabanlı (YOLO modeli yok)" gösterir.
  * Analiz sekmesinde YOLO durumu yazar: etkin / model bekliyor / kütüphane yok / hata.
  * `.json` raporunda `engine` ve `yolo.state` alanları vardır.
  * Model veya `ultralytics` yoksa uygulama **kural tabanlı motorla** çalışır ve bunu açıkça yazar.
* **Analiz sekmesinde:**
  * Motor seçimi: Otomatik / YOLO / Kural tabanlı.
  * **YOLO güven eşiği** kaydırıcısı: model yeniden çalışmaz; ham tespitler yeni eşikle yeniden okunur.
  * **Eşikleri karşılaştır** (0,10–0,70): yalnız sayıları gösterir. Doğruluk için referans etiket gerekir.
  * Katmanlar › "YOLO kutuları": sınıf adı ve güven değeriyle.

### Adımlar
```
pip install -r requirements-train.txt                      # ultralytics, verovio, cairosvg
python -m tools.synth_dataset --train 100 --val 20 --test 30 --seed 2026   # veri (≈10 dk)
python -m tools.train_yolo datasets/synth/data.yaml --epochs 15 --device cpu --install   # eğitim → models/omr.pt
python -m tools.train_yolo datasets/synth/data.yaml --resume                               # yarıda kalırsa
python -m tools.evaluate datasets/synth --out results --real          # tespit P/R/F1 (5 eşik), AP, uçtan uca okuma, süre/FPS, örnekler
python -m tools.evaluate datasets/synth --out results/oracle --oracle # okuyucunun üst sınırı (etiketler = kusursuz tespit)
python -m tools.export_yolo_labels KLASÖR prelabels/                  # yalnız ÖN etiket; insan doğrulaması gerekir
```
GPU varsa `--device 0`, daha çok epoch ve daha çok sayfa önerilir.

Lisans notu: Ultralytics (kod ve onunla eğitilen ağırlıklar) AGPL-3.0'dır. Ders projesi olarak açık kaynak paylaşım uygundur; kapalı/ticari dağıtım için Ultralytics kurumsal lisansı gerekir.

---
## Web sürümü (eski, tarayıcıda açılır; yeni arayüz değil)

    pip install -r requirements.txt
    uvicorn backend.server:app --reload      # http://localhost:8000

Web sürümü de `analyze_image` kullanır, yani motor seçimi `OMR_ENGINE` (auto | yolo | klasik) ve `OMR_CONF` ortam değişkenleriyle yapılır.

## Satır okuma (backend/rowreader.py)
Her porte soldan sağa tek satır olarak okunur; leke aramaz:
1. başlık (anahtar + donanım Sib/Fa# … + ölçü hanesi) atlanır, donanım okunur ve notalara uygulanır
2. ölçü çizgileri, çift/son çizgi, tekrar işaretleri (:|| ve ||:) ve 1./2. volta parantezleri bulunur
3. her **sap** bulunur, ucundaki baş elips eşlemesiyle yerleştirilir (dolu/boş gri tonla ayrılır) → nota baş+sap+kiriş/bayrak+nokta olarak bir bütün
4. süre: içi boş = 2, kiriş sayısı / bayrak sayısı (kiriş eğimli çizgi izlenerek bulunur, aynı kirişteki notalar aynı süreyi alır), nokta = ×1.5
5. sus işaretleri (bütün/yarım/çeyrek/sekizlik) kalan sembollerden çıkarılır
6. her şey x'e göre tek olay listesine girer; ölçü toplamları vuruşla karşılaştırılır (anakruz hariç) ve arayüzde uyarı olarak gösterilir

Çalma ve MIDI: tekrar (:||) ve voltalar açılarak çalınır.

Piyano/büyük porte: 2'li sistemler (üst Sol + alt Fa) otomatik gruplanır ve çalınırken aynı anda çalar; Fa anahtarı, akor (aynı sapta birden çok baş) ve sapsız bütün nota okunur.

Bilinen sınırlar: el yazısı ve kamera fotoğrafı (perspektif, kıvrık sayfa) desteklenmez ve sınanmadı. Piyano görseli ( `tests/data/piyano_duman.jpeg`: 1. sistem üst porte tam doğru, bas porteler ve bazı ölçüler hâlâ hatalı; ölçü denetimi uyarır): porte aralığı <~3 px olan çok küçük görseller, ağır JPEG sıkıştırma/gürültü, sonradan gelen geçici bemol/diyez/natürel (yalnız donanım uygulanır), akorlar ve bağ/ligatür henüz yok.
Test: `python -m tests.regression_test` (örnek görselde 39 nota, 2 sus, 10 ölçü birebir doğrulanır).

## Mimari
- `backend/detect.py`: `prepare` (ölçek, eğim düzeltme, porte), `analyze_image` (motor seçimi, YOLO durumu), `rethreshold`
- `backend/rowreader.py`: kural tabanlı okuyucu ve ortak geometri (perde, sap, kiriş, bağ, ölçü denetimi)
- `backend/yolo_adapter.py`: YOLO yükleme/durum, karolu sayfa tespiti, NMS
- `backend/yolo_reader.py`: YOLO kutularından nota/sus/ölçü olaylarına (projeye özgü işlem)
- `backend/omr_classes.py`: 17 sınıf; `tools/synth_dataset.py`, `tools/train_yolo.py`, `tools/evaluate.py`
- `app/`: PySide6 masaüstü arayüzü; `backend/server.py` + `frontend/`: eski web sürümü

## Testler

```
PYTHONPATH=. python tests/regression_test.py   # Ali Babanın Çiftliği
PYTHONPATH=. python tests/kolay_test.py        # Kolay Değildir 1-2. satır (♯ ♭ bütün nota)
PYTHONPATH=. python tests/synthetic_test.py
PYTHONPATH=. python tests/test_yolo_reader.py  # YOLO çıktısı işlemi, kahin tespitlerle (model gerekmez, datasets/synth gerekir)
PYTHONPATH=. python tests/test_screen_split.py
PYTHONPATH=. python tests/test_screen_page.py   # ekranda tek sayfa (3 boyut) tek eser, bütün porteler
PYTHONPATH=. python tests/test_editing.py      # düzeltme API'si
PYTHONPATH=. python tests/test_app_flow.py     # arayüz akışı (ekransız)
PYTHONPATH=. python tests/test_measures.py     # ölçü hanesi, öncü ölçü, elle ölçü seçimi, ölçekli eşik
PYTHONPATH=. python tests/test_play_sync.py    # WAV zamanlaması + vurgulamanın oynatıcı konumuna bağlılığı
PYTHONPATH=. python tests/test_no_gray.py      # gri yok + kontrast
python -m tools.measure_diag --engine yolo     # ölçü hatalarının aşama aşama dökümü (sentetik referansla)
python -m tools.scale_check                    # aynı görsel farklı porte boyutlarında
```

Önizleme çizimleri ince ve yarı saydamdır (yeşil: nota, turuncu: emin değil, mor: sus, mavi: ♯/♭/♮, kırmızı: ölçü çizgisi,
portenin altındaki koyu sarı parantez: aynı kirişe bağlı nota grubu, pembe yay: bağ).

## Porte nasıl okunuyor (yapısal okuma)

1. Porte çizgileri bulunur ve silinir; ♯/♭/♮ işaretleri ayrıca okunup silinir (sap sanılmasınlar).
   Portenin gerçek sağ ucu bulunur; sağındaki logo/yazı okunmaz.
2. **Tam porte taraması:** her perde satırı (çizgi ve aralık, ek çizgiler dahil) baştan sona şablonla taranır.
   Tarama çizgileri silinmemiş görüntüde yapılır, porte çizgisi satırları maskelenir; böylece çizginin üstüne oturan
   bütün nota da tam görülür. Her aday yapısal olarak doğrulanır (sus, ♯♭, ölçü çizgisi, sap gövdesi, ek çizgi kontrolü).
   Sap aramasının kaçırdığı başlar eklenir ve her başın perdesi komşu perdelerin puanıyla karşılaştırılarak düzeltilir.
3. Saplar bulunur; her sapın baş tarafı (yukarı/aşağı) denenir, sapın ucu söz yazısına değse bile gerçek ucu izlenir.
4. Kiriş, sapın ucundan yatay olarak **izlenir**; kirişin ulaştığı her sap aynı **gruba** girer (yalnız noktaya bakılmaz).
   İki sap arasında ikinci bir kiriş varsa 16'lık sayılır; porte çizgisine oturan kiriş parçaları birleştirilir.
5. Bağ yayları (tie) bulunur: aynı perdedeki iki komşu nota tek ses olarak çalınır (süreler toplanır).
   Farklı perdeleri bağlayan yay legato kabul edilir. Kirişli ve bağlı notalar MIDI'de boşluksuz çalar.
6. Ölçünün vuruşu **porte başındaki ölçü hanesinden okunur** (`backend/timesig.py`: rakamlar 5 SMuFL ve 3 metin yazı tipinden
   üretilmiş şablonlarla tanınır). Okunamazsa ya da okunan hane ölçü toplamlarıyla açıkça çelişirse ölçü toplamlarının en sık
   değerinden tahmin edilir; arayüz kaynağı yazar («sayfadan okundu» / «tahmin» / «elle seçildi»). C ve ¢ işaretleri okunmaz.
7. Ölçü toplamı vuruşla karşılaştırılır; uymayan ya da boş kalan ölçüler raporlanır ve önizlemede portenin üstünde turuncu şeritle
   gösterilir. Eksik ilk ölçü (öncü ölçü) ile onu tamamlayan son ölçü birlikte «tutuyor» sayılır.
