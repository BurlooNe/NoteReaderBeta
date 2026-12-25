# v16: ölçü okuma, gerçek enstrüman sesi, eşzamanlı çalma, gri içermeyen palet

Bütün sayılar bu sürümde çalıştırılan araçlardan alınmıştır. Komutlar her bölümde yazılıdır.

## 1. Ölçü hataları

### Bulunan kök nedenler

1. **Ölçü hanesi okunmuyordu.**
   - `rowreader.read_header` hane rakamlarını yalnız "donanım değil" diye atlıyordu.
   - Ölçünün vuruş sayısı `measure_report`'ta ölçü toplamlarının en sık değerinden **tahmin ediliyordu**.
   - Sentetik temiz testte (30 sayfa, referans hanesi biliniyor) kural tabanlı motorla tahmin **10 sayfada yanlıştı**: 4/4 yerine 3, 3/4 yerine 5 gibi. Sonuç: **22 doğru ölçü "tutmuyor"**, **14 yanlış ölçü "tutuyor"** gösteriliyordu.
   - Kaynak: `python -m tools.measure_diag --engine klasik` (değişiklik öncesi çıktı).
2. **Kirişli notalarda süre** (YOLO motoru; asıl hata kaynağı). Kahin deneyinde, yani etiketler kusursuz tespit kabul edildiğinde de aynı hatalar vardı. Demek ki sorun tespitte değil, YOLO çıktısını yorumlayan geometrideydi. Ölçü hatalarının dağılımı:
   - **Onaltılık sekizlik okunuyordu (135 nota).**
     - Noktalı sekizlik + onaltılık gibi gruplarda onaltılığın ikinci kirişi sapın yanında kısa bir **kesik kiriştir**. Ölçüm noktaları buna ulaşmıyordu.
     - Ana kiriş ile ikinci kiriş arasından geçen porte çizgisi, iki kirişi **tek kalın parça** gibi birleştiriyordu.
   - **Sekizlik dörtlük okunuyordu (21 nota).** Kirişin bir uçtan izlendiği ama karşı nota için kiriş algılanmadığı çiftlerdi.
   - **Akor ikiye bölünüyordu.** Üçlü aralıklı noktalı ikilik akorda bir başa yandaki ♯'nin dikey çizgisi "sap" diye bağlanıyordu. Akor ikiye ayrılıyor ve ölçüye fazladan süre ekleniyordu.
3. **Ölçek bağımlılığı.**
   - `measure_report`'taki boş ölçü eşiği sabit **40 pikseldi**.
   - Porte aralığı 12'den büyük görüntüler (yakınlaştırılmış ekran, tek porte kırpımı) küçültülmüyordu. Sap izleme boşluğu, sütun mürekkep eşiği gibi okuyucu eşikleri d≈12'ye göre ayarlı.
   - Aynı Ali Baba kırpımı d=18'de anahtar/donanım bölgesini yanlış buluyor, hane okunamıyordu (`tools/scale_check.py` ve aşağıdaki ölçüm).
4. **Öncü ölçü.** Eksik ilk ölçüyü tamamlayan son ölçü "kısa" diye işaretleniyordu.

**Sembollerin yanlış ölçüye atanması:**
- Ölçü ataması x konumuna göre yapılıyor; ölçü çizgisi YOLO kutusunun merkezidir.
- Sentetik testte ölçü sayısı YOLO ile 29/30 sayfada doğru. Kahin deneyindeki ölçü bazlı hata dökümünde yanlış ölçüye atanmış sembol bulunmadı. Olay sayısı farkları akor bölünmesinden geliyordu ve düzeltildi.
- Kalan olay sayısı farkları birkaç ölçüde görülüyor; nedenleri ayrıca incelenmedi.

### Yapılan düzeltmeler

- **`backend/timesig.py` (yeni): ölçü hanesi okuma.**
  - Rakamlar porte çizgisi kesilmeden alınır ve porte ortasından ikiye bölünür.
  - Her rakam 274 şablonla karşılaştırılır. Şablonlar 5 SMuFL ve 3 metin yazı tipinden üretildi (`tools/build_timesig_templates.py`).
  - **Çapraz denetim:** okunan hane, ölçü toplamlarından çıkan tahminle açıkça çelişirse tahmin kullanılır ve bu durum yazılır.
  - Sonuç: `beats_source` ("ölçü hanesi" / "tahmin" / "kullanıcı") ve `meter`.
- **`backend/yolo_reader.py`:**
  - Sapa yakın kesik kiriş ölçümü eklendi.
  - Uzun kiriş parçası porte çizgisi satırlarından bölünüyor.
  - `link_lonely_beams` eklendi.
  - Akor sapı seçimi değişti: başın yanındaki en uzun sap seçiliyor ve akordaki bütün başlar bu sapı paylaşıyor.
- **`backend/rowreader.py`:**
  - Boş ölçü eşiği artık `3 × porte aralığı`.
  - Öncü ölçüyü tamamlayan son ölçü "tutuyor" sayılıyor.
- **`backend/detect.py`:**
  - Porte aralığı 16'dan büyükse görüntü 14'e küçültülüyor.
  - 12'ye küçültme denendi; Kolay Değildir'i ölçeklenmiş hâlde daha kötü okudu. 14 hedefli büyütme de denendi; sentetik sonuçları kötüleştirdi.
- **Arayüz ve düzenleme:**
  - Alt çubuğun 2. satırına **Ölçü** seçimi eklendi: Otomatik, 2/4 … 12/8. Seçimin kaynağı yanında yazar.
  - `editing.set_meter` ile ölçüler yeniden denetlenir. JSON raporu `meter` alanını içerir.

### Ölçümler

**Sentetik bağımsız test, temiz, 30 sayfa:**

| Ölçüt | Önce | Sonra |
|---|---|---|
| Ölçü hanesi doğru, kural tabanlı motor | 20/30 (tahmin) | 30/30 (okundu) |
| Ölçü hanesi doğru, YOLO motoru | 30/30 (tahmin) | 30/30 |
| Ölçü toplamı referansla aynı, YOLO (ölçü sayısı tutan 29 sayfada) | 360/504 (%71,4) | **455/504 (%90,3)** |
| Ölçü toplamı referansla aynı, kahin | 354/489 | 446/489 |
| Kural tabanlı: "tutuyor" deyip yanlış / "tutmuyor" deyip doğru | 14 / 22 | 3 / 0 |

Kural tabanlı motorun süre okuması değişmedi: ölçü toplamı 112/289.

**Bozulmuş koşullarda ölçü süresi doğru (30 sayfa):**

| Koşul | YOLO | Kural tabanlı |
|---|---|---|
| Bulanık | 30 | 28 |
| Düşük çözünürlük | 30 | 25 |
| Eğik | 30 | 27 |

Bozulmuş görüntüde hane rakamı bazen yanlış okunuyor (3 → 6/9). Çapraz denetim YOLO'da bunları yakalıyor. Kural tabanlı motorda ölçülerin kendisi güvenilmez olduğu için yakalayamıyor.

**Uçtan uca, YOLO motoru, `tools/evaluate.py`, vuruşu tutan ölçü oranı:**

| Koşul | Önce | Sonra |
|---|---|---|
| Temiz | %71,9 | %90,4 |
| JPEG | %72,1 | %89,7 |
| Gürültü | %72,3 | %88,4 |
| Eğik | %62,8 | %82,6 |
| Bulanık | %49,5 | %70,1 |
| Düşük çözünürlük | %49,3 | %69,4 |

Süre doğruluğu temizde %91,7'den %98,0'a çıktı.

**Gerçek görseller:**
- Ali Baba: iki motorda da 10/10, değişmedi.
- Kolay Değildir: kural tabanlı 48/48, değişmedi. **YOLO 37/48'den 36/48'e indi** (−1 ölçü).
- Üç gerçek görselin hepsinde ölçü hanesi **4/4 okundu**; görsellerde de 4/4 yazıyor.

**Ölçek (aynı görselin büyütülmüşleri, `/home/claude/dbg/scalecrop.py` ile):**
- Ali Baba, d=12–13,5 arasında: YOLO ile her ölçekte 10/10. Kural tabanlı motorla en büyükte 8/9.
- Kolay Değildir, kural tabanlı: d=12'de 48/48, büyütülmüş sürümlerde 43/48.
- Kolay Değildir, YOLO: d=12'de 36/48, büyütülmüşlerde 41–45/48.
- **Okuma hâlâ ölçeğe duyarlı.** Kural tabanlı motor bu görsel üzerinde d=12'ye ayarlanmıştı.

### Giderilemeyenler ve gerekenler

- **C / ¢ ölçü hanesi okunmuyor.** Tahmine düşer; kullanıcı Ölçü kutusundan seçebilir. Çözmek için C/¢ içeren örnekler ve şablon gerekir.
- **Bulanık ve düşük çözünürlükte kiriş katmanları birbirine karışıyor.** Kahin süre doğruluğu %86'da kalıyor. Gerekenler: kiriş için ayrı bir YOLO sınıfı ya da segmentasyon, ve gerçek bulanık taramalardan etiketli örnekler.
- **Tempo / ölçü değişikliği eser ortasında desteklenmiyor.** Tek hane bütün esere uygulanır.
- **Gerçek, etiketli sayfa sayısı 3.** Ölçek ve hane sonuçlarının genellenmesi için farklı yayınevlerinden, farklı boyutlarda en az birkaç düzine etiketli sayfa gerekir.

## 2. Ses

**Önce:** `exporter._note_wave`, 6 harmonikli sinüs toplamı ile 22 kHz mono yapay ses üretiyordu. Gerçek enstrüman örneği yoktu ve enstrüman seçilemiyordu.

**Sonra:**
- **`backend/sound.py`:** GeneralUser GS SoundFont'u ile 44,1 kHz stereo gerçek örneklenmiş sesler üretir.
- **Çalıcı:** tinysoundfont (MIT) ya da yerleşik `backend/sf2.py` (numpy).
  - İki çalıcı aynı notada aynı perdeyi verdi (C4 = 261 Hz tepe; keman ve flüt 2. harmonik 522–523 Hz).
  - Zarflar benzer: 0,2 sn'lik RMS dizileri birbirine yakın.
  - **Sesin kulağa nasıl geldiği bu ortamda dinlenemedi; bu konuda bir iddiada bulunmuyorum.**
- **Lisans ve ayrıntılar:** `assets/sound/README.md`.

## 3. Eşzamanlı çalma

### Kök nedenler (`app/main.py`, önceki `play_current` / `_play_tick`)

1. **Görsel ilerleme ses oynatıcısından bağımsızdı.** `QElapsedTimer`, `QSoundEffect.play()` çağrıldığı anda başlıyordu.
   - `QSoundEffect` dosyayı eşzamansız yükler ve konum bilgisi vermez. Yükleme ve ses çıkış gecikmesi kadar **görüntü sesin önünde** gidiyordu.
   - Bu ortamda Qt ortam oynatıcısında ölçülen başlama gecikmesi: 127 ms sonra konum 92 ms. Gerçek ses aygıtında gecikme daha büyük olabilir.
2. **Tempo değişince kaymaya başlıyordu.** Vurgulama her adımda tempo kutusunun **anlık** değerini kullanıyordu, WAV ise eski tempoyla üretilmişti. Çalarken tempo değiştirilince vurgulama ile ses birbirinden kopuyordu.
3. **Duraklatma ve konum değiştirme yoktu.** Yalnız baştan çal ya da durdur vardı.

### Düzeltmeler

- **`QMediaPlayer` + `QAudioOutput`:** vurgulama `player.position()`'a göre seçilir. Konum güncellemeleri arasındaki ≤250 ms, son bildirimden geçen süreyle doldurulur.
- **`backend/playback.Timeline`:** WAV ve vurgulama için tek zaman kaynağı. Tekrarlar, voltalar, bağlar, suslar ve aynı anda çalan porteler `sequence()`'tan gelir. WAV'ın başında sessizlik yoktur.
- **Yeni denetimler:** Duraklat / Devam et, Durdur, Başa al, ölçü şeridinden atlama.
- **Çalarken tempo ya da enstrüman değişince:** aynı vuruştan yeniden üretip sürer. Konum, ortam yüklendikten sonra verilir.
- **MIDI ve WAV aynı nota sürelerini kullanır:** `playback.sounding`.

### Doğrulama (`tests/test_play_sync.py`; bu ortamda ses aygıtı yok, Qt'nin ffmpeg arka ucu konumu ilerletiyor)

- **WAV'da nota başlangıçları:**
  - Sentetik süreler (birlikten onaltılığa, sus, noktalı), Ali Baba ve Kolay Değildir sınandı.
  - 60, 100 ve 160 vpd'de, iki çalıcıyla.
  - Zaman çizelgesinden sapma **en çok 0,11 ms**.
  - Yöntem: eser bir kez notayla, bir kez notasız üretilir; ilk ayrışan örnek o notanın başlangıcıdır.
- **Gerçek uygulamada vurgulama:** 60, 100 ve 160 vpd'de örneklerin %99–100'ünde oynatıcı konumuna göre beklenen notayla aynı (±60 ms).
- **Duraklat:** konum ve vurgulama sabit kalıyor.
- **Devam:** konum ilerliyor ve vurgulama uyumlu.
- **Başa al:** konum 185 ms'ye döndü.
- **Ölçü 6'ya atla:** beklenen vuruş 16,5, oynatıcının vuruşu 16,65.
- **Çalarken tempo 100 → 160:** vuruş 16,74'ten 17,21'e sürdü.
- **Enstrüman değişikliği:** çalma sürdü.
- **Durdur:** vurgulama temizlendi.
- **Sınanamayan:** gerçek hoparlör gecikmesi. Ses aygıtının ek gecikmesi (genelde 20–100 ms) vurgulamayı o kadar öne alabilir; oynatıcı bunu bildirmiyor.

## 4. Renkler

- Bütün renkler `app/theme.py`'de toplandı. Önceden 4 renk başka dosyalarda yazılıydı.
- Kum/parşömen yüzeyler ve **sepya** metin kullanılıyor.
  - Lacivert metin denendi: kum zeminle karışınca yazı kenarlarında **gri pikseller** oluşuyordu (%0,7). Aynı sıcak renk ailesine geçilince bu %0'a indi.
- Uygulamaya Qt paleti de verildi (`theme.palette()`). Menü, iletişim kutusu ve açılır liste gibi sistem varsayılanları da griye düşmez.
- **`tests/test_no_gray.py`:**
  - `app/*.py`'deki her renk HSV doygunluğu ≥ 0,12; `Qt.gray/black/white` yok.
  - 18 metin/zemin kontrastı WCAG ölçütünü geçiyor. Örnek: metin 11,7:1, ipucu 6,8:1, devre dışı 3,5:1.
  - Ekran görüntüsünde, nota görseli dışında doygunluğu 0,08'in altında kalan piksel oranı boş pencerede ve üç sekmede **%0,000**.
- **Kapsam dışı:**
  - Kullanıcının nota görseli kendisi siyah-beyazdır.
  - Dışa aktarılan işaretli PNG'nin renkleri değiştirilmedi.
  - Eski web sürümü (`frontend/index.html`) değiştirilmedi.
