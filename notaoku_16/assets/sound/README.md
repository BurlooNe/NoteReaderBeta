# Ses kaynağı: GeneralUser GS v2.0.3

| | |
|---|---|
| Dosya | `GeneralUser-GS.sf2` (32,3 MB, SoundFont 2) |
| Yazar | S. Christian Collins |
| Kaynak | https://www.schristiancollins.com/generaluser (GitHub: mrbumpy409/GeneralUser-GS) |
| Sürüm | 2.0.3 |
| Lisans | `GeneralUser-GS-LICENSE.txt` |

**Lisans kapsamı:**
- Bu ses bankası, kişisel ya da ticari müzik üretiminde kısıtlamasız kullanılabilir. Yazılım projelerinde kullanılmasına ve paketin uyarlanmasına izin verilir.
- Yazar, örneklerin bir kısmının internetteki başka ücretsiz ses bankalarından alındığını yazıyor. Hiçbirinin ticari paketlerden olmadığını, ama hepsinin kaynağından %100 emin olamadığını da belirtiyor (lisans metninde). Ders projesi ve ticari olmayan kullanım için bu bir sorun oluşturmaz. Ticari bir ürün için lisans metni ayrıca değerlendirilmelidir.
- Yazarın isteği: dosya web'de paylaşılacaksa onun indirme bağlantısına doğrudan bağlantı verilmemeli, yerel kopya sunulmalı. NotaOku dosyayı pakette yerel kopya olarak taşır.

**Çalışma anında hiçbir şey indirilmez:** dosya paketle birlikte gelir, uygulama tamamen çevrimdışı çalar.

## Çalıcılar

| Çalıcı | Lisans | Kurulum | Not |
|---|---|---|---|
| tinysoundfont 0.3.7 | MIT | `pip install --no-deps tinysoundfont`; başlatıcı kendisi dener | Hazır paketleri Python 3.7–3.12 için var (macOS arm64, Windows, Linux). `--no-deps` kullanılır, çünkü paket gereksiz yere pyaudio ister. |
| `backend/sf2.py` (yerleşik) | proje kodu | yalnız numpy gerekir | Aynı örnekleri çalar. Modülasyon zarfı, LFO, koro ve yankı yoktur. |

Uygulama hangi çalıcının kullanıldığını Kaydet sekmesinde ve enstrüman kutusunun ipucunda yazar.

## Enstrümanlar (General MIDI program numarası)

| Enstrüman | Program |
|---|---|
| Piyano | 0 |
| Elektrikli piyano | 4 |
| Klasik gitar | 24 |
| Keman | 40 |
| Viyolonsel | 42 |
| Flüt | 73 |
| Klarnet | 71 |
| Akordeon | 21 |
| Kilise orgu | 19 |
| Marimba | 12 |

**WAV ve MIDI farkı:**
- WAV bu ses bankasıyla üretilir.
- MIDI dosyasına yalnız program numarası yazılır. MIDI'yi açan program kendi ses bankasıyla çalar: aynı enstrüman olur ama tını farklı olabilir. Bu, MIDI biçiminin bir sınırıdır.
