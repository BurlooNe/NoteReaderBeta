## Eğitim (runs/omr/results.csv)

| epoch | süre (dk, toplam) | box loss | cls loss | val P | val R | val mAP50 | val mAP50-95 |
|---|---|---|---|---|---|---|---|
| 1 | 5.8 | 1.368 | 2.577 | 0.609 | 0.382 | 0.387 | 0.285 |
| 2 | 12.0 | 0.952 | 0.806 | 0.754 | 0.816 | 0.842 | 0.619 |
| 3 | 17.9 | 0.869 | 0.611 | 0.883 | 0.888 | 0.906 | 0.706 |
| 4 | 23.4 | 0.826 | 0.554 | 0.907 | 0.902 | 0.928 | 0.731 |
| 5 | 28.8 | 0.803 | 0.520 | 0.920 | 0.919 | 0.939 | 0.762 |
| 6 | 34.3 | 0.792 | 0.499 | 0.927 | 0.920 | 0.943 | 0.771 |
| 7 | 39.8 | 0.774 | 0.478 | 0.930 | 0.929 | 0.950 | 0.779 |
| 8 | 45.4 | 0.748 | 0.464 | 0.945 | 0.936 | 0.956 | 0.784 |
| 9 | 51.1 | 0.753 | 0.455 | 0.930 | 0.949 | 0.955 | 0.792 |
| 10 | 57.0 | 0.741 | 0.450 | 0.941 | 0.947 | 0.958 | 0.776 |
| 11 | 62.7 | 0.727 | 0.439 | 0.945 | 0.943 | 0.963 | 0.805 |
| 12 | 68.5 | 0.719 | 0.434 | 0.951 | 0.947 | 0.963 | 0.805 |
| 13 | 74.5 | 0.695 | 0.414 | 0.945 | 0.953 | 0.965 | 0.808 |
| 14 | 80.6 | 0.686 | 0.412 | 0.955 | 0.952 | 0.966 | 0.809 |
| 15 | 86.4 | 0.681 | 0.406 | 0.958 | 0.950 | 0.966 | 0.812 |

## Tespit: koşullara göre mAP (bağımsız sentetik test, 30 sayfa × 6 koşul)

| koşul | mAP50 | mAP50-95 |
|---|---|---|
| temiz | 0.977 | 0.817 |
| jpeg | 0.976 | 0.805 |
| bulanik | 0.979 | 0.813 |
| gurultu | 0.972 | 0.810 |
| dusuk_coz | 0.979 | 0.814 |
| egik | 0.972 | 0.761 |
| HEPSI | 0.975 | 0.798 |

## Tespit: sınıf bazında AP (tüm koşullar)

| sınıf | referans | AP50 | AP50-95 |
|---|---|---|---|
| notehead_filled | 12672 | 0.994 | 0.860 |
| notehead_half | 750 | 0.984 | 0.796 |
| notehead_whole | 144 | 0.978 | 0.825 |
| rest_whole | 210 | 0.852 | 0.631 |
| rest_half | 168 | 0.917 | 0.643 |
| rest_quarter | 258 | 1.000 | 0.875 |
| rest_eighth | 504 | 1.000 | 0.862 |
| rest_sixteenth | 504 | 1.000 | 0.896 |
| sharp | 1224 | 1.000 | 0.849 |
| flat | 876 | 1.000 | 0.834 |
| natural | 312 | 0.975 | 0.775 |
| clef_g | 660 | 0.977 | 0.959 |
| clef_f | 126 | 0.942 | 0.897 |
| barline | 3156 | 0.981 | 0.599 |
| aug_dot | 936 | 0.967 | 0.521 |
| flag_8th | 684 | 1.000 | 0.873 |
| flag_16th | 204 | 1.000 | 0.871 |

## Güven eşiği karşılaştırması (tüm sınıflar, IoU ≥ 0,5)

| koşul | eşik | precision | recall | F1 | yanlış pozitif | kaçan |
|---|---|---|---|---|---|---|
| temiz | 0.1 | 0.967 | 0.994 | 0.980 | 134 | 25 |
| temiz | 0.25 | 0.979 | 0.993 | 0.986 | 83 | 28 |
| temiz | 0.4 | 0.986 | 0.991 | 0.988 | 57 | 34 |
| temiz | 0.5 | 0.988 | 0.986 | 0.987 | 48 | 55 |
| temiz | 0.7 | 0.994 | 0.947 | 0.970 | 24 | 205 |
| bulanik | 0.1 | 0.968 | 0.994 | 0.981 | 127 | 23 |
| bulanik | 0.25 | 0.983 | 0.993 | 0.988 | 68 | 27 |
| bulanik | 0.4 | 0.988 | 0.989 | 0.989 | 46 | 42 |
| bulanik | 0.5 | 0.991 | 0.981 | 0.986 | 36 | 73 |
| bulanik | 0.7 | 0.993 | 0.943 | 0.968 | 25 | 222 |
| dusuk_coz | 0.1 | 0.965 | 0.994 | 0.979 | 140 | 24 |
| dusuk_coz | 0.25 | 0.981 | 0.992 | 0.987 | 76 | 30 |
| dusuk_coz | 0.4 | 0.986 | 0.989 | 0.988 | 55 | 42 |
| dusuk_coz | 0.5 | 0.988 | 0.983 | 0.986 | 45 | 68 |
| dusuk_coz | 0.7 | 0.993 | 0.947 | 0.970 | 26 | 205 |
| egik | 0.1 | 0.968 | 0.994 | 0.981 | 128 | 25 |
| egik | 0.25 | 0.983 | 0.992 | 0.987 | 69 | 31 |
| egik | 0.4 | 0.986 | 0.990 | 0.988 | 56 | 40 |
| egik | 0.5 | 0.990 | 0.987 | 0.988 | 40 | 52 |
| egik | 0.7 | 0.993 | 0.952 | 0.972 | 27 | 187 |
| HEPSI | 0.1 | 0.965 | 0.994 | 0.979 | 836 | 148 |
| HEPSI | 0.25 | 0.980 | 0.993 | 0.986 | 478 | 174 |
| HEPSI | 0.4 | 0.986 | 0.990 | 0.988 | 337 | 233 |
| HEPSI | 0.5 | 0.989 | 0.985 | 0.987 | 268 | 354 |
| HEPSI | 0.7 | 0.993 | 0.949 | 0.971 | 154 | 1189 |

## Sınıf bazında eşik etkisi (tüm koşullar): az örnekli ve küçük sınıflar

| sınıf | eşik | precision | recall |
|---|---|---|---|
| rest_whole | 0.1 | 0.735 | 0.952 |
| rest_half | 0.1 | 0.780 | 0.952 |
| barline | 0.1 | 0.929 | 0.990 |
| aug_dot | 0.1 | 0.915 | 0.986 |
| rest_whole | 0.25 | 0.773 | 0.943 |
| rest_half | 0.25 | 0.824 | 0.946 |
| barline | 0.25 | 0.968 | 0.989 |
| aug_dot | 0.25 | 0.957 | 0.966 |
| rest_whole | 0.5 | 0.805 | 0.867 |
| rest_half | 0.5 | 0.855 | 0.875 |
| barline | 0.5 | 0.988 | 0.963 |
| aug_dot | 0.5 | 0.966 | 0.906 |
| rest_whole | 0.7 | 0.892 | 0.509 |
| rest_half | 0.7 | 0.959 | 0.554 |
| barline | 0.7 | 0.990 | 0.789 |
| aug_dot | 0.7 | 0.973 | 0.769 |

## Uçtan uca okuma (sentetik test; uygulama eşiği 0.25)

nota recall/precision: perde (MIDI) eşleşmesi, düzenleme uzaklığı hizalamasıyla; süre: eşleşen notalarda süre doğru; ölçü: vuruşu tutan ölçü oranı.

| koşul | motor | nota recall | nota precision | süre doğru | ölçü tamam | sayfa süresi (ms) |
|---|---|---|---|---|---|---|
| temiz | YOLO + işlem | 95.0 | 94.8 | 98.0 | 90.4 | 1946 |
| temiz | kural tabanlı | 68.3 | 79.1 | 63.3 | 33.9 | 855 |
| temiz | kahin (etiket=tespit) | 99.4 | 99.6 | 97.9 | 90.7 | 1142 |
| jpeg | YOLO + işlem | 95.2 | 94.9 | 98.0 | 89.7 | 1881 |
| jpeg | kural tabanlı | 71.8 | 81.9 | 65.3 | 33.0 | 811 |
| jpeg | kahin (etiket=tespit) | 99.4 | 99.6 | 97.9 | 91.1 | 1104 |
| bulanik | YOLO + işlem | 95.4 | 95.5 | 85.2 | 70.1 | 1884 |
| bulanik | kural tabanlı | 53.0 | 52.3 | 63.7 | 26.5 | 858 |
| bulanik | kahin (etiket=tespit) | 99.4 | 99.6 | 85.6 | 71.4 | 1345 |
| gurultu | YOLO + işlem | 95.6 | 95.4 | 97.9 | 88.4 | 1753 |
| gurultu | kural tabanlı | 68.0 | 79.3 | 62.8 | 33.3 | 765 |
| gurultu | kahin (etiket=tespit) | 99.4 | 99.6 | 97.7 | 90.2 | 1285 |
| dusuk_coz | YOLO + işlem | 95.3 | 95.4 | 85.3 | 69.4 | 1931 |
| dusuk_coz | kural tabanlı | 54.9 | 54.5 | 64.0 | 26.1 | 885 |
| dusuk_coz | kahin (etiket=tespit) | 99.4 | 99.6 | 85.9 | 71.3 | 1343 |
| egik | YOLO + işlem | 94.7 | 94.8 | 94.9 | 82.6 | 1846 |
| egik | kural tabanlı | 64.5 | 69.5 | 66.4 | 29.5 | 803 |
| egik | kahin (etiket=tespit) | 96.4 | 96.7 | 94.8 | 84.0 | 1112 |

## Gerçek görseller (eğitimde kullanılmadı; lisansı belirsiz, yalnız değerlendirme)

| görsel | referans | motor | nota recall | nota precision | süre doğru | ölçü tamam | süre (ms) |
|---|---|---|---|---|---|---|---|
| ali_baba.jpeg | nota+süre | yolo | 100.0 | 100.0 | 100.0 | 100.0 | 1205 |
| ali_baba.jpeg | nota+süre | klasik | 100.0 | 100.0 | 100.0 | 100.0 | 397 |
| kolay_degildir.jpg | solfej (oktavsız perde) | yolo | 99.5 | 100.0 | – | 75.0 | 3646 |
| kolay_degildir.jpg | solfej (oktavsız perde) | klasik | 100.0 | 100.0 | – | 100.0 | 1759 |
| piyano_duman.jpeg | yok (yalnız ölçü denetimi) | yolo | – | – | – | 66.7 | 3740 |
| piyano_duman.jpeg | yok (yalnız ölçü denetimi) | klasik | – | – | – | 29.2 | 1843 |

## Süre / FPS

Donanım: Intel(R) Xeon(R) Processor @ 2.10GHz, 2 çekirdek, GPU yok, torch iş parçacığı 1.

| ölçüm | değer |
|---|---|
| YOLO tespiti, sayfa başına (ölçek + 7 karo + NMS) | 743 ms (1.35 sayfa/sn) |
| Uçtan uca okuma, YOLO motoru | 1874 ms (0.53 sayfa/sn) |
| Uçtan uca okuma, kural tabanlı | 830 ms (1.21 sayfa/sn) |

