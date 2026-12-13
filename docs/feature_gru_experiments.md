# FeatureGRU deneyleri

[Deney komutları, checkpoint raporları ve kurtarılamayan geçici araçlar](../scripts/experiments/README.md)

Bu belge, SUST-DDD geliştirme kümesinde dondurulmuş özelliklerle yapılan doğrulama, performans ve dört fold eğitim deneylerini kaydeder. Bağımsız test kümesi değerlendirilmedi. Yerel veri, cache, checkpoint ve çıktı dosyaları Git dışında tutulur. Çıktı bağlantıları, deneylerin bulunduğu çalışma alanından açılır.

## Cache doğrulaması

İki paket preprocessing raporundaki aynı **1.639** başarılı geliştirme klibini kapsıyor. Fold 0–3 validation sayıları **391, 471, 358, 419**. Video kimlikleri ve fold’lar eşleşti. Sürücü ve çekim grubu ayrıklığı metadata üzerinden kontrol edildi. Kalite nedeniyle çıkarılan 16 geliştirme klibi cache’lerde yer almıyor.

- **EfficientNet-B0.** Her NPY klip için 100 × 1280 float32 değer içeriyor. Üretici branch’indeki `6390e19` çıkarıcısı ImageNet-1K `IMAGENET1K_V1` ağırlıklarını donduruyor, eval ve no-grad altında sabit ImageNet kanal normalizasyonu uyguluyor ve classifier öncesi uzamsal global average pooling çıktısını alıyor. Fine-tuning yok. Yerel manifestin altı alanı ve 1.639 satır sırası çıkarıcıyla uyumlu. Eksik veya bozuk dosya, NaN veya sonsuz değer bulunmadı. [Üretici kaynak kodu](https://github.com/ilkinsoydas/driver-monitoring-system/blob/6390e1975205c03f20111ce7f498ebc26243f186/src/models/efficientnet_b0.py#L6-L43)
- **MediaPipe.** NPZ dosyaları 100 kare için EAR, MAR, `landmark_ok`, 0–99 kare indeksi, 10 Hz zaman damgası ve kaynak SHA-256 içeriyor. Bütün kaynak hash’leri işlenmiş videolarla eşleşti. 2.479/163.900 karede (%1,51) geçersiz ölçüm vardı. Ham iki değer bu karelerde NaN, maske False idi. Geçerli karelerde NaN veya sonsuz değer yoktu.
- **Sekiz kliplik kontrol.** Her fold’dan iki sınıf, toplam sekiz farklı sürücü seçildi. Yeniden çıkarılan 800 karenin her biri cache’te en yakın satırı aynı indekste verdi. MPS göreli L2 farkı **%4,17–5,22**, kosinüs benzerliği **0,99865–0,99913** idi. Fark CPU’da OpenCV 4.14.0 ve 4.12.0 ile de görüldü. Bu sonuç örneklerdeki kare hizasını destekliyor. NPY dosyalarında kaynak hash’i veya kare indeksi yer almadığından cache’in üretim geçmişi ve tüm kliplerin hizası kesin olarak doğrulanamadı. Eğitimlerde hazır cache kullanıldı.

[MPS kontrolü](../outputs/feature-validation/feature-cache-validation-3j7rdvb4/reextraction.csv) · [CPU OpenCV 4.14](../outputs/feature-validation/feature-cache-validation-ocr8b5hu/reextraction.csv) · [CPU OpenCV 4.12](../outputs/feature-validation/feature-cache-validation-4ydsmajd/reextraction.csv)

## FeatureDataset ve FeatureGRU

[FeatureDataset](../src/data/feature_dataset.py) geliştirme metadata’sını ve cache indekslerini doğrular, eski EfficientNet dosya yollarını tam video kimliğiyle çözer ve Fusion’da iki diziyi bu kimlikle eşler. MediaPipe scaler’ı her fold’da yalnızca training kliplerinin geçerli karelerine fit edilir. Validation aynı istatistikleri kullanır. Geçersiz kareler atılmaz ve model girdisinde `[0, 0, 0]` olarak korunur. Üç MediaPipe sütunu standartlaştırılmış EAR, standartlaştırılmış MAR ve `landmark_ok` değeridir.

[FeatureGRU](../src/models/feature_gru.py), kare özelliklerini tek katmanlı, tek yönlü, `batch_first=True` GRU ile işler. Varsayılan gizli boyut 128. Last son gizli durumu, Mean zaman ortalamasını kullanır. Attention, `Linear(128, 64) → Tanh → Linear(64, 1, bias=False)` skorlarına zaman ekseninde softmax uygular ve GRU çıktılarının ağırlıklı toplamını iki sınıflı linear katmana verir. Çıkış ham logits. Ortak CNN ve video veri hattı korunmuştur.

| Girdi | Klip boyutu | Last / Mean parametre | Attention parametre |
|---|---:|---:|---:|
| MediaPipe | 100 × 3 | 51.330 | 59.650 |
| EfficientNet | 100 × 1280 | 541.698 | 550.018 |
| Fusion | 100 × 1283 | 542.850 | 551.170 |

## Hız benchmark’ı

16 GB Apple M4 üzerinde Fold 0, MPS, attention ve gizli boyut 128 ile **60 ayar** ölçüldü. Üç mod, beş batch boyutu, iki worker sayısı ve dosya/RAM yüklemesi çaprazlandı. İki ısınma batch’inden sonra 12 training ve batch boyutuna göre 5–12 validation batch’i ölçüldü. Forward, backward, AdamW ve sonluluk kontrolleri 60 ayarın tamamında geçti.

Tablodaki hücreler **training klip/sn / tahmini train + validation epoch saniyesi** biçimindedir. Tahmin 1.248 training ve 391 validation klibine ölçeklendi. Worker açılışı, RAM ön yüklemesi ve raporlama süreleri tahmine dahil değil. İki worker’lı benchmark’larda süreçler yeniden kullanıldı.

### MediaPipe

| Batch | Optimizer adımı | Dosya / 0 worker | Dosya / 2 worker | RAM / 0 worker | RAM / 2 worker |
| --- | --- | --- | --- | --- | --- |
| 2 | 624 | 105,4 / 13,57 | 105,7 / 13,74 | 108,7 / 13,19 | 104,3 / 13,78 |
| 8 | 156 | 361,0 / 4,14 | 381,6 / 3,75 | 432,3 / 3,29 | 419,7 / 3,40 |
| 16 | 78 | 663,8 / 2,24 | 833,1 / 1,71 | 755,1 / 1,85 | 840,3 / 1,69 |
| 32 | 39 | 1032,0 / 1,73 | 1643,4 / 0,87 | 1581,4 / 0,90 | 1578,0 / 0,90 |
| 64 | 20 | 1638,9 / 0,96 | 3118,2 / 0,47 | 3407,1 / 0,43 | 3316,2 / 0,44 |

### EfficientNet

| Batch | Optimizer adımı | Dosya / 0 worker | Dosya / 2 worker | RAM / 0 worker | RAM / 2 worker |
| --- | --- | --- | --- | --- | --- |
| 2 | 624 | 81,7 / 16,94 | 93,8 / 15,15 | 91,0 / 15,72 | 94,4 / 16,06 |
| 8 | 156 | 309,6 / 4,72 | 357,2 / 3,94 | 335,5 / 4,27 | 379,9 / 3,71 |
| 16 | 78 | 569,3 / 2,53 | 723,4 / 1,95 | 657,9 / 2,13 | 798,6 / 1,77 |
| 32 | 39 | 910,3 / 1,84 | 1449,1 / 1,00 | 1452,7 / 1,10 | 1478,4 / 0,99 |
| 64 | 20 | 1260,1 / 1,26 | 2475,9 / 0,59 | 1857,4 / 0,81 | 2180,4 / 0,66 |

### Fusion

| Batch | Optimizer adımı | Dosya / 0 worker | Dosya / 2 worker | RAM / 0 worker | RAM / 2 worker |
| --- | --- | --- | --- | --- | --- |
| 2 | 624 | 75,5 / 19,31 | 56,8 / 25,47 | 88,2 / 15,90 | 85,6 / 17,56 |
| 8 | 156 | 281,8 / 5,15 | 310,0 / 4,63 | 317,4 / 4,37 | 385,3 / 3,66 |
| 16 | 78 | 480,6 / 3,02 | 697,5 / 2,02 | 744,2 / 1,91 | 793,9 / 1,79 |
| 32 | 39 | 681,0 / 2,33 | 1389,0 / 1,03 | 1224,2 / 1,19 | 1475,4 / 0,96 |
| 64 | 20 | 936,3 / 1,60 | 2417,5 / 0,63 | 2071,5 / 0,70 | 2129,7 / 0,67 |

MediaPipe, EfficientNet ve Fusion için training + validation RAM tamponları sırasıyla **1,89**, **800,31** ve **802,18 MiB** tuttu. En yüksek örneklenen RSS **2.619,6 MiB**, MPS sürücü tahsisi **1.090,7 MiB** idi. Paylaşılan sayfalar RSS’te birden fazla sayılabilir. Ayar bazında RSS, canlı MPS belleği, sürücü tahsisi ve ilk batch süreleri ham CSV’de bulunur.

**Batch size 16**, hız ile optimizer güncelleme sıklığı arasında bir deney tercihiydi. Dosyadan sıfır worker ile batch 2’ye göre yaklaşık 6–7 kat daha kısa epoch tahmini verdi. Batch 16’da epoch başına **78** güncelleme kaldı. Batch 32 ve 64 bunu **39** ve **20**’ye düşürüyordu. Benchmark, batch boyutunun accuracy etkisini ölçmedi.

Batch 16’da iki ısınmış worker dosya tabanlı geçişi yaklaşık **0,53–0,99 sn** hızlandırdı. Mevcut CLI worker’ları her epoch’ta yeniden başlatıyor ve ilk açılış maliyeti bu kazançtan büyüktü. Karşılaştırmalı eğitimlerde üç model de dosyadan ve sıfır worker ile çalıştı. RAM ön yüklemesi benchmark’a özeldi.

[60 ayarın ham verisi](../outputs/benchmarks/featuregru-speed-grid-v0zvvk2s/grid.csv) · [Terminal tablosu](../outputs/benchmarks/featuregru-speed-grid-v0zvvk2s/comparison.txt) · [İlk MediaPipe pilot benchmark’ı](../outputs/benchmarks/featuregru-mediapipe-benchmark-x6bk962r/benchmark.csv)

## Eğitim protokolü

Her model ve fold sıfırdan başlatıldı. Ayarlar 50 epoch üst sınırı, batch size 16, gizli boyut 128, attention pooling, AdamW, learning rate 0,001, CrossEntropyLoss, seed 42, MPS, sıfır worker, augmentation kapalı ve patience 10. Checkpoint minimum validation loss ile seçildi. Dört fold raporu Fold 0’ın mevcut checkpoint ve tahminlerini kullandı. Fold 1–3 checkpoint’lerinin CPU değerlendirmesindeki sayımlar kaydedilmiş MPS validation sonuçlarıyla eşleşti.

Pozitif sınıf `drowsiness`. Confusion matrix satırları gerçek sınıfı, sütunları tahmini gösterir. Her iki eksenin sırası `[not drowsiness, drowsiness]`. Eğitim süresi ilgili fold’un training fazlarının toplamıdır.

### Fold bazlı sonuçlar

#### MediaPipe

| Fold | En iyi / son epoch | Val loss | Accuracy | Precision | Recall | Specificity | F1 | Balanced acc. | ROC-AUC | Eğitim sn | Confusion matrix |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | 16 / 26 | 0,6594 | %67,52 | %66,18 | %70,62 | %64,47 | 0,6833 | %67,54 | 0,6830 | 60,0 | `[[127, 70], [57, 137]]` |
| 1 | 20 / 30 | 0,6331 | %63,91 | %59,09 | %76,13 | %53,01 | 0,6654 | %64,57 | 0,7064 | 62,7 | `[[132, 117], [53, 169]]` |
| 2 | 17 / 27 | 0,5664 | %74,58 | %83,06 | %59,54 | %88,65 | 0,6936 | %74,09 | 0,7966 | 63,5 | `[[164, 21], [70, 103]]` |
| 3 | 13 / 23 | 0,6294 | %70,17 | %74,60 | %50,27 | %86,21 | 0,6006 | %68,24 | 0,7012 | 51,9 | `[[200, 32], [93, 94]]` |

#### EfficientNet

| Fold | En iyi / son epoch | Val loss | Accuracy | Precision | Recall | Specificity | F1 | Balanced acc. | ROC-AUC | Eğitim sn | Confusion matrix |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | 2 / 12 | 0,7859 | %53,71 | %53,51 | %51,03 | %56,35 | 0,5224 | %53,69 | 0,5714 | 31,1 | `[[111, 86], [95, 99]]` |
| 1 | 1 / 11 | 0,7037 | %57,54 | %56,32 | %44,14 | %69,48 | 0,4949 | %56,81 | 0,6085 | 22,2 | `[[173, 76], [124, 98]]` |
| 2 | 4 / 14 | 0,5495 | %74,02 | %78,17 | %64,16 | %83,24 | 0,7048 | %73,70 | 0,7988 | 30,4 | `[[154, 31], [62, 111]]` |
| 3 | 2 / 12 | 0,7335 | %57,04 | %52,26 | %43,32 | %68,10 | 0,4737 | %55,71 | 0,6051 | 32,8 | `[[158, 74], [106, 81]]` |

#### Fusion

| Fold | En iyi / son epoch | Val loss | Accuracy | Precision | Recall | Specificity | F1 | Balanced acc. | ROC-AUC | Eğitim sn | Confusion matrix |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | 1 / 11 | 0,6830 | %64,45 | %62,67 | %70,10 | %58,88 | 0,6618 | %64,49 | 0,6564 | 29,0 | `[[116, 81], [58, 136]]` |
| 1 | 1 / 11 | 0,7413 | %54,35 | %51,93 | %42,34 | %65,06 | 0,4665 | %53,70 | 0,6101 | 27,3 | `[[162, 87], [128, 94]]` |
| 2 | 8 / 18 | 0,5603 | %67,04 | %65,19 | %68,21 | %65,95 | 0,6667 | %67,08 | 0,7804 | 49,9 | `[[122, 63], [55, 118]]` |
| 3 | 3 / 13 | 0,6835 | %55,61 | %50,27 | %49,73 | %60,34 | 0,5000 | %55,04 | 0,6164 | 34,2 | `[[140, 92], [94, 93]]` |

### Dört fold ortalaması ve örneklem standart sapması

Her fold eşit ağırlıklı. Yüzde metriklerinde standart sapma yüzde puan cinsindendir.

| Metrik | MediaPipe | EfficientNet | Fusion |
| --- | --- | --- | --- |
| Accuracy | %69,04 ± 4,50 | %60,58 ± 9,12 | %60,36 ± 6,32 |
| Precision | %70,74 ± 10,38 | %60,07 ± 12,19 | %57,52 ± 7,51 |
| Recall | %64,14 ± 11,54 | %50,66 ± 9,64 | %57,60 ± 13,71 |
| Specificity | %73,08 ± 17,24 | %69,29 ± 11,01 | %62,56 ± 3,47 |
| F1 | 0,6607 ± 0,0417 | 0,5490 ± 0,1058 | 0,5737 ± 0,1054 |
| Balanced accuracy | %68,61 ± 3,99 | %59,98 ± 9,24 | %60,08 ± 6,70 |
| ROC-AUC | 0,7218 ± 0,0509 | 0,6460 ± 0,1032 | 0,6658 ± 0,0791 |
| Validation loss | 0,6221 ± 0,0394 | 0,6932 ± 0,1016 | 0,6670 ± 0,0762 |
| Eğitim süresi (sn) | 59,54 ± 5,30 | 29,11 ± 4,71 | 35,11 ± 10,27 |

### Birleşik out-of-fold sonuçları

Her modelin 1.639 klibi kendi validation fold’undan bir kez puanlandı. Pooled metrikler klip tahminlerinden yeniden hesaplandı.

| Model | Accuracy | Precision | Recall | Specificity | F1 | Balanced acc. | ROC-AUC | Confusion matrix |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| MediaPipe | %68,70 | %67,70 | %64,82 | %72,19 | 0,6623 | %68,50 | 0,7157 | `[[623, 240], [273, 503]]` |
| EfficientNet | %60,10 | %59,30 | %50,13 | %69,06 | 0,5433 | %59,60 | 0,6344 | `[[596, 267], [387, 389]]` |
| Fusion | %59,85 | %57,72 | %56,83 | %62,57 | 0,5727 | %59,70 | 0,6617 | `[[540, 323], [335, 441]]` |
| Yalnız landmark_ok | %52,84 | %50,14 | %71,65 | %35,92 | 0,5899 | %53,79 | 0,5566 | `[[310, 553], [220, 556]]` |

[Rapor](../outputs/featuregru-comparisons/featuregru-4fold-comparison-ck3sVPBa/report.json) · [Fold CSV](../outputs/featuregru-comparisons/featuregru-4fold-comparison-ck3sVPBa/model_fold_metrics.csv) · [Model grafikleri](../outputs/featuregru-comparisons/featuregru-4fold-comparison-ck3sVPBa/model_comparison.svg) · [ROC eğrileri](../outputs/featuregru-comparisons/featuregru-4fold-comparison-ck3sVPBa/pooled_roc.svg) · [Confusion matrix grafikleri](../outputs/featuregru-comparisons/featuregru-4fold-comparison-ck3sVPBa/pooled_confusion_matrices.svg)

### Eğitim–validation farkı

Fark, training accuracy eksi validation accuracy olarak hesaplandı. Birim yüzde puan.

| Model | Fold | En iyi epoch farkı | Son epoch farkı |
| --- | --- | --- | --- |
| MediaPipe | 0 | 3,79 | 12,03 |
| MediaPipe | 1 | 8,95 | 12,50 |
| MediaPipe | 2 | -4,95 | 2,45 |
| MediaPipe | 3 | -0,66 | 5,04 |
| EfficientNet | 0 | 25,86 | 34,96 |
| EfficientNet | 1 | 14,30 | 48,07 |
| EfficientNet | 2 | 8,10 | 25,24 |
| EfficientNet | 3 | 18,53 | 36,19 |
| Fusion | 0 | 4,14 | 32,83 |
| Fusion | 1 | 17,14 | 39,34 |
| Fusion | 2 | 21,10 | 25,57 |
| Fusion | 3 | 24,39 | 32,53 |

MediaPipe’ın ortalama farkı **1,79** yüzde puandan **8,01** yüzde puana çıktı. Son validation loss, dört fold’da da en düşük değerin üzerindeydi. Artış **0,0475–0,0886**. Bu, en iyi checkpoint sonrasında overfitting ile uyumlu. Fold 2 ve 3’te en iyi checkpoint farkı negatifti. EfficientNet ve Fusion’ın son epoch farkları MediaPipe’tan daha büyüktü. [Fold 0 loss eğrileri](../outputs/featuregru-comparisons/featuregru-fold0-comparison-ZWxIlyx3/fold0_loss_comparison.svg)

MediaPipe’ta en iyi checkpoint’ten son epoch’a ortalama training accuracy **%70,83’ten %73,81’e** yükseldi, validation accuracy **%69,04’ten %65,80’e** düştü. Training loss dört fold’da da **0,0347–0,0530** azaldı. En büyük validation loss artışı Fold 0’da görüldü ve loss **0,6594’ten 0,7480’e** çıktı. Aynı aralıkta ortalama validation loss artışı MediaPipe için **0,0599**, EfficientNet için **0,6451**, Fusion için **0,6685** oldu.

| Model | Training ve validation loss | Training ve validation accuracy |
| --- | --- | --- |
| MediaPipe | [Dört fold](../outputs/featuregru-comparisons/featuregru-overfitting-8iiltgrc/mediapipe_loss.svg) | [Dört fold](../outputs/featuregru-comparisons/featuregru-overfitting-8iiltgrc/mediapipe_accuracy.svg) |
| EfficientNet | [Dört fold](../outputs/featuregru-comparisons/featuregru-overfitting-8iiltgrc/efficientnet_loss.svg) | [Dört fold](../outputs/featuregru-comparisons/featuregru-overfitting-8iiltgrc/efficientnet_accuracy.svg) |
| Fusion | [Dört fold](../outputs/featuregru-comparisons/featuregru-overfitting-8iiltgrc/fusion_loss.svg) | [Dört fold](../outputs/featuregru-comparisons/featuregru-overfitting-8iiltgrc/fusion_accuracy.svg) |

Kesikli çizgiler minimum validation loss checkpoint’ini gösterir. Son epoch, early stopping öncesi son kayıttır. [12 koşunun ham epoch ve fark değerleri](../outputs/featuregru-comparisons/featuregru-overfitting-8iiltgrc/epoch_gaps.csv)

## Landmark geçerlilik kontrolü

Tek girdi klipteki geçersiz landmark karelerinin oranıydı. StandardScaler ve Logistic Regression her fold’da yalnızca training kliplerine fit edildi. Kontrol EAR, MAR veya EfficientNet özelliklerini kullanmadı.

| Fold | ROC-AUC | Yorgunluk var geçersiz kare | Yorgunluk yok geçersiz kare |
| --- | --- | --- | --- |
| 0 | 0,6062 | %0,75 | %4,59 |
| 1 | 0,5614 | %0,33 | %2,82 |
| 2 | 0,5237 | %0,17 | %0,77 |
| 3 | 0,5969 | %0,21 | %1,90 |

Fold ROC-AUC **0,5720 ± 0,0376**, pooled ROC-AUC **0,5566**. Ölçüm başarısızlığı dört fold’da da sınıfla ilişkiliydi. Bu kontrol, toplam eksiklik oranının sinyalini ölçer. FeatureGRU’nun maske sütununa bağımlılığı veya eksik karelerin zaman örüntüsündeki ek sinyal ölçülmedi. [Kontrol fold metrikleri](../outputs/featuregru-comparisons/featuregru-4fold-comparison-ck3sVPBa/landmark_ok_fold_metrics.csv)

## Önceki CNNGRU sonuçları

Original CNNGRU Attention ve üç FeatureGRU modeli, aynı 1.639 geliştirme klibinin pooled OOF sonuçlarıyla karşılaştırıldı.

| Model | Accuracy | Precision | Recall | Specificity | F1 | Balanced acc. | ROC-AUC | Confusion matrix |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| CNNGRU Original Attention | %56,56 | %53,64 | %60,82 | %52,72 | 0,5700 | %56,77 | 0,5769 | `[[455, 408], [304, 472]]` |
| FeatureGRU MediaPipe | %68,70 | %67,70 | %64,82 | %72,19 | 0,6623 | %68,50 | 0,7157 | `[[623, 240], [273, 503]]` |
| FeatureGRU EfficientNet | %60,10 | %59,30 | %50,13 | %69,06 | 0,5433 | %59,60 | 0,6344 | `[[596, 267], [387, 389]]` |
| FeatureGRU Fusion | %59,85 | %57,72 | %56,83 | %62,57 | 0,5727 | %59,70 | 0,6617 | `[[540, 323], [335, 441]]` |

CNNGRU Attention’ın training süresi fold başına **568,05 ± 153,33 sn** idi. CNNGRU, batch 2, en fazla 30 epoch ve patience 7 ile çalıştırılmıştı. FeatureGRU süreleri önceden çıkarılmış cache’leri kullanır ve çıkarım maliyetini içermez. Sonuçlar, temsil ve eğitim protokolü birlikte değiştiği için kontrollü bir mimari ablation olarak yorumlanamaz.

### Fold 0 referansları

| Model | Accuracy | F1 | ROC-AUC |
| --- | --- | --- | --- |
| CNNGRU Original Last | %49,87 | 0,4842 | 0,4886 |
| CNNGRU Original Mean | %48,59 | 0,2179 | 0,4913 |
| CNNGRU Original Attention | %54,99 | 0,6777 | 0,5327 |
| CNNGRU V2 Last | %43,73 | 0,1473 | — |
| CNNGRU Original Last + augmentation | %42,20 | 0,1032 | — |
| FeatureGRU MediaPipe | %67,52 | 0,6833 | 0,6830 |
| FeatureGRU EfficientNet | %53,71 | 0,5224 | 0,5714 |
| FeatureGRU Fusion | %64,45 | 0,6618 | 0,6564 |

Önceki Original CNNGRU analizinde son 20 karenin gradyan duyarlılığı payı Fold 0’da Last için **%88,93**, Mean için **%16,65**, Attention için **%16,74** idi. Dondurulmuş Original CNN özelliklerinin Fold 0 linear probe ROC-AUC’si **0,4824–0,5181** aralığındaydı. FeatureGRU karşılaştırması farklı girdiler ve eğitilebilir bir zamansal başlık kullanıyor.

[CNNGRU dört fold raporu](../outputs/cnn-analyses/cnngru-attention-oof-k97u1pfv/report.json) · [CNNGRU Fold 0 pooling analizi](../outputs/cnn-analyses/cnngru-pooling-temporal-5_903m_k/classification_metrics.csv) · [CNNGRU linear probe CSV](../outputs/cnn-analyses/cnngru-feature-separability-3lhno0uf/linear_probe_metrics.csv)

## EAR ve MAR ayrılabilirliği

Geliştirme kümesindeki 15 sürücünün 1.639 klibinde, `landmark_ok=True` olan **161.421** kare analiz edildi. Geçersiz **2.479** kare dışarıda bırakıldı. Zamansal grafiklerde geçersiz konumlar boş kaldı ve kalan karelerin indeksleri korundu. Klip CSV’si geçerli karelerden ortalama, popülasyon standart sapması, min, max, medyan ve P5, P10, P25, P75, P90, P95 değerlerini verir.

| Ölçüm | Klip medyanlarının medyanı, yorgunluk yok | Klip medyanlarının medyanı, yorgunluk var | Yorgun klip medyanı daha düşük olan sürücü |
| --- | ---: | ---: | ---: |
| EAR | 0,31977 | 0,29973 | 13 / 15 |
| MAR | 0,007261 | 0,007272 | 8 / 15 |

EAR sınıflar arasında daha tutarlı bir kayma gösterdi. Yorgun sınıfın geçerli klipler üzerindeki EAR medyanı 100 zaman adımının tamamında daha düşüktü. Sürücü içinde yorgunluk var eksi yok klip medyanı farkının medyanı **−0,01153** idi. Sürücü medyanlarının aralığı, sınıfa bağlı olarak yaklaşık **0,134–0,140** genişliğindeydi. Bu, sınıf dağılımları örtüşürken sürücü düzeyindeki farklılıkların da büyük kaldığını gösteriyor.

MAR klip medyanları birbirine yakındı ve sürücü içi farkın yönü karışıktı. Alt yönü yorgunluk skoru olarak alan klip medyanı EAR sıralamasının betimsel AUC’si **0,6396** oldu. Yüksek MAR’ı yorgunluk skoru olarak alan medyan MAR sıralaması **0,4590** verdi. Bu skorlar geliştirme kümesinin betimsel karşılaştırmasıdır. Eğitim veya ayrılmış fold üzerinde model değerlendirmesi yapılmadı.

Histogram ve KDE görsel olarak bütün geçerli karelerin birleşik P99’una kadar gösterilir. Üst kuyruk istatistiklerden çıkarılmadı. Boxplot’lar kare başına ağırlık vermek yerine klip medyanlarını kullanır.

[Histogram, boxplot ve yoğunluk](../outputs/feature-validation/mediapipe-ear-mar-x5i4orn1/class_distributions.svg) · [Sürücü dağılımları](../outputs/feature-validation/mediapipe-ear-mar-x5i4orn1/driver_distributions.svg) · [Sınıfların zamansal profilleri](../outputs/feature-validation/mediapipe-ear-mar-x5i4orn1/temporal_class_profiles.svg) · [Örnek kliplerin zaman serileri](../outputs/feature-validation/mediapipe-ear-mar-x5i4orn1/temporal_clip_examples.svg) · [Klip istatistikleri](../outputs/feature-validation/mediapipe-ear-mar-x5i4orn1/clip_statistics.csv) · [Sürücü içi karşılaştırma](../outputs/feature-validation/mediapipe-ear-mar-x5i4orn1/within_driver_comparison.csv)

## MediaPipe pooling karşılaştırması

Aynı EAR, MAR ve landmark geçerlilik sütunlarıyla Last ve Mean dört fold’da sıfırdan eğitildi. Attention referansı için mevcut checkpoint’ler, eğitim günlükleri ve OOF tahminleri kullanıldı. Üç yöntem aynı fold ayrımını, training-only normalizasyonu, 128 gizli boyutu, batch 16, learning rate 0,001, AdamW, 50 epoch üst sınırı, patience 10, seed 42, MPS, sıfır worker ve kapalı augmentation ayarlarını paylaşıyor. Checkpoint ölçütü minimum validation loss.

### Fold ortalaması ve örneklem standart sapması

Yüzde metriklerinde standart sapma yüzde puandır. Eğitim süresi fold başına training fazlarının toplamıdır.

| Metrik | Last | Mean | Attention |
| --- | --- | --- | --- |
| Accuracy | %65,97 ± 8,19 | %66,02 ± 7,63 | %69,04 ± 4,50 |
| Precision | %69,52 ± 12,23 | %71,59 ± 13,21 | %70,74 ± 10,38 |
| Recall | %52,14 ± 10,38 | %49,09 ± 12,20 | %64,14 ± 11,54 |
| Specificity | %78,35 ± 11,55 | %81,41 ± 11,89 | %73,08 ± 17,24 |
| F1 | 0,5914 ± 0,0927 | 0,5746 ± 0,1022 | 0,6607 ± 0,0417 |
| Balanced accuracy | %65,24 ± 7,88 | %65,25 ± 7,24 | %68,61 ± 3,99 |
| ROC-AUC | 0,7061 ± 0,0865 | 0,7005 ± 0,0785 | 0,7218 ± 0,0509 |
| Validation loss | 0,6271 ± 0,0533 | 0,6235 ± 0,0538 | 0,6221 ± 0,0394 |
| Eğitim süresi (sn) | 56,09 ± 18,39 | 43,22 ± 17,10 | 59,54 ± 5,30 |

### Birleşik OOF sonuçları

Her satır 1.639 klibi kapsar. Confusion matrix sınıf sırası yorgunluk yok ve yorgunluk var şeklindedir. Satırlar gerçek sınıfı, sütunlar tahmini gösterir.

| Pooling | Accuracy | Precision | Recall | Specificity | F1 | Balanced acc. | ROC-AUC | Confusion matrix |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Last | %65,83 | %68,06 | %52,45 | %77,87 | 0,5924 | %65,16 | 0,7064 | `[[672, 191], [369, 407]]` |
| Mean | %65,83 | %69,57 | %49,48 | %80,53 | 0,5783 | %65,01 | 0,7019 | `[[695, 168], [392, 384]]` |
| Attention | %68,70 | %67,70 | %64,82 | %72,19 | 0,6623 | %68,50 | 0,7157 | `[[623, 240], [273, 503]]` |

### Overfitting

Accuracy farkı train accuracy eksi validation accuracy olarak hesaplandı. Birim yüzde puan. Loss değişimi son epoch eksi en iyi checkpoint değeridir.

| Pooling | Fold | En iyi / son epoch | Accuracy farkı en iyi → son | Train loss değişimi | Val loss değişimi |
| --- | --- | --- | --- | --- | --- |
| Last | 0 | 5 / 15 | 12,80 → 12,89 | -0,0320 | 0,0342 |
| Last | 1 | 16 / 26 | -1,09 → 3,71 | -0,0507 | 0,0208 |
| Last | 2 | 15 / 25 | -9,48 → -2,32 | -0,0647 | 0,0452 |
| Last | 3 | 24 / 34 | 0,27 → 4,04 | -0,0115 | 0,0216 |
| Mean | 0 | 1 / 11 | 8,00 → 12,47 | -0,0472 | 0,0407 |
| Mean | 1 | 9 / 19 | -0,25 → 6,42 | -0,0405 | 0,0542 |
| Mean | 2 | 6 / 16 | -11,23 → -9,02 | -0,0201 | 0,0327 |
| Mean | 3 | 19 / 29 | -0,70 → 1,39 | -0,0275 | 0,0253 |
| Attention | 0 | 16 / 26 | 3,79 → 12,03 | -0,0396 | 0,0886 |
| Attention | 1 | 20 / 30 | 8,95 → 12,50 | -0,0530 | 0,0475 |
| Attention | 2 | 17 / 27 | -4,95 → 2,45 | -0,0347 | 0,0540 |
| Attention | 3 | 13 / 23 | -0,66 → 5,04 | -0,0494 | 0,0495 |

Pooled ROC-AUC en yüksek **Attention** modelinde (**0,7157**), pooled balanced accuracy en yüksek **Attention** modelinde (**%68,50**) ölçüldü. Ortalama train–validation accuracy farkı en iyi checkpoint’ten son epoch’a Last için 0,63 → 4,58 yüzde puan, Mean için -1,04 → 2,82 yüzde puan, Attention için 1,79 → 8,01 yüzde puan oldu. Validation loss artışı ve training loss düşüşü birlikte değerlendirildi. Bu farklılıklar yalnızca mevcut sürücü bazlı validation fold’larına aittir.

[Fold metrikleri](../outputs/hyperparameter-optimization/featuregru-mediapipe-pooling-HBs9HHhi/fold_metrics.csv) · [Ortalama ve standart sapma](../outputs/hyperparameter-optimization/featuregru-mediapipe-pooling-HBs9HHhi/fold_mean_std.csv) · [OOF metrikleri](../outputs/hyperparameter-optimization/featuregru-mediapipe-pooling-HBs9HHhi/pooled_metrics.csv) · [Pooled ROC](../outputs/hyperparameter-optimization/featuregru-mediapipe-pooling-HBs9HHhi/pooling_pooled_roc.svg) · [Confusion matrix grafikleri](../outputs/hyperparameter-optimization/featuregru-mediapipe-pooling-HBs9HHhi/pooling_pooled_confusion.svg) · [Loss eğrileri](../outputs/hyperparameter-optimization/featuregru-mediapipe-pooling-HBs9HHhi/pooling_overfitting_loss.svg) · [Accuracy eğrileri](../outputs/hyperparameter-optimization/featuregru-mediapipe-pooling-HBs9HHhi/pooling_overfitting_accuracy.svg)

## MediaPipe Attention gizli boyut karşılaştırması

EAR, MAR ve landmark geçerlilik maskesi korunarak 16, 32 ve 64 gizli birimle dört fold eğitildi. 128 birimli Attention referansı mevcut kayıtlarından alındı. Attention genişliği 64 olarak sabit kaldı. Diğer ayarlar batch 16, öğrenme hızı 0,001, AdamW, 50 epoch üst sınırı, patience 10, seed 42, MPS, sıfır worker ve kapalı augmentation. Her fold sıfırdan eğitildi. Minimum validation loss checkpoint’i seçildi. Bağımsız test kümesi kullanılmadı.

### Dört fold ortalaması ve örneklem standart sapması

Yüzde metriklerinin standart sapması yüzde puan cinsindendir. Eğitim süresi yalnızca training fazları, toplam fold süresi validation ve fold sonu değerlendirmesi dahil geçen süredir.

| Metrik | 16 | 32 | 64 | 128 |
| --- | --- | --- | --- | --- |
| Eğitilebilir parametre | 2.194 | 5.794 | 17.602 | 59.650 |
| Accuracy | %64,44 ± 8,36 | %69,64 ± 4,36 | %67,02 ± 5,51 | %69,04 ± 4,50 |
| Precision | %65,32 ± 9,96 | %70,33 ± 5,99 | %70,93 ± 12,92 | %70,74 ± 10,38 |
| Recall | %54,35 ± 13,61 | %62,88 ± 7,19 | %56,17 ± 9,45 | %64,14 ± 11,54 |
| Specificity | %73,40 ± 11,13 | %75,38 ± 8,70 | %76,67 ± 15,11 | %73,08 ± 17,24 |
| F1 | 0,5877 ± 0,1052 | 0,6616 ± 0,0526 | 0,6169 ± 0,0475 | 0,6607 ± 0,0417 |
| Balanced accuracy | %63,88 ± 8,15 | %69,13 ± 4,37 | %66,42 ± 5,17 | %68,61 ± 3,99 |
| ROC-AUC | 0,6940 ± 0,1023 | 0,7203 ± 0,0575 | 0,7169 ± 0,0654 | 0,7218 ± 0,0509 |
| Validation loss | 0,6315 ± 0,0491 | 0,6227 ± 0,0513 | 0,6255 ± 0,0467 | 0,6221 ± 0,0394 |
| Eğitim süresi (sn) | 41,79 ± 13,50 | 65,99 ± 20,17 | 48,38 ± 6,64 | 59,54 ± 5,30 |
| Toplam fold süresi (sn) | 49,98 ± 15,97 | 77,71 ± 23,15 | 58,32 ± 9,12 | 72,62 ± 6,93 |

### Birleşik OOF sonuçları

Her genişlik aynı 1.639 klipte değerlendirildi. Confusion matrix satırları gerçek sınıfı, sütunları tahmini gösterir. Sıra yorgunluk yok ve yorgunluk var şeklindedir.

| Gizli boyut | Accuracy | Recall | Specificity | F1 | Balanced acc. | ROC-AUC | Confusion matrix |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 16 | %64,31 | %54,64 | %73,00 | 0,5918 | %63,82 | 0,6979 | `[[630, 233], [352, 424]]` |
| 32 | %69,43 | %62,89 | %75,32 | 0,6608 | %69,10 | 0,7193 | `[[650, 213], [288, 488]]` |
| 64 | %66,81 | %56,83 | %75,78 | 0,6185 | %66,31 | 0,7119 | `[[654, 209], [335, 441]]` |
| 128 | %68,70 | %64,82 | %72,19 | 0,6623 | %68,50 | 0,7157 | `[[623, 240], [273, 503]]` |

### Genelleme farkları

Accuracy farkı train accuracy eksi validation accuracy, loss farkı validation loss eksi train loss olarak hesaplandı. Aşağıdaki değerler dört fold ortalamasıdır. Fold bazlı değerler ve standart sapmalar CSV dosyalarında bulunur.

| Gizli boyut | Accuracy farkı en iyi → son (yp) | Loss farkı en iyi → son | En iyiden sona validation loss artışı |
| --- | --- | --- | --- |
| 16 | 0,11 → 3,62 | -0,0025 → 0,0578 | 0,0160 |
| 32 | -0,09 → 3,19 | 0,0379 → 0,0786 | 0,0256 |
| 64 | 1,87 → 4,13 | 0,0242 → 0,0814 | 0,0258 |
| 128 | 1,79 → 8,01 | 0,0457 → 0,1497 | 0,0599 |

Pooled ROC-AUC en yüksek **32** birimde (**0,7193**), balanced accuracy en yüksek **32** birimde (**%69,10**). 128 referansına göre 32 birim yaklaşık **%90,3 daha az parametre** kullanırken pooled balanced accuracy **0,60 yüzde puan** arttı. Pooled recall **1,93 yüzde puan** düştü ve F1 **0,0015** azaldı. En iyi checkpoint’ten son epoch’a ortalama validation loss artışı **16** birimde en düşüktü (**0,0160**), ancak pooled balanced accuracy de bu genişlikte en düşüktü. 32 birimde validation loss artışı **0,0256**, 128’de **0,0599** oldu. Bu karşılaştırma tek seed ve dört geliştirme fold’una dayanır.

[Fold metrikleri](../outputs/hyperparameter-optimization/featuregru-mediapipe-hidden-xLOp0GkT/fold_metrics.csv) · [Ortalama ve standart sapma](../outputs/hyperparameter-optimization/featuregru-mediapipe-hidden-xLOp0GkT/fold_mean_std.csv) · [OOF metrikleri](../outputs/hyperparameter-optimization/featuregru-mediapipe-hidden-xLOp0GkT/pooled_metrics.csv) · [Loss eğrileri](../outputs/hyperparameter-optimization/featuregru-mediapipe-hidden-xLOp0GkT/hidden_overfitting_loss.svg) · [Accuracy eğrileri](../outputs/hyperparameter-optimization/featuregru-mediapipe-hidden-xLOp0GkT/hidden_overfitting_accuracy.svg) · [ROC eğrileri](../outputs/hyperparameter-optimization/featuregru-mediapipe-hidden-xLOp0GkT/hidden_pooled_roc.svg) · [Confusion matrix grafikleri](../outputs/hyperparameter-optimization/featuregru-mediapipe-hidden-xLOp0GkT/hidden_pooled_confusion.svg)

### Sonraki deneylerin referans adayı

MediaPipe + FeatureGRU + Attention için **hidden size 32 ve dropout 0,0** referans aday olarak seçildi. Model 5.794 parametreyle, 128 birimli modele göre yaklaşık %90,3 daha küçük. Son epoch accuracy farkı **3,19** yüzde puan, 128 birimde **8,01** yüzde puandı. Bu seçim deney protokolü içindir. Model ve CLI varsayılanları korunur.

## MediaPipe Attention dropout karşılaştırması

Hidden size 32 ve attention genişliği 64 sabit tutularak dropout 0,1, 0,2 ve 0,3 dört fold’da sıfırdan eğitildi. Dropout 0,0 kaydı yeniden eğitilmeden referans alındı. Ayrı bir [classifier dropout katmanı](../src/models/feature_gru.py) attention pooling çıktısına, linear classifier öncesinde uygulanır. GRU içi dropout 0 kaldı. Dört ayarın tamamı **5.794** öğrenilebilir parametreye sahip. Inference sırasında dropout devre dışı. Varsayılan dropout 0,0 ve önceki checkpoint’lerin strict yüklenmesi korundu.

Tüm koşular üç MediaPipe girdisini, training fold’uyla sınırlı scaler’ı, batch 16, AdamW, öğrenme hızı 0,001, en fazla 50 epoch, patience 10, seed 42, MPS, sıfır worker ve kapalı augmentation ayarlarını paylaştı. Minimum validation loss checkpoint’i seçildi.

### Dört fold ortalaması ve örneklem standart sapması

Yüzde metriklerinin standart sapması yüzde puan cinsindendir.

| Metrik | 0,0 | 0,1 | 0,2 | 0,3 |
| --- | --- | --- | --- | --- |
| Accuracy | %69,64 ± 4,36 | %68,38 ± 5,41 | %68,60 ± 5,75 | %67,93 ± 5,96 |
| Precision | %70,33 ± 5,99 | %69,18 ± 6,78 | %69,60 ± 7,22 | %68,61 ± 7,78 |
| Recall | %62,88 ± 7,19 | %60,47 ± 7,32 | %60,37 ± 7,57 | %60,80 ± 7,10 |
| Specificity | %75,38 ± 8,70 | %75,19 ± 8,21 | %75,69 ± 8,37 | %73,96 ± 10,54 |
| F1 | 0,6616 ± 0,0526 | 0,6437 ± 0,0627 | 0,6449 ± 0,0661 | 0,6424 ± 0,0612 |
| Balanced accuracy | %69,13 ± 4,37 | %67,83 ± 5,39 | %68,03 ± 5,72 | %67,38 ± 5,84 |
| ROC-AUC | 0,7203 ± 0,0575 | 0,7091 ± 0,0650 | 0,7074 ± 0,0658 | 0,7027 ± 0,0697 |
| Validation loss | 0,6227 ± 0,0513 | 0,6243 ± 0,0521 | 0,6256 ± 0,0524 | 0,6267 ± 0,0524 |
| Eğitim süresi (sn) | 65,99 ± 20,17 | 60,22 ± 28,68 | 60,92 ± 30,20 | 50,19 ± 15,62 |
| Toplam fold süresi (sn) | 77,71 ± 23,15 | 70,66 ± 32,77 | 71,35 ± 34,36 | 59,01 ± 17,37 |

### Birleşik OOF sonuçları

Her ayar aynı 1.639 validation klibini bir kez puanladı. Confusion matrix satırları gerçek sınıfı, sütunları tahmini gösterir. Sıra yorgunluk yok ve yorgunluk var şeklindedir.

| Dropout | Accuracy | Recall | Specificity | F1 | Balanced acc. | ROC-AUC | Confusion matrix |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0,0 | %69,43 | %62,89 | %75,32 | 0,6608 | %69,10 | 0,7193 | `[[650, 213], [288, 488]]` |
| 0,1 | %68,03 | %60,18 | %75,09 | 0,6406 | %67,63 | 0,7105 | `[[648, 215], [309, 467]]` |
| 0,2 | %68,21 | %60,05 | %75,55 | 0,6414 | %67,80 | 0,7087 | `[[652, 211], [310, 466]]` |
| 0,3 | %67,60 | %60,57 | %73,93 | 0,6390 | %67,25 | 0,7047 | `[[638, 225], [306, 470]]` |

### Genelleme farkları

Accuracy farkı train accuracy eksi validation accuracy, loss farkı validation loss eksi train loss olarak hesaplandı. Eğitim metriği dropout açıkken, validation metriği eval modunda kaydedildi. Bu yüzden özellikle training doğruluğundaki düşüş, tek başına overfitting azalması olarak yorumlanamaz.

| Dropout | Ort. accuracy farkı en iyi → son (yp) | Ort. loss farkı en iyi → son | Ort. validation loss artışı |
| --- | --- | --- | --- |
| 0,0 | -0,09 → 3,19 | 0,0379 → 0,0786 | 0,0256 |
| 0,1 | -1,52 → 1,77 | 0,0169 → 0,0691 | 0,0218 |
| 0,2 | -1,85 → 1,02 | 0,0158 → 0,0672 | 0,0230 |
| 0,3 | -1,41 → 1,55 | 0,0108 → 0,0579 | 0,0179 |

**0,0 dropout referans aday olarak kaldı.** Üç dropout ayarı da son epoch’taki accuracy farkını ve validation loss artışını azalttı. Buna karşılık üçü de pooled accuracy, recall, F1, balanced accuracy ve ROC-AUC’de 0,0 referansının altında kaldı. 0,3 ayarında validation loss artışı en düşüktü (**0,0179**, referans **0,0256**). Pooled ROC-AUC **0,7047** idi, referans **0,7193**. Sonuçlar tek seed ve dört geliştirme fold’una aittir.

[Fold metrikleri](../outputs/hyperparameter-optimization/featuregru-mediapipe-dropout-AjRKQNlP/fold_metrics.csv) · [Ortalama ve standart sapma](../outputs/hyperparameter-optimization/featuregru-mediapipe-dropout-AjRKQNlP/fold_mean_std.csv) · [OOF metrikleri](../outputs/hyperparameter-optimization/featuregru-mediapipe-dropout-AjRKQNlP/pooled_metrics.csv) · [Loss eğrileri](../outputs/hyperparameter-optimization/featuregru-mediapipe-dropout-AjRKQNlP/dropout_overfitting_loss.svg) · [Accuracy eğrileri](../outputs/hyperparameter-optimization/featuregru-mediapipe-dropout-AjRKQNlP/dropout_overfitting_accuracy.svg) · [Pooled ROC](../outputs/hyperparameter-optimization/featuregru-mediapipe-dropout-AjRKQNlP/dropout_pooled_roc.svg)

## MediaPipe Attention AdamW weight decay karşılaştırması

Önceki CLI AdamW’yi yalnızca öğrenme hızıyla oluşturuyordu. Referansla aynı PyTorch 2.15.0 ortamında bu çağrı yeniden oluşturuldu ve parametre grubunda **0,01** weight decay doğrulandı. Eski checkpoint optimizer durumu içermediği için doğrulama önceki kaynak çağrısı, kayıtlı PyTorch sürümü ve çalışma zamanı değerine dayanıyor. [Eğitim CLI’si](../src/training/train.py) bu varsayılanı korur ve yeni koşularda değeri config ve checkpoint metadata’sına kaydeder.

Weight decay **0,0**, **0,0001**, **0,001** ve **0,1** için dört fold sıfırdan eğitildi. **0,01** referansının mevcut checkpoint, epoch ve OOF kayıtları yeniden kullanıldı. EAR, MAR ve landmark maskesi, fold’a özel training scaler’ı, hidden size 32, attention boyutu 64 ve dropout 0,0 sabit kaldı. Diğer ayarlar batch 16, AdamW, learning rate 0,001, en fazla 50 epoch, patience 10, seed 42, MPS, sıfır worker ve kapalı augmentation idi. Checkpoint minimum validation loss ile seçildi.

### Dört fold ortalaması ve örneklem standart sapması

Yüzde metriklerinin standart sapması yüzde puan cinsindendir.

| Metrik | 0,0 | 0,0001 | 0,001 | 0,01 | 0,1 |
| --- | --- | --- | --- | --- | --- |
| Accuracy | %69,69 ± 4,41 | %69,69 ± 4,41 | %69,69 ± 4,41 | %69,64 ± 4,36 | %69,52 ± 4,47 |
| Precision | %70,37 ± 6,02 | %70,37 ± 6,02 | %70,37 ± 6,02 | %70,33 ± 5,99 | %70,24 ± 6,08 |
| Recall | %63,00 ± 6,92 | %63,00 ± 6,92 | %63,00 ± 6,92 | %62,88 ± 7,19 | %62,64 ± 7,09 |
| Specificity | %75,38 ± 8,70 | %75,38 ± 8,70 | %75,38 ± 8,70 | %75,38 ± 8,70 | %75,38 ± 8,70 |
| F1 | 0,6625 ± 0,0513 | 0,6625 ± 0,0513 | 0,6625 ± 0,0513 | 0,6616 ± 0,0526 | 0,6599 ± 0,0530 |
| Balanced accuracy | %69,19 ± 4,40 | %69,19 ± 4,40 | %69,19 ± 4,40 | %69,13 ± 4,37 | %69,01 ± 4,46 |
| ROC-AUC | 0,7207 ± 0,0574 | 0,7207 ± 0,0574 | 0,7206 ± 0,0574 | 0,7203 ± 0,0575 | 0,7194 ± 0,0588 |
| Validation loss | 0,6227 ± 0,0514 | 0,6227 ± 0,0514 | 0,6227 ± 0,0514 | 0,6227 ± 0,0513 | 0,6216 ± 0,0500 |
| Eğitim süresi (sn) | 65,39 ± 19,33 | 65,47 ± 20,71 | 65,67 ± 20,38 | 65,99 ± 20,17 | 64,59 ± 20,90 |
| Toplam fold süresi (sn) | 77,02 ± 22,10 | 77,02 ± 23,49 | 77,34 ± 23,13 | 77,71 ± 23,15 | 76,21 ± 23,77 |

### Birleşik OOF sonuçları

Her ayar aynı 1.639 validation klibini bir kez puanladı. Confusion matrix satırları gerçek sınıfı, sütunları tahmini gösterir. Sıra yorgunluk yok ve yorgunluk var şeklindedir.

| Weight decay | Accuracy | Recall | Specificity | F1 | Balanced acc. | ROC-AUC | Confusion matrix |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0,0 | %69,49 | %63,02 | %75,32 | 0,6617 | %69,17 | 0,7194 | `[[650, 213], [287, 489]]` |
| 0,0001 | %69,49 | %63,02 | %75,32 | 0,6617 | %69,17 | 0,7194 | `[[650, 213], [287, 489]]` |
| 0,001 | %69,49 | %63,02 | %75,32 | 0,6617 | %69,17 | 0,7194 | `[[650, 213], [287, 489]]` |
| 0,01 | %69,43 | %62,89 | %75,32 | 0,6608 | %69,10 | 0,7193 | `[[650, 213], [288, 488]]` |
| 0,1 | %69,31 | %62,63 | %75,32 | 0,6590 | %68,97 | 0,7183 | `[[650, 213], [290, 486]]` |

### Overfitting

Accuracy farkı train accuracy eksi validation accuracy, loss farkı validation loss eksi train loss olarak hesaplandı. Tablo dört fold’un ortalamasını gösterir.

| Weight decay | Accuracy farkı en iyi → son (yp) | Loss farkı en iyi → son | Validation loss artışı |
| --- | --- | --- | --- |
| 0,0 | -0,10 → 3,18 | 0,0383 → 0,0797 | 0,0261 |
| 0,0001 | -0,10 → 3,18 | 0,0383 → 0,0797 | 0,0260 |
| 0,001 | -0,10 → 3,14 | 0,0383 → 0,0796 | 0,0260 |
| 0,01 | -0,09 → 3,19 | 0,0379 → 0,0786 | 0,0256 |
| 0,1 | -0,16 → 2,59 | 0,0342 → 0,0696 | 0,0223 |

**0,01 referans aday olarak kaldı.** 0,0, 0,0001 ve 0,001 aynı pooled confusion matrix’i verdi. Her biri referansa göre üç klipte karar değiştirdi ve bir ek doğru tahmin üretti. En yüksek pooled ROC-AUC **0,71945**, referans **0,71931** idi. 0,1 ile ortalama validation loss artışı **0,0256’dan 0,0223’e**, son accuracy farkı **3,19’dan 2,59 yüzde puana** düştü. Aynı ayarda pooled ROC-AUC **0,71826** oldu ve referansa göre iki ek yorgunluk klibi kaçırıldı. Her ayarda en iyi ve son epoch numaraları fold bazında aynı kaldı. Bu küçük farklar tek seed ve dört geliştirme fold’unda ölçüldü.

[Fold metrikleri](../outputs/hyperparameter-optimization/featuregru-mediapipe-weight-decay-1Auo9k1P/fold_metrics.csv) · [Ortalamalar ve standart sapmalar](../outputs/hyperparameter-optimization/featuregru-mediapipe-weight-decay-1Auo9k1P/fold_mean_std.csv) · [OOF metrikleri](../outputs/hyperparameter-optimization/featuregru-mediapipe-weight-decay-1Auo9k1P/pooled_metrics.csv) · [Loss eğrileri](../outputs/hyperparameter-optimization/featuregru-mediapipe-weight-decay-1Auo9k1P/weight_decay_overfitting_loss.svg) · [Accuracy eğrileri](../outputs/hyperparameter-optimization/featuregru-mediapipe-weight-decay-1Auo9k1P/weight_decay_overfitting_accuracy.svg) · [Pooled ROC](../outputs/hyperparameter-optimization/featuregru-mediapipe-weight-decay-1Auo9k1P/weight_decay_pooled_roc.svg)

## MediaPipe özellik ablasyonu

Üç yeni özellik kombinasyonu dört sürücü fold’unda MPS üzerinde eğitildi. Üç kanallı hidden size 32 referansının checkpoint’leri, eğitim kayıtları ve OOF tahminleri yeniden kullanıldı. Attention size 64, dropout 0, AdamW, weight decay 0,01, learning rate 0,001, batch size 16, en fazla 50 epoch, patience 10, seed 42 ve 0 worker tüm koşullarda sabitti. Checkpoint minimum validation loss ile seçildi.

`--mediapipe-features` için varsayılan `ear-mar-landmark-ok`. Ablasyon seçenekleri `ear-mar`, `ear-landmark-ok` ve `ear`. Seçim yeni config ve checkpoint’lerde kaydedilir. Eski üç kanallı checkpoint’ler varsayılan girişle yüklenebilir. Standardizasyon yalnızca ilgili fold’un training kliplerindeki geçerli karelerden öğrenildi. Geçersiz kareleri dizide tutup seçilen ölçümleri standardize uzayda sıfırla doldurduk. Bu değer training ortalamasına karşılık gelir. Maske kullanıldığında geçersiz karelerde 0, geçerli karelerde 1 olur. Maske çıkarıldığında sıfırların zamansal örüntüsü ölçüm başarısızlığı hakkında dolaylı sinyal taşıyabilir.

### Fold sonuçları

| Özellikler | Fold | Parametre | En iyi / son epoch | Accuracy | Precision | Recall | Specificity | F1 | Balanced accuracy | ROC-AUC | Validation loss | Eğitim süresi (sn) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| EAR + MAR + landmark_ok | 0 | 5794 | 28 / 38 | 0,6547 | 0,6513 | 0,6546 | 0,6548 | 0,6530 | 0,6547 | 0,6751 | 0,6628 | 95,94 |
| EAR + MAR + landmark_ok | 1 | 5794 | 12 / 22 | 0,6794 | 0,6636 | 0,6486 | 0,7068 | 0,6560 | 0,6777 | 0,7069 | 0,6511 | 51,96 |
| EAR + MAR + landmark_ok | 2 | 5794 | 12 / 22 | 0,7570 | 0,7829 | 0,6879 | 0,8216 | 0,7323 | 0,7547 | 0,8043 | 0,5488 | 57,95 |
| EAR + MAR + landmark_ok | 3 | 5794 | 13 / 23 | 0,6945 | 0,7153 | 0,5241 | 0,8319 | 0,6049 | 0,6780 | 0,6950 | 0,6280 | 58,12 |
| EAR + MAR | 0 | 5698 | 22 / 32 | 0,6394 | 0,6606 | 0,5619 | 0,7157 | 0,6072 | 0,6388 | 0,6885 | 0,6609 | 83,96 |
| EAR + MAR | 1 | 5698 | 10 / 20 | 0,6454 | 0,6087 | 0,6937 | 0,6024 | 0,6484 | 0,6481 | 0,7066 | 0,6341 | 45,65 |
| EAR + MAR | 2 | 5698 | 4 / 14 | 0,7291 | 0,8016 | 0,5838 | 0,8649 | 0,6756 | 0,7243 | 0,8071 | 0,5581 | 37,34 |
| EAR + MAR | 3 | 5698 | 9 / 19 | 0,6635 | 0,6949 | 0,4385 | 0,8448 | 0,5377 | 0,6417 | 0,6895 | 0,6298 | 49,24 |
| EAR + landmark_ok | 0 | 5698 | 1 / 11 | 0,4987 | 0,4962 | 0,6753 | 0,3249 | 0,5721 | 0,5001 | 0,5003 | 0,7165 | 28,68 |
| EAR + landmark_ok | 1 | 5698 | 14 / 24 | 0,6476 | 0,6085 | 0,7072 | 0,5944 | 0,6542 | 0,6508 | 0,6925 | 0,6467 | 58,81 |
| EAR + landmark_ok | 2 | 5698 | 14 / 24 | 0,7682 | 0,8689 | 0,6127 | 0,9135 | 0,7186 | 0,7631 | 0,8217 | 0,5683 | 65,34 |
| EAR + landmark_ok | 3 | 5698 | 3 / 13 | 0,6062 | 0,5821 | 0,4171 | 0,7586 | 0,4860 | 0,5879 | 0,6172 | 0,6684 | 32,64 |
| EAR | 0 | 5602 | 1 / 11 | 0,5166 | 0,5094 | 0,6959 | 0,3401 | 0,5882 | 0,5180 | 0,5120 | 0,7214 | 28,20 |
| EAR | 1 | 5602 | 19 / 29 | 0,6497 | 0,6109 | 0,7072 | 0,5984 | 0,6555 | 0,6528 | 0,6997 | 0,6333 | 69,54 |
| EAR | 2 | 5602 | 14 / 24 | 0,7318 | 0,7655 | 0,6416 | 0,8162 | 0,6981 | 0,7289 | 0,8125 | 0,5643 | 62,51 |
| EAR | 3 | 5602 | 2 / 12 | 0,6181 | 0,5808 | 0,5187 | 0,6983 | 0,5480 | 0,6085 | 0,6256 | 0,6699 | 29,45 |

### Fold ortalamaları ve örneklem standart sapmaları

| Metrik | EAR + MAR + landmark_ok | EAR + MAR | EAR + landmark_ok | EAR |
| --- | --- | --- | --- | --- |
| Accuracy | 0,6964 ± 0,0436 | 0,6693 ± 0,0411 | 0,6302 ± 0,1113 | 0,6291 ± 0,0890 |
| Precision | 0,7033 ± 0,0599 | 0,6915 ± 0,0815 | 0,6389 ± 0,1606 | 0,6167 ± 0,1080 |
| Recall | 0,6288 ± 0,0719 | 0,5695 ± 0,1046 | 0,6031 ± 0,1300 | 0,6409 ± 0,0863 |
| Specificity | 0,7538 ± 0,0870 | 0,7570 ± 0,1224 | 0,6478 ± 0,2517 | 0,6132 ± 0,2027 |
| F1 | 0,6616 ± 0,0526 | 0,6172 ± 0,0600 | 0,6077 ± 0,1009 | 0,6225 ± 0,0672 |
| Balanced accuracy | 0,6913 ± 0,0437 | 0,6632 ± 0,0409 | 0,6255 ± 0,1106 | 0,6271 ± 0,0881 |
| ROC-AUC | 0,7203 ± 0,0575 | 0,7229 ± 0,0567 | 0,6579 ± 0,1348 | 0,6625 ± 0,1264 |
| Validation loss | 0,6227 ± 0,0513 | 0,6207 ± 0,0440 | 0,6500 ± 0,0618 | 0,6472 ± 0,0661 |
| Eğitim süresi (sn) | 65,99 ± 20,17 | 54,04 ± 20,56 | 46,37 ± 18,40 | 47,43 ± 21,68 |

### Birleşik OOF sonuçları

Her koşul aynı 1.639 validation klibini bir kez puanladı. Confusion matrix satırları gerçek sınıfı, sütunları tahmini gösterir. Sınıf sırası normal, yorgun. Pozitif sınıf yorgunluktur.

| Özellikler | Accuracy | Precision | Recall | Specificity | F1 | Balanced accuracy | ROC-AUC | Confusion matrix |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| EAR + MAR + landmark_ok | 0,6943 | 0,6961 | 0,6289 | 0,7532 | 0,6608 | 0,6910 | 0,7193 | `[[650, 213], [288, 488]]` |
| EAR + MAR | 0,6669 | 0,6737 | 0,5747 | 0,7497 | 0,6203 | 0,6622 | 0,7174 | `[[647, 216], [330, 446]]` |
| EAR + landmark_ok | 0,6278 | 0,6067 | 0,6082 | 0,6454 | 0,6075 | 0,6268 | 0,6688 | `[[557, 306], [304, 472]]` |
| EAR | 0,6278 | 0,5995 | 0,6443 | 0,6130 | 0,6211 | 0,6287 | 0,6742 | `[[529, 334], [276, 500]]` |

### Overfitting

Accuracy farkı train accuracy eksi validation accuracy. Loss farkı validation loss eksi train loss. Validation loss artışı son epoch ile minimum validation loss arasındaki farktır.

| Özellikler | Accuracy farkı en iyi → son (yp) | Loss farkı en iyi → son | Validation loss artışı |
| --- | --- | --- | --- |
| EAR + MAR + landmark_ok | -0,09 → 3,19 | 0,0379 → 0,0786 | 0,0256 |
| EAR + MAR | 0,83 → 3,11 | 0,0122 → 0,0645 | 0,0302 |
| EAR + landmark_ok | 1,07 → 3,62 | 0,0069 → 0,0477 | 0,0145 |
| EAR | 1,53 → 4,60 | 0,0077 → 0,0429 | 0,0137 |

| Özellikler | Fold | Accuracy farkı en iyi → son (yp) | Loss farkı en iyi → son | Validation loss artışı |
| --- | --- | --- | --- | --- |
| EAR + MAR + landmark_ok | 0 | 6,16 → 8,18 | 0,1018 → 0,1494 | 0,0364 |
| EAR + MAR + landmark_ok | 1 | 1,84 → 7,92 | 0,0649 → 0,1018 | 0,0267 |
| EAR + MAR + landmark_ok | 2 | -8,17 → -6,85 | -0,0548 → -0,0097 | 0,0284 |
| EAR + MAR + landmark_ok | 3 | -0,19 → 3,49 | 0,0398 → 0,0729 | 0,0108 |
| EAR + MAR | 0 | 6,89 → 11,31 | 0,0826 → 0,1212 | 0,0256 |
| EAR + MAR | 1 | 4,55 → 6,90 | 0,0305 → 0,1101 | 0,0605 |
| EAR + MAR | 2 | -10,53 → -9,43 | -0,0916 → -0,0391 | 0,0175 |
| EAR + MAR | 3 | 2,42 → 3,67 | 0,0274 → 0,0656 | 0,0172 |
| EAR + landmark_ok | 0 | 13,19 → 17,05 | 0,0524 → 0,1189 | 0,0179 |
| EAR + landmark_ok | 1 | 1,85 → 4,42 | 0,0237 → 0,0472 | 0,0091 |
| EAR + landmark_ok | 2 | -13,27 → -8,15 | -0,0736 → -0,0309 | 0,0193 |
| EAR + landmark_ok | 3 | 2,49 → 1,17 | 0,0250 → 0,0558 | 0,0117 |
| EAR | 0 | 12,28 → 16,32 | 0,0643 → 0,1197 | 0,0141 |
| EAR | 1 | 2,24 → 4,33 | 0,0213 → 0,0443 | 0,0147 |
| EAR | 2 | -9,95 → -5,77 | -0,0800 → -0,0470 | 0,0166 |
| EAR | 3 | 1,55 → 3,50 | 0,0251 → 0,0548 | 0,0094 |

Üç kanallı referans en yüksek pooled ROC-AUC ve balanced accuracy değerlerini verdi. Maskeyi kaldırınca ROC-AUC 0,7193’ten 0,7174’e indi ve 42 ek yanlış negatif oluştu. MAR çıkarıldığında pooled ROC-AUC her iki maske koşulunda da yaklaşık 0,05 düştü. Yalnız EAR en yüksek recall’a ulaştı, ancak 334 yanlış pozitifle referansın 213 yanlış pozitifinin üzerine çıktı. Daha düşük validation loss artışı bazı ablasyonlarda daha düşük genelleme performansıyla birlikte görüldü. Giriş genişliği değiştikçe GRU parametre sayısı da değişti. Sonuçlar tek seed ve geliştirme fold’larıyla sınırlıdır.

[Fold metrikleri](../outputs/feature-ablation/featuregru-mediapipe-ablation-O5FU1PzE/fold_metrics.csv) · [Ortalama ve standart sapmalar](../outputs/feature-ablation/featuregru-mediapipe-ablation-O5FU1PzE/fold_mean_std.csv) · [OOF metrikleri](../outputs/feature-ablation/featuregru-mediapipe-ablation-O5FU1PzE/pooled_metrics.csv) · [Confusion matrix](../outputs/feature-ablation/featuregru-mediapipe-ablation-O5FU1PzE/ablation_pooled_confusion.svg) · [ROC eğrileri](../outputs/feature-ablation/featuregru-mediapipe-ablation-O5FU1PzE/ablation_pooled_roc.svg) · [Loss grafikleri](../outputs/feature-ablation/featuregru-mediapipe-ablation-O5FU1PzE/ablation_overfitting_loss.svg) · [Accuracy grafikleri](../outputs/feature-ablation/featuregru-mediapipe-ablation-O5FU1PzE/ablation_overfitting_accuracy.svg)

## Deneysel sınırlılıklar

- Checkpoint her fold’un kendi validation loss’uyla seçildi. Sonuçlar geliştirme protokolüne ait. Bağımsız test performansı ölçülmedi.
- EfficientNet cache’inin sayısal yeniden üretim farkı açıklanamadı. Fusion’ın tam kimlik eşleşmesi, kaynağı doğrulanmış kare bazlı bir EfficientNet manifestinin yerini tutmaz.
- MediaPipe geçersizlik oranı sınıfa göre farklıydı. Ablasyon açık maske kanalının katkısını ölçtü. Sıfır dolgunun dolaylı sinyali ayrıştırılmadı.
- Pooled ROC-AUC farklı fold checkpoint’lerinden gelen skorları birlikte sıralar. Fold ortalaması her fold’a eşit ağırlık verir.
- Benchmark’lar kısa ve ısınmış batch ölçümleridir. RAM ön yükleme, worker açılışı ve cache çıkarımı tahmini epoch sürelerine dahil edilmedi. Model metrikleri tek seed’e aittir.

## MediaPipe zamansal özellik araştırması

Analiz 15 sürücüden 1.639 development klibini kapsadı. Fold 0–3 sırasıyla 391, 471, 358 ve 419 klip içerdi. Her klip bir kez, kendi validation fold’unda değerlendirildi. Model eğitimi yapılmadı, bağımsız test kümesi kullanılmadı ve MediaPipe cache dosyaları değişmedi.

### Tanımlar ve geçersiz kareler

100 karelik klipler 10 FPS olduğundan örnek aralığı 0,1 saniyedir. EAR ve MAR ham cache değerleriyle hesaplandı. `landmark_ok=false` kareleri için ölçüm tanımsızdır. Klip özetlerinde gözlemlenemeyen özellikler eksik olarak kalır.

| Özellik | Kare veya olay düzeyi hesap | Klip skoru |
| --- | --- | --- |
| Delta EAR | ΔEAR(t) = EAR(t) − EAR(t−1). İki ardışık karenin de geçerli olması gerekir. İlk kare ve boşluktan hemen sonraki kare için tanımsızdır. | Geçerli mutlak deltaların ortalaması |
| Delta MAR | ΔMAR(t) = MAR(t) − MAR(t−1). Delta EAR ile aynı geçerlilik kuralı. | Geçerli mutlak deltaların ortalaması |
| Rolling EAR mean | Geriye dönük beş ardışık karenin EAR ortalaması, ΣEAR/5. Pencere 0,5 saniyelik örnekleme bloğudur ve tamamı geçerli olmalıdır. | Geçerli pencere ortalamalarının ortalaması |
| Rolling EAR standard deviation | Aynı pencere için √(Σ(EAR − pencere ortalaması)²/5). | Geçerli pencere standart sapmalarının ortalaması |
| EAR tabanlı PERCLOS tahmini | Geçerli karede EAR, fold eşiğinin altındaysa kare kapalı işaretlenir. | Kapalı işaretlenen geçerli kare sayısı / geçerli kare sayısı |
| Eye closure duration | Birbirine bitişik kapalı karelerden oluşan her dizinin uzunluğu / 10. Açık veya geçersiz kare diziyi keser. Klip kenarı ve geçersiz kareyle sınırlanan diziler sansürlü işaretlenir. | En uzun gözlenen süre. Geçerli kare var ve kapanma yoksa 0. Olayların ortalama süresi ayrıca CSV’de |
| Göz kapanma sıklığı | Yalnızca iki geçerli kare arasındaki açık→kapalı geçişler sayılır. Kesinti sonrası ve ilk karede başlangıç bilinmediği için sayılmaz. | Başlangıç sayısı × 600 / geçerli ardışık kare çifti sayısı. Payda sıfırsa tanımsız |

Her fold için önce training bölümündeki normal kliplerin geçerli EAR değerlerinden sürücü başına medyan hesaplandı. Sürücü medyanlarının medyanı 0,8 ile çarpılarak tek eşik elde edildi. Fold 0–3 eşikleri sırasıyla **0,24844, 0,24844, 0,24660 ve 0,25272**. Sürücü başına medyan, farklı klip sayılarının eşik üzerindeki ağırlığını dengeler. 0,8 çarpanı sabit bir analiz tercihidir. PERCLOS burada EAR eşiği altında geçirilen gözlenebilir zaman payının tahminidir. Göz kapağı kapanma yüzdesi ölçülmedi ve kapanma etiketleriyle kalibrasyon yapılmadı.

### Sınıf ve fold karşılaştırması

Tek değişkenli ROC-AUC için skor yönü ilgili training bölümünde belirlendi ve validation’a sabit uygulandı. Validation’da gözlenen klipler kullanıldı. Üç normal klipte beş ardışık geçerli kare bulunmadığı için rolling özellikleri 1.636 kliple değerlendirildi. Diğer özelliklerde 1.639 klip vardı. Medyanlar dört validation bölümünün birleştirilmiş dağılımından, AUC ortalama ve örneklem standart sapması dört fold’dan hesaplandı.

| Özellik | Normal medyan | Yorgun medyan | Fold 0 | Fold 1 | Fold 2 | Fold 3 | Ortalama ± SS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Mutlak Delta EAR | 0,01989 | 0,02263 | 0,399 | 0,597 | 0,587 | 0,557 | 0,535 ± 0,092 |
| Mutlak Delta MAR | 0,00291 | 0,00248 | 0,693 | 0,467 | 0,590 | 0,573 | 0,581 ± 0,093 |
| Rolling EAR mean | 0,31498 | 0,28848 | 0,542 | 0,667 | 0,796 | 0,618 | 0,656 ± 0,107 |
| Rolling EAR std | 0,01979 | 0,02390 | 0,423 | 0,618 | 0,622 | 0,581 | 0,561 ± 0,094 |
| PERCLOS tahmini | %5,0 | %15,0 | 0,506 | 0,706 | 0,837 | 0,628 | 0,669 ± 0,139 |
| En uzun kapanma | 0,2 sn | 0,5 sn | 0,518 | 0,712 | 0,828 | 0,627 | 0,672 ± 0,131 |
| Kapanma sıklığı | 18,18/dk | 30,30/dk | 0,460 | 0,680 | 0,763 | 0,612 | 0,629 ± 0,128 |

Yorgun kliplerin rolling EAR ortalaması medyanı 15 sürücünün tamamında daha düşüktü. PERCLOS ve en uzun kapanma medyanları 11 sürücüde, kapanma sıklığı sekiz sürücüde daha yüksekti. Sınıflar bir aradayken sürücü medyanları PERCLOS için %1–53, süre için 0,1–1,5 saniye ve sıklık için 6,06–54,55/dk aralığındaydı. Kapanma ölçülerinin Fold 0’da Fold 2’ye göre belirgin biçimde daha düşük ROC-AUC vermesi, sürücüler arası aktarımın değişken olduğunu gösteriyor.

Birleşik validation verisinde Spearman ρ, PERCLOS ile en uzun kapanma arasında **0,94**, sıklıkla **0,85** ve rolling EAR ortalamasıyla **−0,78** oldu. Mutlak Delta EAR ile rolling EAR standart sapması arasındaki ρ **0,98** idi. Bu yüksek ilişkiler sonraki deneylerde özelliklerin benzer sinyal taşıyabileceğini düşündürüyor. Sınıf içi korelasyonlar ayrıca kaydedildi.

Geçerli kare ortalaması normal kliplerde 97,46, yorgun kliplerde 99,63’tü. Böylece geçersiz kareyi kapalı saymasak da gözlenebilirlik ve pencere bütünlüğü sınıflar arasında farklı kalıyor. Toplam 7.496 kapanma dizisinin 604’ü klip sınırı veya geçersiz kare nedeniyle sansürlüydü. Süreler gözlenen alt sınırdır. 10 saniyelik kliplerden dakikaya ölçeklenen sıklık, kısa klip oynaklığı taşır. Tek eşik etrafındaki ardışık geçişler gerçek göz kırpma sayısı olarak yorumlanmamalıdır.

[Histogramlar](../outputs/feature-validation/mediapipe-temporal-knjkr7fz/histogram.svg) · [Boxplotlar](../outputs/feature-validation/mediapipe-temporal-knjkr7fz/boxplot.svg) · [Sürücü grafikleri](../outputs/feature-validation/mediapipe-temporal-knjkr7fz/drivers.svg) · [Zamansal profiller](../outputs/feature-validation/mediapipe-temporal-knjkr7fz/temporal_profiles.svg) · [Spearman grafiği](../outputs/feature-validation/mediapipe-temporal-knjkr7fz/spearman.svg) · [Klip CSV](../outputs/feature-validation/mediapipe-temporal-knjkr7fz/validation_clips.csv) · [Fold ROC-AUC](../outputs/feature-validation/mediapipe-temporal-knjkr7fz/fold_discrimination.csv)

## FeatureGRU nedensel zamansal özellik deneyleri

Ablasyonda en yüksek pooled ROC-AUC ve balanced accuracy değerlerini veren EAR + MAR + `landmark_ok` modeli referans alındı. Referansın dört checkpoint’i ve OOF kayıtları yeniden kullanıldı. Beş ek özellik kombinasyonu dört sürücü fold’unda MPS ile eğitildi. Hidden size 32, attention size 64, dropout 0, AdamW weight decay 0,01, learning rate 0,001, batch size 16, en fazla 50 epoch, patience 10, seed 42 ve num workers 0 tüm koşullarda sabitti. Checkpoint minimum validation loss ile seçildi. Bağımsız test kullanılmadı.

Her ek kanal, o an ve geçmiş üzerinden kare başına yeniden hesaplandı. 10 FPS’de Rolling EAR Mean mevcut kare dahil beş ardışık geçerli EAR değerinin ortalamasıdır. İlk dört karede ve eksik ölçüm içeren pencerelerde tanımsız kalır. Rolling PERCLOS mevcut kare dahil en çok 20 karede eşiğin altındaki geçerli karelerin tüm geçerli karelere oranıdır. Klip başında pencere gözlenen geçmiş kadar kısadır. Pencerede geçmişteki geçersiz kareler pay ve paydadan çıkarılır, mevcut kare geçersizse kanal tanımsızdır. Kapanma süresi mevcut kesintisiz kapalı dizideki kare sayısının 0,1 saniyeyle çarpımıdır. Geçerli açık karede sıfırdır. Geçersiz kare süreyi sıfırlar ve kendi ölçümü tanımsızdır. Klip başında süren kapanmanın başlangıcı gözlenemediğinden süre klipteki ilk örnekten itibaren sayılır.

Fold eşiği, training normal kliplerinde sürücü başına geçerli EAR medyanlarının medyanının 0,8 katıdır. Referans ölçümleri ve ek kanallar yalnızca training fold’dan hesaplanan ortalama ve standart sapmayla standardize edildi. Tanımsız ek ölçümler fit dışında tutuldu ve standardizasyondan sonra 0 ile dolduruldu. `landmark_ok` korundu. Sıraya göre ek kanallar `--temporal-features` ile seçilebilir. Seçim config ve checkpoint metadata’sına, eşik ve ek kanal ölçekleri config dosyasına kaydedildi. Cache dosyaları değişmedi.

### Fold ve pooled sonuçları

| Koşul | Fold | Parametre | En iyi / son epoch | Accuracy | Precision | Recall | Specificity | F1 | Balanced accuracy | ROC-AUC | Validation loss | Eğitim (sn) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Referans | 0 | 5794 | 28 / 38 | 0,6547 | 0,6513 | 0,6546 | 0,6548 | 0,6530 | 0,6547 | 0,6751 | 0,6628 | 95,94 |
| Referans | 1 | 5794 | 12 / 22 | 0,6794 | 0,6636 | 0,6486 | 0,7068 | 0,6560 | 0,6777 | 0,7069 | 0,6511 | 51,96 |
| Referans | 2 | 5794 | 12 / 22 | 0,7570 | 0,7829 | 0,6879 | 0,8216 | 0,7323 | 0,7547 | 0,8043 | 0,5488 | 57,95 |
| Referans | 3 | 5794 | 13 / 23 | 0,6945 | 0,7153 | 0,5241 | 0,8319 | 0,6049 | 0,6780 | 0,6950 | 0,6280 | 58,12 |
| + Rolling EAR Mean | 0 | 5890 | 15 / 25 | 0,6343 | 0,6269 | 0,6495 | 0,6193 | 0,6380 | 0,6344 | 0,6661 | 0,6716 | 64,28 |
| + Rolling EAR Mean | 1 | 5890 | 18 / 28 | 0,6582 | 0,6169 | 0,7252 | 0,5984 | 0,6667 | 0,6618 | 0,7140 | 0,6258 | 68,84 |
| + Rolling EAR Mean | 2 | 5890 | 7 / 17 | 0,7179 | 0,7687 | 0,5954 | 0,8324 | 0,6710 | 0,7139 | 0,7889 | 0,5550 | 46,77 |
| + Rolling EAR Mean | 3 | 5890 | 24 / 34 | 0,6897 | 0,6993 | 0,5348 | 0,8147 | 0,6061 | 0,6747 | 0,6996 | 0,6312 | 88,37 |
| + PERCLOS | 0 | 5890 | 18 / 28 | 0,6343 | 0,6364 | 0,6134 | 0,6548 | 0,6247 | 0,6341 | 0,6771 | 0,6599 | 74,63 |
| + PERCLOS | 1 | 5890 | 1 / 11 | 0,6582 | 0,6406 | 0,6261 | 0,6867 | 0,6333 | 0,6564 | 0,6542 | 0,6617 | 27,37 |
| + PERCLOS | 2 | 5890 | 7 / 17 | 0,7626 | 0,8667 | 0,6012 | 0,9135 | 0,7099 | 0,7573 | 0,8144 | 0,5447 | 46,36 |
| + PERCLOS | 3 | 5890 | 17 / 27 | 0,6516 | 0,6434 | 0,4920 | 0,7802 | 0,5576 | 0,6361 | 0,6827 | 0,6377 | 70,31 |
| + Kapanma süresi | 0 | 5890 | 1 / 11 | 0,5320 | 0,5433 | 0,3557 | 0,7056 | 0,4299 | 0,5306 | 0,5836 | 0,6895 | 29,57 |
| + Kapanma süresi | 1 | 5890 | 18 / 28 | 0,6454 | 0,5993 | 0,7477 | 0,5542 | 0,6653 | 0,6510 | 0,7054 | 0,6518 | 69,77 |
| + Kapanma süresi | 2 | 5890 | 7 / 17 | 0,7207 | 0,7589 | 0,6185 | 0,8162 | 0,6815 | 0,7174 | 0,7918 | 0,5632 | 47,12 |
| + Kapanma süresi | 3 | 5890 | 17 / 27 | 0,6730 | 0,6603 | 0,5508 | 0,7716 | 0,6006 | 0,6612 | 0,6925 | 0,6311 | 71,32 |
| + Rolling EAR Mean + PERCLOS | 0 | 5986 | 23 / 33 | 0,6317 | 0,6389 | 0,5928 | 0,6701 | 0,6150 | 0,6314 | 0,6610 | 0,6717 | 86,62 |
| + Rolling EAR Mean + PERCLOS | 1 | 5986 | 1 / 11 | 0,6497 | 0,6213 | 0,6577 | 0,6426 | 0,6389 | 0,6501 | 0,6826 | 0,6504 | 27,42 |
| + Rolling EAR Mean + PERCLOS | 2 | 5986 | 8 / 18 | 0,7430 | 0,8045 | 0,6185 | 0,8595 | 0,6993 | 0,7390 | 0,8017 | 0,5520 | 49,25 |
| + Rolling EAR Mean + PERCLOS | 3 | 5986 | 9 / 19 | 0,6587 | 0,6375 | 0,5455 | 0,7500 | 0,5879 | 0,6477 | 0,6939 | 0,6264 | 49,86 |
| + Rolling EAR Mean + PERCLOS + Kapanma süresi | 0 | 6082 | 30 / 40 | 0,6803 | 0,6667 | 0,7113 | 0,6497 | 0,6883 | 0,6805 | 0,6911 | 0,6706 | 102,07 |
| + Rolling EAR Mean + PERCLOS + Kapanma süresi | 1 | 6082 | 1 / 11 | 0,6412 | 0,6293 | 0,5811 | 0,6948 | 0,6042 | 0,6379 | 0,6776 | 0,6416 | 26,23 |
| + Rolling EAR Mean + PERCLOS + Kapanma süresi | 2 | 6082 | 5 / 15 | 0,7598 | 0,8718 | 0,5896 | 0,9189 | 0,7034 | 0,7543 | 0,8276 | 0,5473 | 39,44 |
| + Rolling EAR Mean + PERCLOS + Kapanma süresi | 3 | 6082 | 8 / 18 | 0,6587 | 0,6447 | 0,5241 | 0,7672 | 0,5782 | 0,6457 | 0,6792 | 0,6319 | 45,73 |

### Dört fold ortalaması ve örneklem standart sapması

| Metrik | Referans | + Rolling EAR Mean | + PERCLOS | + Kapanma süresi | + Rolling EAR Mean + PERCLOS | + Rolling EAR Mean + PERCLOS + Kapanma süresi |
| --- | --- | --- | --- | --- | --- | --- |
| Accuracy | 0,6964 ± 0,0436 | 0,6750 ± 0,0365 | 0,6766 ± 0,0582 | 0,6428 ± 0,0801 | 0,6708 ± 0,0494 | 0,6850 ± 0,0524 |
| Precision | 0,7033 ± 0,0599 | 0,6779 ± 0,0708 | 0,6967 ± 0,1133 | 0,6404 ± 0,0923 | 0,6755 ± 0,0863 | 0,7031 ± 0,1135 |
| Recall | 0,6288 ± 0,0719 | 0,6262 ± 0,0810 | 0,5832 ± 0,0616 | 0,5682 ± 0,1635 | 0,6036 ± 0,0471 | 0,6015 ± 0,0788 |
| Specificity | 0,7538 ± 0,0870 | 0,7162 ± 0,1245 | 0,7588 ± 0,1160 | 0,7119 ± 0,1145 | 0,7305 ± 0,0973 | 0,7577 ± 0,1179 |
| F1 | 0,6616 ± 0,0526 | 0,6454 ± 0,0301 | 0,6314 ± 0,0623 | 0,5943 ± 0,1151 | 0,6353 ± 0,0475 | 0,6435 ± 0,0617 |
| Balanced accuracy | 0,6913 ± 0,0437 | 0,6712 ± 0,0331 | 0,6710 ± 0,0584 | 0,6400 ± 0,0786 | 0,6671 ± 0,0487 | 0,6796 ± 0,0531 |
| ROC-AUC | 0,7203 ± 0,0575 | 0,7172 ± 0,0519 | 0,7071 ± 0,0726 | 0,6934 ± 0,0854 | 0,7098 ± 0,0628 | 0,7189 ± 0,0727 |
| Validation loss | 0,6227 ± 0,0513 | 0,6209 ± 0,0485 | 0,6260 ± 0,0553 | 0,6339 ± 0,0530 | 0,6251 ± 0,0522 | 0,6229 ± 0,0530 |
| Eğitim (sn) | 65,99 ± 20,17 | 67,06 ± 17,09 | 54,67 ± 22,04 | 54,44 ± 19,93 | 53,29 ± 24,55 | 53,37 ± 33,47 |

### Birleşik OOF

Her koşul aynı 1.639 validation klibini bir kez puanladı. Confusion matrix satırları gerçek, sütunları tahmin edilen etikettir. Sınıf sırası normal ve yorgundur.

| Koşul | Accuracy | Precision | Recall | Specificity | F1 | Balanced accuracy | ROC-AUC | Confusion matrix |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Referans | 0,6943 | 0,6961 | 0,6289 | 0,7532 | 0,6608 | 0,6910 | 0,7193 | `[[650, 213], [288, 488]]` |
| + Rolling EAR Mean | 0,6736 | 0,6631 | 0,6314 | 0,7115 | 0,6469 | 0,6715 | 0,7161 | `[[614, 249], [286, 490]]` |
| + PERCLOS | 0,6736 | 0,6807 | 0,5851 | 0,7532 | 0,6292 | 0,6691 | 0,7048 | `[[650, 213], [322, 454]]` |
| + Kapanma süresi | 0,6419 | 0,6348 | 0,5735 | 0,7034 | 0,6026 | 0,6384 | 0,6955 | `[[607, 256], [331, 445]]` |
| + Rolling EAR Mean + PERCLOS | 0,6681 | 0,6638 | 0,6057 | 0,7242 | 0,6334 | 0,6649 | 0,7069 | `[[625, 238], [306, 470]]` |
| + Rolling EAR Mean + PERCLOS + Kapanma süresi | 0,6809 | 0,6858 | 0,6018 | 0,7520 | 0,6410 | 0,6769 | 0,7161 | `[[649, 214], [309, 467]]` |

### Overfitting

Accuracy farkı train accuracy eksi validation accuracy. Loss farkı validation loss eksi train loss. Validation loss artışı son epoch ile minimum validation loss arasındaki farktır.

| Koşul | Accuracy farkı en iyi → son (yp) | Loss farkı en iyi → son | Validation loss artışı |
| --- | --- | --- | --- |
| Referans | -0,09 → 3,19 | 0,0379 → 0,0786 | 0,0256 |
| + Rolling EAR Mean | 1,53 → 4,57 | 0,0280 → 0,0882 | 0,0374 |
| + PERCLOS | -1,61 → 5,31 | 0,0104 → 0,0725 | 0,0252 |
| + Kapanma süresi | 2,65 → 4,74 | 0,0164 → 0,0693 | 0,0179 |
| + Rolling EAR Mean + PERCLOS | 0,24 → 4,33 | 0,0189 → 0,0832 | 0,0315 |
| + Rolling EAR Mean + PERCLOS + Kapanma süresi | -2,98 → 4,10 | 0,0073 → 0,0782 | 0,0313 |

| Koşul | Fold | Accuracy farkı en iyi → son (yp) | Loss farkı en iyi → son | Validation loss artışı |
| --- | --- | --- | --- | --- |
| Referans | 0 | 6,16 → 8,18 | 0,1018 → 0,1494 | 0,0364 |
| Referans | 1 | 1,84 → 7,92 | 0,0649 → 0,1018 | 0,0267 |
| Referans | 2 | -8,17 → -6,85 | -0,0548 → -0,0097 | 0,0284 |
| Referans | 3 | -0,19 → 3,49 | 0,0398 → 0,0729 | 0,0108 |
| + Rolling EAR Mean | 0 | 6,52 → 8,32 | 0,0870 → 0,1039 | 0,0006 |
| + Rolling EAR Mean | 1 | 5,50 → 7,50 | 0,0483 → 0,1301 | 0,0703 |
| + Rolling EAR Mean | 2 | -8,01 → -4,44 | -0,0815 → -0,0168 | 0,0222 |
| + Rolling EAR Mean | 3 | 2,09 → 6,92 | 0,0582 → 0,1355 | 0,0567 |
| + PERCLOS | 0 | 6,85 → 12,00 | 0,0804 → 0,1262 | 0,0234 |
| + PERCLOS | 1 | -6,14 → 7,47 | -0,0004 → 0,0935 | 0,0318 |
| + PERCLOS | 2 | -12,09 → -4,94 | -0,0930 → -0,0296 | 0,0194 |
| + PERCLOS | 3 | 4,93 → 6,71 | 0,0547 → 0,0997 | 0,0259 |
| + Kapanma süresi | 0 | 9,30 → 12,02 | 0,0261 → 0,1015 | 0,0040 |
| + Kapanma süresi | 1 | 7,20 → 8,73 | 0,0740 → 0,1355 | 0,0509 |
| + Kapanma süresi | 2 | -8,76 → -5,83 | -0,0801 → -0,0260 | 0,0092 |
| + Kapanma süresi | 3 | 2,86 → 4,02 | 0,0455 → 0,0661 | 0,0073 |
| + Rolling EAR Mean + PERCLOS | 0 | 8,94 → 8,61 | 0,1173 → 0,1609 | 0,0244 |
| + Rolling EAR Mean + PERCLOS | 1 | -2,47 → 6,94 | -0,0072 → 0,0849 | 0,0252 |
| + Rolling EAR Mean + PERCLOS | 2 | -8,26 → -2,95 | -0,0682 → 0,0233 | 0,0572 |
| + Rolling EAR Mean + PERCLOS | 3 | 2,74 → 4,71 | 0,0337 → 0,0637 | 0,0190 |
| + Rolling EAR Mean + PERCLOS + Kapanma süresi | 0 | 3,44 → 10,23 | 0,1177 → 0,1510 | 0,0184 |
| + Rolling EAR Mean + PERCLOS + Kapanma süresi | 1 | -4,96 → 5,27 | -0,0271 → 0,0798 | 0,0317 |
| + Rolling EAR Mean + PERCLOS + Kapanma süresi | 2 | -12,82 → -3,85 | -0,0948 → 0,0112 | 0,0557 |
| + Rolling EAR Mean + PERCLOS + Kapanma süresi | 3 | 2,41 → 4,77 | 0,0336 → 0,0709 | 0,0193 |

Üç kanallı referans en yüksek pooled accuracy, F1, balanced accuracy ve ROC-AUC değerlerini korudu. Beş yeni koşul arasında üç ek kanalı birleştiren koşul en yüksek pooled ROC-AUC değerine ulaştı (0,71614). Referansa göre 21 ek yanlış negatif ve bir ek yanlış pozitif üretti. Rolling EAR Mean tek başına benzer pooled ROC-AUC verdi (0,71606) ve iki daha az yanlış negatif karşılığında 36 ek yanlış pozitif üretti. Ortalama son epoch accuracy farkı tüm ek kanal koşullarında referansın 3,19 yüzde puanını aştı. Kapanma süresi tek başına validation loss artışını 0,0256’dan 0,0179’a düşürdü ancak en düşük pooled balanced accuracy’yi verdi (%63,84). Bu sonuçlarla referans korundu.

Yeni kanal başına GRU giriş ağırlıklarına 96 parametre eklendi. Sonuçlar tek seed ve geliştirme fold’larına aittir. Eşik altı EAR, göz kapağı kapanma ölçümünün yaklaşık göstergesidir.

[Fold metrikleri](../outputs/feature-ablation/featuregru-temporal-MqanoFlC/fold_metrics.csv) · [Ortalama ve standart sapmalar](../outputs/feature-ablation/featuregru-temporal-MqanoFlC/fold_mean_std.csv) · [OOF metrikleri](../outputs/feature-ablation/featuregru-temporal-MqanoFlC/pooled_metrics.csv) · [Confusion matrix](../outputs/feature-ablation/featuregru-temporal-MqanoFlC/temporal_pooled_confusion.svg) · [ROC eğrileri](../outputs/feature-ablation/featuregru-temporal-MqanoFlC/temporal_pooled_roc.svg) · [Loss grafikleri](../outputs/feature-ablation/featuregru-temporal-MqanoFlC/temporal_overfitting_loss.svg) · [Accuracy grafikleri](../outputs/feature-ablation/featuregru-temporal-MqanoFlC/temporal_overfitting_accuracy.svg)

## Relative EAR pilotu

Fold 0 ve 1’de EAR kanalı, klibin geçerli EAR değerlerinden hesaplanan 90. yüzdeliğe bölündü. P90, `1e-8` veya daha küçükse payda 1 alındı. Geçerli karesi olmayan klipte yüzdelik hesaplanmaz. MAR ve `landmark_ok` korundu. Dönüşümden sonra ölçüm kanallarının ortalama ve standart sapmaları yalnızca ilgili fold’un training kliplerindeki geçerli karelerden öğrenildi. Geçersiz kareler standartlaştırılmış uzayda `[0, 0, 0]` olarak kaldı. P90 bütün klibi kullandığı için bu normalizasyon klip tamamlandıktan sonraki sınıflandırma için uygundur ve erken zaman adımlarında gelecek kareleri de hesaba katar.

Üç kanallı, 5.794 parametreli hidden size 32 Attention referansının ayarları korundu. Attention size 64, dropout 0, AdamW weight decay 0,01, learning rate 0,001, batch size 16, en fazla 50 epoch, patience 10, seed 42, MPS ve 0 worker kullanıldı. Minimum validation loss checkpoint’leri karşılaştırıldı. Confusion matrix satırları gerçek, sütunları tahmin edilen sınıftır. Sıra normal ve yorgundur.

| Fold | Model | En iyi epoch | Accuracy | Recall | F1 | ROC-AUC | Confusion matrix |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| 0 | Referans | 28 | %65,47 | %65,46 | 0,6530 | 0,6751 | `[[129, 68], [67, 127]]` |
| 0 | Relative EAR | 11 | %62,40 | %55,15 | 0,5928 | 0,6868 | `[[137, 60], [87, 107]]` |
| 1 | Referans | 12 | %67,94 | %64,86 | 0,6560 | 0,7069 | `[[176, 73], [78, 144]]` |
| 1 | Relative EAR | 12 | %64,12 | %75,23 | 0,6640 | 0,7265 | `[[135, 114], [55, 167]]` |

Relative EAR iki fold’da da ROC-AUC’yi artırdı, accuracy’yi düşürdü. Fold 0’da 20 ek yanlış negatif oluştu. Fold 1’de 23 daha az yanlış negatif karşılığında 41 ek yanlış pozitif oluştu. Recall ve F1 yönü fold’lar arasında değişti. Bu, iki fold’luk bir pilot bulgusudur. Fold 2–3 çalıştırılmadı, bağımsız test kümesi kullanılmadı ve MediaPipe cache değişmedi.

[Çalıştırıcı](../scripts/experiments/relative_ear_pilot.py) · [Karşılaştırma CSV’si](../outputs/feature-ablation/featuregru-relative-ear-ecyxb4s1/comparison.csv)

### Ham EAR ile birlikte Relative EAR pilotu

İkinci pilot `[EAR, Relative EAR, MAR, landmark_ok]` kullandı. EAR/P90 ve eksik ölçüm kuralları önceki pilotla aynıydı. Üç ölçüm kanalı yalnızca training fold’daki geçerli karelerden standardize edildi. Geçersiz kareler dört sıfırla temsil edildi. Girdi genişliğinin 3’ten 4’e çıkmasıyla parametre sayısı 5.794’ten 5.890’a yükseldi. Diğer eğitim ayarları aynı kaldı. Yalnız Fold 0 ve 1 MPS üzerinde eğitildi. En iyi checkpoint epoch’ları 16 ve 6 idi.

| Fold | Model | Accuracy | Recall | F1 | ROC-AUC | Confusion matrix |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| 0 | Referans | %65,47 | %65,46 | 0,6530 | 0,6751 | `[[129, 68], [67, 127]]` |
| 0 | EAR yerine Relative EAR | %62,40 | %55,15 | 0,5928 | 0,6868 | `[[137, 60], [87, 107]]` |
| 0 | Ham EAR + Relative EAR | %66,50 | %74,23 | 0,6874 | 0,6794 | `[[116, 81], [50, 144]]` |
| 1 | Referans | %67,94 | %64,86 | 0,6560 | 0,7069 | `[[176, 73], [78, 144]]` |
| 1 | EAR yerine Relative EAR | %64,12 | %75,23 | 0,6640 | 0,7265 | `[[135, 114], [55, 167]]` |
| 1 | Ham EAR + Relative EAR | %62,42 | %65,77 | 0,6226 | 0,6993 | `[[148, 101], [76, 146]]` |

Dört kanallı model Fold 0’da referansa göre 17 daha az yanlış negatif ve 13 ek yanlış pozitif verdi. Fold 1’de iki daha az yanlış negatif ve 28 ek yanlış pozitif verdi. ROC-AUC her iki fold’da da EAR’ın değiştirildiği pilotun altında kaldı. Dört kanallı girdinin katkısı iki fold arasında tutarlı değildi. P90 bütün klibi kullandığından sonuçlar klip sonu sınıflandırmasına aittir. Bağımsız test kullanılmadı ve cache değiştirilmedi.

[Çalıştırma komutu](../scripts/experiments/README.md#relative-ear-pilotu) · [Karşılaştırma CSV’si](../outputs/feature-ablation/featuregru-relative-ear-dp_s5lu9/comparison.csv)

### Relative EAR dört fold sonuçları

Fold 0 ve 1 checkpoint’leri yeniden kullanıldı. Yalnızca Fold 2 ve 3, iki Relative EAR seçeneği için yeniden başlatılan modellerle eğitildi. Hidden size 32, attention size 64, dropout 0, AdamW weight decay 0,01, learning rate 0,001, batch size 16, en fazla 50 epoch, patience 10, seed 42, MPS ve sıfır worker korundu. Checkpoint seçimi minimum validation loss ile yapıldı. Cache ve bağımsız test kümesi üzerinde işlem yapılmadı.

Aşağıdaki macro sonuçlarda dört fold eşit ağırlıklıdır. Standart sapma örneklem standart sapmasıdır.

| Metrik | Ham EAR referansı | EAR yerine Relative EAR | Ham EAR + Relative EAR |
| --- | --- | --- | --- |
| Accuracy | 0,6964 ± 0,0436 | 0,6595 ± 0,0323 | 0,6793 ± 0,0494 |
| Precision | 0,7033 ± 0,0599 | 0,6741 ± 0,0711 | 0,6908 ± 0,0990 |
| Recall | 0,6288 ± 0,0719 | 0,5820 ± 0,1169 | 0,6233 ± 0,1050 |
| Specificity | 0,7538 ± 0,0870 | 0,7279 ± 0,1407 | 0,7249 ± 0,1545 |
| F1 | 0,6616 ± 0,0526 | 0,6153 ± 0,0392 | 0,6464 ± 0,0534 |
| Balanced accuracy | 0,6913 ± 0,0437 | 0,6550 ± 0,0269 | 0,6741 ± 0,0468 |
| ROC-AUC | 0,7203 ± 0,0575 | 0,7162 ± 0,0212 | 0,7169 ± 0,0523 |

Pooled OOF sonuçları aynı 1.639 validation klibini kapsar. Confusion matrix satırları gerçek, sütunları tahmin edilen sınıfı gösterir. Sıra normal ve yorgundur.

| Model | Accuracy | Precision | Recall | Specificity | F1 | Balanced accuracy | ROC-AUC | Confusion matrix |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Ham EAR referansı | 0,6943 | 0,6961 | 0,6289 | 0,7532 | 0,6608 | 0,6910 | 0,7193 | `[[650, 213], [288, 488]]` |
| EAR yerine Relative EAR | 0,6583 | 0,6543 | 0,5902 | 0,7196 | 0,6206 | 0,6549 | 0,7044 | `[[621, 242], [318, 458]]` |
| Ham EAR + Relative EAR | 0,6754 | 0,6676 | 0,6263 | 0,7196 | 0,6463 | 0,6729 | 0,7121 | `[[621, 242], [290, 486]]` |

#### Overfitting

Accuracy farkı train accuracy eksi validation accuracy, loss farkı validation loss eksi train loss olarak hesaplandı. Aşağıda dört fold ortalaması verilmiştir.

| Model | Accuracy farkı en iyi → son (yp) | Loss farkı en iyi → son | Validation loss artışı |
| --- | --- | --- | --- |
| Ham EAR referansı | -0,09 → 3,19 | 0,0379 → 0,0786 | 0,0256 |
| EAR yerine Relative EAR | 2,61 → 2,86 | 0,0242 → 0,0658 | 0,0237 |
| Ham EAR + Relative EAR | 0,95 → 2,98 | 0,0250 → 0,0609 | 0,0155 |

Ham EAR referansı macro ve pooled ROC-AUC’de önde kaldı. Relative EAR tek başına en düşük fold ROC-AUC sapmasını verdi (0,0212). Dört kanallı model, Relative EAR’ın tek başına kullanımına göre 28 daha az yanlış negatif üretti ve yanlış pozitif sayısı aynı kaldı. Referansa göre iki ek yanlış negatif ve 29 ek yanlış pozitif üretti. Dört kanallı modelin validation loss artışı referansın 0,0256 değerinden 0,0155’e indi. Bu iyileşme pooled sınıflandırma metriklerinde bir artışa dönüşmedi. Sonuçlar tek seed ve development fold’larıyla sınırlıdır.

[Fold metrikleri](../outputs/feature-ablation/relative-ear-report-m0jzk_nn/fold_metrics.csv) · [Macro ortalama ve SS](../outputs/feature-ablation/relative-ear-report-m0jzk_nn/fold_mean_std.csv) · [Pooled metrikler](../outputs/feature-ablation/relative-ear-report-m0jzk_nn/pooled_metrics.csv) · [Confusion matrix grafiği](../outputs/feature-ablation/relative-ear-report-m0jzk_nn/pooled_confusion.svg) · [ROC](../outputs/feature-ablation/relative-ear-report-m0jzk_nn/pooled_roc.svg) · [Loss eğrileri](../outputs/feature-ablation/relative-ear-report-m0jzk_nn/overfitting_loss.svg) · [Accuracy eğrileri](../outputs/feature-ablation/relative-ear-report-m0jzk_nn/overfitting_accuracy.svg)

### Relative EAR dört fold OOF eşik analizi

Dört fold raporunda mevcut checkpoint’lerden üretilmiş 1.639 OOF validation skoru kullanıldı. Üç modelin video kimlikleri, fold ve gerçek etiketleri eşleşti. 776 yorgun, 863 normal klip vardı. Yorgunluk olasılığı eşiğe eşit veya büyükse tahmin yorgun kabul edildi. Confusion matrix satırları gerçek, sütunları tahmin edilen sınıfı gösterir. Sıra normal ve yorgundur.

| Model | Eşik | Accuracy | Precision | Recall | Specificity | F1 | Balanced accuracy | Confusion matrix |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Ham EAR | 0,50 | 0,6943 | 0,6961 | 0,6289 | 0,7532 | 0,6608 | 0,6910 | `[[650, 213], [288, 488]]` |
| Ham EAR | 0,45 | 0,6925 | 0,6692 | 0,6933 | 0,6918 | 0,6810 | 0,6925 | `[[597, 266], [238, 538]]` |
| Ham EAR | 0,40 | 0,6705 | 0,6302 | 0,7358 | 0,6118 | 0,6790 | 0,6738 | `[[528, 335], [205, 571]]` |
| Ham EAR | 0,35 | 0,6498 | 0,5994 | 0,7848 | 0,5284 | 0,6797 | 0,6566 | `[[456, 407], [167, 609]]` |
| Ham EAR | 0,30 | 0,6199 | 0,5676 | 0,8273 | 0,4334 | 0,6733 | 0,6303 | `[[374, 489], [134, 642]]` |
| Ham EAR | 0,25 | 0,5741 | 0,5297 | 0,8969 | 0,2839 | 0,6660 | 0,5904 | `[[245, 618], [80, 696]]` |
| Ham EAR | 0,20 | 0,5412 | 0,5084 | 0,9407 | 0,1819 | 0,6600 | 0,5613 | `[[157, 706], [46, 730]]` |
| Relative EAR | 0,50 | 0,6583 | 0,6543 | 0,5902 | 0,7196 | 0,6206 | 0,6549 | `[[621, 242], [318, 458]]` |
| Relative EAR | 0,45 | 0,6595 | 0,6373 | 0,6521 | 0,6663 | 0,6446 | 0,6592 | `[[575, 288], [270, 506]]` |
| Relative EAR | 0,40 | 0,6583 | 0,6182 | 0,7281 | 0,5956 | 0,6686 | 0,6618 | `[[514, 349], [211, 565]]` |
| Relative EAR | 0,35 | 0,6290 | 0,5778 | 0,8041 | 0,4716 | 0,6724 | 0,6379 | `[[407, 456], [152, 624]]` |
| Relative EAR | 0,30 | 0,5869 | 0,5396 | 0,8698 | 0,3326 | 0,6660 | 0,6012 | `[[287, 576], [101, 675]]` |
| Relative EAR | 0,25 | 0,5485 | 0,5128 | 0,9291 | 0,2063 | 0,6609 | 0,5677 | `[[178, 685], [55, 721]]` |
| Relative EAR | 0,20 | 0,5107 | 0,4915 | 0,9691 | 0,0985 | 0,6522 | 0,5338 | `[[85, 778], [24, 752]]` |
| Ham EAR + Relative EAR | 0,50 | 0,6754 | 0,6676 | 0,6263 | 0,7196 | 0,6463 | 0,6729 | `[[621, 242], [290, 486]]` |
| Ham EAR + Relative EAR | 0,45 | 0,6760 | 0,6467 | 0,6959 | 0,6582 | 0,6704 | 0,6770 | `[[568, 295], [236, 540]]` |
| Ham EAR + Relative EAR | 0,40 | 0,6528 | 0,6079 | 0,7513 | 0,5643 | 0,6720 | 0,6578 | `[[487, 376], [193, 583]]` |
| Ham EAR + Relative EAR | 0,35 | 0,6284 | 0,5775 | 0,8015 | 0,4728 | 0,6713 | 0,6372 | `[[408, 455], [154, 622]]` |
| Ham EAR + Relative EAR | 0,30 | 0,5937 | 0,5453 | 0,8531 | 0,3604 | 0,6653 | 0,6067 | `[[311, 552], [114, 662]]` |
| Ham EAR + Relative EAR | 0,25 | 0,5473 | 0,5124 | 0,9059 | 0,2248 | 0,6546 | 0,5654 | `[[194, 669], [73, 703]]` |
| Ham EAR + Relative EAR | 0,20 | 0,5058 | 0,4889 | 0,9652 | 0,0927 | 0,6490 | 0,5290 | `[[80, 783], [27, 749]]` |

Eşit recall için her hedefe ulaşan ilk ortak doğru pozitif sayısı kullanıldı. Bu sayı için her modelde en az yanlış pozitifi veren eşik seçildi. Eşikler kaydedilmiş OOF skorları üzerindeki çalışma noktalarıdır ve aşağıdaki karşılaştırmada tarama aralığındaki adımlarla sınırlı değildir.

| Recall hedefi | Gerçekleşen recall | Yanlış negatif (her model) | FP Ham EAR | FP Relative EAR | FP Ham EAR + Relative EAR |
| --- | --- | --- | --- | --- | --- |
| %75 | %75,00 | 194 | 353 | 373 | 375 |
| %80 | %80,03 | 155 | 427 | 447 | 453 |
| %85 | %85,05 | 116 | 554 | 544 | 549 |
| %90 | %90,08 | 77 | 621 | 647 | 664 |

Ham EAR, %75, %80 ve %90 recall hedeflerinde en az yanlış pozitifi verdi. %85 hedefinde Relative EAR, aynı 116 yanlış negatif karşılığında ham EAR’dan 10 daha az yanlış pozitif üretti. Sabit 0,45 eşiği, Ham EAR için 0,50’ye göre 50 daha az yanlış negatif ve 53 ek yanlış pozitif verdi. Bu tarama geliştirme skorlarını betimler. Bağımsız test ve yeniden eğitim yapılmadı.

[Tüm eşik metrikleri](../outputs/feature-ablation/relative-ear-thresholds-gvzix7yy/threshold_sweep.csv) · [Eşit recall metrikleri](../outputs/feature-ablation/relative-ear-thresholds-gvzix7yy/matched_recall.csv) · [Eşik confusion matrix grafikleri](../outputs/feature-ablation/relative-ear-thresholds-gvzix7yy/threshold_confusion.svg) · [Eşit recall confusion matrix grafikleri](../outputs/feature-ablation/relative-ear-thresholds-gvzix7yy/matched_recall_confusion.svg) · [ROC](../outputs/feature-ablation/relative-ear-thresholds-gvzix7yy/roc.svg) · [Precision–recall](../outputs/feature-ablation/relative-ear-thresholds-gvzix7yy/precision_recall.svg)

## Kilitli nihai MediaPipe + GRU + Attention modeli

Nihai konfigürasyon ham EAR + MAR + `landmark_ok`, hidden size 32, attention size 64 ve 5.794 öğrenilebilir parametre kullandı. Dropout 0, AdamW weight decay 0,01, learning rate 0,001, batch size 16, seed 42 ve 0 worker korundu. Karar eşiği önceden 0,50 olarak sabitlendi. Referans fold’ları yeniden eğitilmedi. CrossEntropyLoss klip başına ortalamadır. Pozitif sınıf yorgunluk. Confusion matrix satırları gerçek sınıf, sütunları tahmin ve her iki eksenin sırası normal, yorgun.

### Arşiv checkpoint’lerinin dört fold değerlendirmesi

Her fold’un minimum validation loss checkpoint’i training ve validation verisi üzerinde inference modunda değerlendirildi. Training satırları ilgili checkpoint’in sabit ağırlıklarla ölçülen training kümesi performansıdır. Epoch eğrilerindeki training değerleri optimizer güncellemeleri sırasında kayıtlıdır. Validation loss orijinal checkpoint kaydından alındı. Macro ortalamada her fold eşit ağırlıkta, standart sapma örneklem standart sapmasıdır. Training fold’ları örtüştüğü için training pooled metriği hesaplanmadı.

| Fold | Küme | Klip | En iyi epoch | Loss | Accuracy | Precision | Recall | Specificity | F1 | Balanced accuracy | ROC-AUC | Confusion matrix |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | train | 1248 | 28 | 0,5552 | 0,7204 | 0,7422 | 0,6134 | 0,8138 | 0,6717 | 0,7136 | 0,7830 | `[[542, 124], [225, 357]]` |
| 0 | validation | 391 | 28 | 0,6628 | 0,6547 | 0,6513 | 0,6546 | 0,6548 | 0,6530 | 0,6547 | 0,6751 | `[[129, 68], [67, 127]]` |
| 1 | train | 1168 | 12 | 0,5960 | 0,6781 | 0,7618 | 0,4675 | 0,8681 | 0,5794 | 0,6678 | 0,7575 | `[[533, 81], [295, 259]]` |
| 1 | validation | 471 | 12 | 0,6511 | 0,6794 | 0,6636 | 0,6486 | 0,7068 | 0,6560 | 0,6777 | 0,7069 | `[[176, 73], [78, 144]]` |
| 2 | train | 1281 | 12 | 0,6058 | 0,6807 | 0,6398 | 0,7363 | 0,6313 | 0,6847 | 0,6838 | 0,7380 | `[[428, 250], [159, 444]]` |
| 2 | validation | 358 | 12 | 0,5488 | 0,7570 | 0,7829 | 0,6879 | 0,8216 | 0,7323 | 0,7547 | 0,8043 | `[[152, 33], [54, 119]]` |
| 3 | train | 1220 | 13 | 0,5782 | 0,7115 | 0,6914 | 0,7267 | 0,6973 | 0,7086 | 0,7120 | 0,7679 | `[[440, 191], [161, 428]]` |
| 3 | validation | 419 | 13 | 0,6280 | 0,6945 | 0,7153 | 0,5241 | 0,8319 | 0,6049 | 0,6780 | 0,6950 | `[[193, 39], [89, 98]]` |

| Metrik | Train macro ort. ± SS | Validation macro ort. ± SS |
| --- | --- | --- |
| Loss | 0,5838 ± 0,0222 | 0,6227 ± 0,0513 |
| Accuracy | 0,6977 ± 0,0214 | 0,6964 ± 0,0436 |
| Precision | 0,7088 ± 0,0547 | 0,7033 ± 0,0599 |
| Recall | 0,6360 ± 0,1254 | 0,6288 ± 0,0719 |
| Specificity | 0,7526 ± 0,1078 | 0,7538 ± 0,0870 |
| F1 | 0,6611 ± 0,0566 | 0,6616 ± 0,0526 |
| Balanced accuracy | 0,6943 ± 0,0223 | 0,6913 ± 0,0437 |
| ROC-AUC | 0,7616 ± 0,0189 | 0,7203 ± 0,0575 |

### Sabit final eğitimi ve bağımsız test

Fold 0–3 best epoch değerleri 28, 12, 12, 13. Medyan 12,5; yarım değer yukarı yuvarlanarak **13 epoch** seçildi. MPS üzerinde tüm 1.639 development klibiyle sıfırdan, validation ve early stopping olmadan eğitildi. Son epoch ağırlıkları saklandı. Standardizasyonun EAR ve MAR ortalama ve standart sapmaları yalnızca geçerli development karelerinden öğrenildi. Geçersiz kareler `[0,0,0]` olarak temsil edildi. Testte bu scaler ve eşik aynen uygulandı. Test sonucu model seçimine girmedi.

| Değerlendirme | Klip | Loss | Accuracy | Precision | Recall | Specificity | F1 | Balanced accuracy | ROC-AUC | Confusion matrix |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Validation pooled OOF | 1639 | 0,6257 | 0,6943 | 0,6961 | 0,6289 | 0,7532 | 0,6608 | 0,6910 | 0,7193 | `[[650, 213], [288, 488]]` |
| Final development (eğitim içi) | 1639 | 0,5868 | 0,7047 | 0,7062 | 0,6443 | 0,7590 | 0,6739 | 0,7017 | 0,7556 | `[[655, 208], [276, 500]]` |
| Bağımsız test | 418 | 0,5311 | 0,7488 | 0,8067 | 0,6142 | 0,8688 | 0,6974 | 0,7415 | 0,8298 | `[[192, 29], [76, 121]]` |

Final eğitiminin batch fazları toplamı 35.63 saniye. Development ve testte sırasıyla 15 ve 4 sürücü vardı. Metadata kontrolü sürücü ve çekim gruplarının fold ve split sınırlarını geçmediğini doğruladı. 418 uygun test videosunun işlenmiş kaynak hash’leri development cache’indeki hash’lerle kesişmedi. Test metadata’sındaki kalite nedeniyle önceden elenmiş tek klip değerlendirmeye alınmadı.

### MediaPipe test cache doğrulaması

İşlenmiş videolar ayrı yerel checkout’tan okundu. Bu checkout’taki 1.639 development videosunun SHA-256 değerleri cache indeksiyle eşleşti. Test özellikleri mevcut development manifestinin tarifine göre çıkarıldı. MediaPipe 1.4.0 ve Face Landmarker modelinin SHA-256 değeri manifestle eşleşti. Her klip için yeni tek yüzlü VIDEO tracker, 100 kare ve 100 ms zaman adımı; EAR/MAR için aynı piksel XY landmark oranları kullanıldı. Test çıktıları ayrı cache’e yazıldı.

Özgün extraction wrapper’ı mevcut değildi. Bu nedenle yeniden kurulan çıkarımı önce her fold ve sınıftan bir development klibinde doğruladık. 800 karede geçerlilik maskesi birebir eşleşti. Ölçümlerde sayısal farklar vardı. Klip ve kanal bazında en büyük standardize MAE **0,0667** (training fold standart sapması biriminde), en büyük ham kare hataları EAR için **0,05325**, MAR için **0,04516** idi. Kullanılan OpenCV sürümü 4.14.0. Bu kontrol sayısal olarak birebir üretim kanıtı sağlamaz. Validation ve test ayrıca farklı sürücüleri ve checkpoint eğitim kapsamlarını temsil eder.

[Fold tablosu](../outputs/featuregru-comparisons/final-mediapipe-gru-s3ardd55/fold_metrics.csv) · [Macro tablo](../outputs/featuregru-comparisons/final-mediapipe-gru-s3ardd55/cv_macro.csv) · [Checkpoint](../outputs/featuregru-comparisons/final-mediapipe-gru-s3ardd55/final.pt) · [Normalizasyon](../outputs/featuregru-comparisons/final-mediapipe-gru-s3ardd55/normalization.json) · [Konfigürasyon](../outputs/featuregru-comparisons/final-mediapipe-gru-s3ardd55/config.json) · [OOF tahminleri](../outputs/featuregru-comparisons/final-mediapipe-gru-s3ardd55/oof_predictions.csv) · [Test tahminleri](../outputs/featuregru-comparisons/final-mediapipe-gru-s3ardd55/test_predictions.csv) · [Fold loss grafikleri](../outputs/featuregru-comparisons/final-mediapipe-gru-s3ardd55/overfitting_loss.svg) · [Fold accuracy grafikleri](../outputs/featuregru-comparisons/final-mediapipe-gru-s3ardd55/overfitting_accuracy.svg) · [Fold train confusion matrix](../outputs/featuregru-comparisons/final-mediapipe-gru-s3ardd55/cv_training/pooled_confusion.svg) · [Fold validation confusion matrix](../outputs/featuregru-comparisons/final-mediapipe-gru-s3ardd55/pooled_confusion.svg) · [Fold ROC](../outputs/featuregru-comparisons/final-mediapipe-gru-s3ardd55/cv_validation_roc.svg) · [Fold precision–recall](../outputs/featuregru-comparisons/final-mediapipe-gru-s3ardd55/cv_validation_precision_recall.svg) · [Final öğrenme eğrisi](../outputs/featuregru-comparisons/final-mediapipe-gru-s3ardd55/final_learning_curve.svg) · [Validation–test ROC](../outputs/featuregru-comparisons/final-mediapipe-gru-s3ardd55/validation_test_roc.svg) · [Validation–test precision–recall](../outputs/featuregru-comparisons/final-mediapipe-gru-s3ardd55/validation_test_precision_recall.svg) · [Validation–test confusion matrix](../outputs/featuregru-comparisons/final-mediapipe-gru-s3ardd55/validation_test/pooled_confusion.svg) · [Validation–test metrik grafiği](../outputs/featuregru-comparisons/final-mediapipe-gru-s3ardd55/validation_test/pooled_comparison.svg) · [Çıkarım doğrulaması](../outputs/featuregru-comparisons/final-mediapipe-gru-s3ardd55/extraction_parity.csv) · [Sürücü ayrımı](../outputs/featuregru-comparisons/final-mediapipe-gru-s3ardd55/split_audit.json)

### Bağımsız testte sürücü bazlı performans

Sürücü sonuçları, nihai checkpoint’in kayıtlı test skorlarından sabit 0,50 eşikle hesaplandı. Tahminler test indeksiyle video kimliği ve kaynak SHA-256 üzerinden eşleştirildi. Confusion matrix satırları gerçek, sütunları tahmin edilen sınıftır. Sıra uyanık, uykulu. Recall uykulu sınıfına aittir.

| Sürücü | Klip | Accuracy | Precision | Recall | Specificity | F1 | Balanced accuracy | ROC-AUC | Confusion matrix |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| S03 | 120 | 0,9583 | 0,9298 | 0,9815 | 0,9394 | 0,9550 | 0,9604 | 0,9919 | `[[62, 4], [1, 53]]` |
| S12 | 118 | 0,7881 | 0,4444 | 0,1667 | 0,9468 | 0,2424 | 0,5567 | 0,6525 | `[[89, 5], [20, 4]]` |
| S16 | 120 | 0,6917 | 0,7324 | 0,7429 | 0,6200 | 0,7376 | 0,6814 | 0,7897 | `[[31, 19], [18, 52]]` |
| S19 | 60 | 0,3667 | 0,9231 | 0,2449 | 0,9091 | 0,3871 | 0,5770 | 0,7124 | `[[10, 1], [37, 12]]` |
| Genel test | 418 | 0,7488 | 0,8067 | 0,6142 | 0,8688 | 0,6974 | 0,7415 | 0,8298 | `[[192, 29], [76, 121]]` |

Sürücü matrislerinin toplamı genel test matrisiyle eşleşti. S12 ve S19, 76 yanlış negatifin 57’sini oluşturdu. Genel recall bu sürücü farkını tek başına göstermez. Sonuçlar dört bağımsız sürücüyle sınırlıdır. [Sürücü grafikleri ve metrik tablosu](../notebooks/06_gru_final_training.ipynb)
