# Deneyleri yeniden üretme

Komutları repo kökünde, `requirements.txt` bağımlılıklarının kurulu olduğu Python ortamıyla çalıştırın. Arşiv eğitim config’leri PyTorch 2.15.0 kaydediyor. Tarihsel MPS koşuları için Apple Silicon ve MPS erişimi gerekiyor. İşlenmiş development videoları, feature cache’leri, checkpoint’ler ve `outputs/` yerel olarak sağlanır. [Çıktı dizinleri ve eski yollar](../../docs/experiment_outputs.md) · [Deney protokolleri ve metrikler](../../docs/feature_gru_experiments.md)

## Eğitim komutları

[Koşu kataloğu](training_runs.json), 43 ayrı çalıştırma dizinindeki 116 fold config’inden oluşturuldu. Her dizinde tamamlanan fold’lar ve aynı koşuya ait config’lerin ortak ayarları kontrol edildi. Shell geçmişinde de CNNGRU baseline, Attention ve CNN V2 komutları bulunuyordu. Katalog CLI parametrelerini yeniden kurar. Tarihsel shell sözdizimi, geçici venv yolları ve kayıt altına alınmamış çevre değişkenleri komutlara taşınmadı. Erken koşularda config’te bulunmayan pooling, CNN, augmentation, dropout ve AdamW weight decay alanları sırasıyla `last`, `original`, kapalı, `0.0` ve `0.01` olarak dolduruldu.

```sh
# Yalnızca deney adlarını listele
python -m scripts.experiments.replay_training

# Komutları yazdır, eğitim başlatma
python -m scripts.experiments.replay_training featuregru-temporal

# Tek bir koşuyu yeniden çalıştırmak istediğinizde
python -m scripts.experiments.replay_training hidden_32/ --execute
```

`--execute` yalnızca tek dizin eşleştiğinde çalışır ve doğrudan `src.training.train` modülünü çağırır. Yeni koşular varsayılan olarak `outputs/<kategori>/replays/` altında benzersiz dizin alır. `--output-root` bu yapının üst dizinini ayarlar. Katalog mevcut eğitim hattında aynı ayarları kullanır. Tarihsel kod revizyonunu ve sayısal olarak aynı MPS sonucunu her koşu için garanti etmez.

| Deney | Komutları listelemek için seçici |
| --- | --- |
| CNNGRU Last, Mean, Attention, augmentation, CNN V2 ve smoke | `cnn-gru-experiments/` |
| MediaPipe smoke | `featuregru-attention-mediapipe-smoke` |
| MediaPipe, EfficientNet, Fusion Fold 0 | `featuregru-fold0-comparison` |
| Aynı üç mod için Fold 1–3 | `featuregru-4fold-comparison` |
| MediaPipe pooling | `featuregru-mediapipe-pooling` |
| Hidden size 16, 32, 64 | `featuregru-mediapipe-hidden` |
| Dropout 0,1 / 0,2 / 0,3 | `featuregru-mediapipe-dropout` |
| Weight decay 0 / 0,0001 / 0,001 / 0,1 | `featuregru-mediapipe-weight-decay` |
| EAR/MAR/mask ablation | `featuregru-mediapipe-ablation` |
| Beş nedensel zamansal kanal kombinasyonu | `featuregru-temporal` |

Hidden size 128 ve Attention pooling referansları ilk MediaPipe dört-fold modelinin arşivini kullanır. Dropout 0, weight decay 0,01, üç kanallı ablation ve nedensel zaman serisi referansları hidden size 32 arşivini kullanır. Bunların ayrı bir eğitim kaydı yoktur. Rapor eşlemeleri bu referansları doğrudan yeniden kullanır.

## Relative EAR pilotu

```sh
python -m scripts.experiments.relative_ear_pilot
```

Bu komut MPS üzerinde yalnızca Fold 0 ve 1’i eğitir. Hidden size 32 referans ayarlarını katalogdan alır ve referans checkpoint’leriyle karşılaştırır. Çıktılar `outputs/feature-ablation/featuregru-relative-ear-*/` altında oluşur. `--reference` ve `--output-root` yerel yolları değiştirebilir.

Ham EAR’ı koruyan dört kanallı pilot için daha önceki replacement koşusunun dizinini verin.

```sh
python -m scripts.experiments.relative_ear_pilot --append \
  --replacement outputs/feature-ablation/featuregru-relative-ear-ecyxb4s1/featuregru-attention-mediapipe-relative-ear-cv-20261213-184625-meca70nk
```

Pilotları Fold 2 ve 3 ile tamamlamak için aşağıdaki komutları çalıştırın. İlk komutun ürettiği eğitim alt dizinini ikinci komuta verin. Fold 0 ve 1 checkpoint’leri arşivde kalır.

```sh
python -m scripts.experiments.relative_ear_pilot --remaining-folds
python -m scripts.experiments.relative_ear_pilot --remaining-folds --append \
  --replacement "$replacement_run"
python -m scripts.experiments.report_featuregru relative-ear
```

Dört fold raporu kayıtlı [koşu eşlemelerini](report_cases.json) kullanır. Yeni koşu dizinleriyle raporlamak için `--case 'relative-ear=<Fold 0–1 koşusu>,<Fold 2–3 koşusu>'` ve gerekirse `--case 'raw-and-relative-ear=<Fold 0–1 koşusu>,<Fold 2–3 koşusu>'` verin.

### Relative EAR eşik analizi

```sh
python -m scripts.experiments.relative_ear_thresholds
```

Araç yalnızca kayıtlı Fold 0–1 validation olasılıklarını okur. Fold 0, Fold 1 ve birleşik 862 klip için 0,20–0,80 aralığını 0,05 adımlarla tarar. Eşit recall tablosunda %60, %70 ve %80 hedeflerinin en azına ulaşan ilk ortak TP sayısı kullanılır. Her modelde bu TP sayısını veren en yüksek eşik seçilir. Eşikler validation sonuçlarını betimler. ROC ve precision–recall grafikleri ile CSV’ler `outputs/feature-ablation/relative-ear-thresholds-*/` altında kaydedilir.

Dört fold raporundaki 1.639 kayıtlı OOF skorunu taramak için:

```sh
python -m scripts.experiments.relative_ear_thresholds \
  --oof-report outputs/feature-ablation/relative-ear-report-m0jzk_nn
```

Dört-fold modu 0,50’den 0,20’ye yedi eşiği tarar, %75–90 recall hedeflerini karşılaştırır ve confusion matrix grafikleri üretir.

## Mevcut FeatureGRU checkpoint’lerinden raporlama

İki geçici ablation raporu tek araca birleştirildi. Araç [rapor eşlemelerindeki](report_cases.json) checkpoint’leri CPU’da sadece validation için çalıştırır, model fit etmez. Klip kapsamasını ve kayıtlı confusion matrix’i doğrular. Klip tahminleri, pooled metrikler, fold ortalamaları ve örneklem standart sapmaları, best/last farkları, ROC, confusion matrix, karşılaştırma ve öğrenme grafikleri yeni bir çıktı dizinine yazılır. Fold 0 raporunda tek fold olduğu için standart sapma boş bırakılır. Cihaz farkı skorların son basamaklarını etkileyebilir.

```sh
python -m scripts.experiments.report_featuregru fold0-feature-modes
python -m scripts.experiments.report_featuregru feature-modes
python -m scripts.experiments.report_featuregru pooling
python -m scripts.experiments.report_featuregru hidden-size
python -m scripts.experiments.report_featuregru dropout
python -m scripts.experiments.report_featuregru weight-decay
python -m scripts.experiments.report_featuregru feature-ablation
python -m scripts.experiments.report_featuregru temporal-features
```

`feature-modes`, üç modelin dört-fold OOF karşılaştırmasını ve overfitting eğrilerini üretir. Kayıtlı Fold 0 ve Fold 1–3 dizinlerini birleştirir. Yeni bir koşunun checkpoint’lerini kullanmak için `--case 'mediapipe=outputs/yeni_fold0,outputs/yeni_fold1_3'` gibi bir parametreyle ilgili eşlemeyi değiştirin. Klasörlerin birlikte ilgili case’in fold’larını birer kez içermesi gerekir. `--output-root` raporun üst dizinini değiştirebilir.

`python -m scripts.experiments.landmark_control`, her fold için training üzerinde StandardScaler ve tek değişkenli Logistic Regression fit eden landmark eksiklik kontrolünü yeniden kurar. Bu komut yeni probe fit eder. Eski script ve sklearn ortamı bulunamadığı için varsayılan `LogisticRegression(random_state=42)` kullanıldı. Arşivdeki sonuçlarla yeniden fit karşılaştırması yapılmadı.

## Git’te zaten kayıtlı analizler

Aşağıdaki CNNGRU checkpoint yolları raporların metadata’sından taşınmış konumlara çevrildi. Kaydedilmemiş batch ve worker seçeneklerinde bugünkü modül varsayılanları geçerlidir.

```sh
cnn=outputs/cnn-gru-experiments
last="$cnn/cnngru-cv-20261211-195649-6fts81r8/fold_0/best.pt"
last1="$cnn/cnngru-cv-20261212-152251-nnwm7yw3/fold_1/best.pt"
mean="$cnn/cnngru-mean-cv-20261212-161741-t8rsevgf/fold_0/best.pt"
attention="$cnn/cnngru-attention-cv-20261212-171651-7t3ipbzt/fold_0/best.pt"

# Grad-CAM ve feature map
python -m src.analysis.cnn_gru_features --fold-0 "$last" --fold-1 "$last1"
# Zamansal gradyan
python -m src.analysis.cnn_gru_features --fold-0 "$last" --fold-1 "$last1" --temporal-only
python -m src.analysis.cnn_gru_features --fold-0 "$last" --compare-mean "$mean" --temporal-only
python -m src.analysis.cnn_gru_features --fold-0 "$last" --compare-mean "$mean" \
  --compare-attention "$attention" --temporal-only
# PCA, t-SNE ve linear probe, probe yeniden fit edilir
python -m src.analysis.feature_separability --last "$last" --mean "$mean" \
  --attention "$attention" --device mps --seed 42
# Dört fold Attention OOF
python -m src.analysis.attention_cv_report --device mps --checkpoints "$attention" \
  "$cnn/cnngru-attention-cv-20261212-204649-f865bpdj/fold_1/best.pt" \
  "$cnn/cnngru-attention-cv-20261212-210518-4jxo3nq8/fold_2/best.pt" \
  "$cnn/cnngru-attention-cv-20261212-211622-npydg4_r/fold_3/best.pt"

# 1.639 klip üzerinde zamansal EAR/MAR özellik araştırması, GRU eğitimi yok
python -m src.analysis.mediapipe_temporal_features
```

## Özgün kodu kurtarılamayan koşular

| Deney | Korunabilen kanıt | Eksik parça |
| --- | --- | --- |
| İlk CNNGRU kısa pilotu | Takip eden eğitim ve smoke config’leri | İlk ölçüm kodu ve tam komutu |
| CNNGRU DataLoader grid’i | `outputs/benchmarks/cnngru-loader-benchmark-*/grid.csv` ve `table.txt` | Aşama zamanlayıcıları, worker süreç ölçüm kodu |
| Augmentation görselleri ve kısa açık/kapalı benchmark | `outputs/benchmarks/cnngru-augmentation-pilot-*/` altındaki PNG, CSV ve JSON | Örnek seçimi, görsel ve benchmark çalıştırıcısı. Dönüşümün kendisi `src.training.augmentation` içinde |
| Original / CNN V2 zamanlama ve MAC karşılaştırması | `outputs/benchmarks/cnngru-cnn-v2-benchmark-*/benchmark.csv`, Git’te iki model varyantı | Özgün profiler ve zamanlama komutu |
| FeatureGRU MediaPipe pilotu ve 60 koşullu hız grid’i | `outputs/benchmarks/featuregru-mediapipe-benchmark-*/benchmark.csv`, `featuregru-speed-grid-*/grid.csv`, `failures.json` ve belgelenen ölçüm protokolü | RAM paketleme, ısınma ve bellek örnekleme scriptleri |
| EfficientNet sekiz klip cache doğrulaması | Üç `feature-cache-validation-*/reextraction.csv` dosyası, sekiz kimlik, SHA-256 ve ortam notları. Çıkarıcı `git show 6390e19:src/features/extract_features.py` ile okunabilir. Ağırlık kodu aynı revizyonda `src/models/efficientnet_b0.py` altında | Yeniden çıkarma ve karşılaştırma wrapper’ının kesin komutu. Cache üretiminin kaynak kodla birebir eşleştiği doğrulanamadı |
| İlk EAR/MAR dağılım analizi | `outputs/feature-validation/mediapipe-ear-mar-*/` altındaki klip/sürücü CSV’leri, JSON ve grafikler | İlk plot ve pencere seçimi scripti. Sonraki zamansal analiz modülü ayrıca Git’te |
| İlk FeatureGRU karşılaştırma, overfitting, pooling, hidden size, dropout ve weight decay raporları | Eğitim config, checkpoint, epoch logu, OOF CSV ve grafikler | Orijinal geçici rapor scriptleri. Yukarıdaki ortak rapor aynı kaynaklardan metrikleri yeniden üretir. Eski grafik biçimleri ve Markdown üreticileri korunmadı |

CSV ve raporlar sonuç kanıtıdır. Benzersiz bir kaynak kod revizyonu, tam paket kilidi ve ölçüm wrapper’ı olmadan benchmark sürelerinin aynısı denetlenemez. Çıktı migrasyon scripti bir kerelik dosya taşıma aracıdır. Taşıma eşlemesi deney çıktıları belgesinde korunuyor.

## Kilitli nihai MediaPipe + FeatureGRU

Aşağıdaki ilk komut arşivdeki dört checkpoint’i raporlar, best epoch medyanını en yakın tam sayıya (yarımda yukarı) yuvarlar ve tüm development verisinde tek nihai model eğitir. Sadece test aşamasını tekrar hazırlamak için mevcut final koşu yolunu kullanın. Test çalıştırıcısı tamamlanmış bir test raporunu ezmez.

```sh
python -m scripts.experiments.final_mediapipe_gru

# run: İlk komutun yazdırdığı final eğitim klasörü.
# processed_root: data/processed/sust-ddd altındaki işlenmiş videoları içeren repo kökü.
# landmarker: Geliştirme cache manifestindeki SHA-256 ile eşleşen model dosyası.
python -m scripts.experiments.final_mediapipe_test "$run" \
  --processed-root "$processed_root" --landmarker "$landmarker"
```

Bu koşuda test çıkarımı için `mediapipe==1.4.0` ve `opencv-contrib-python==4.14.0.94` kullanıldı. Model dosyası [Google Face Landmarker sayfasındaki](https://developers.google.com/edge/mediapipe/solutions/vision/face_landmarker) sürümlü `float16/1/face_landmarker.task` varlığıdır. İndirilen dosyanın hash’ini script development manifestine göre kontrol eder. Bağımsız test cache’i oluşturulmadan önce sekiz development klibinde geçerlilik maskeleri ve ölçüm hataları denetlenir. Development cache üzerinde yazma yapılmaz. Çıktılarda bulunan tamamlanmış test cache’i varsa aynı koşu yolunda yeniden kullanılabilir. Eşik 0,50, scaler checkpoint’te saklanan development scaler’ıdır.
