# Deney çıktıları

[Kalıcı deney çalıştırıcıları ve rapor komutları](../scripts/experiments/README.md)

Deney çıktıları yerel `outputs/` dizininde tutulur. Kategoriler aşağıdaki alt dizinleri kullanır.

| Alt dizin | İçerik |
| --- | --- |
| `cnn-gru-experiments` | CNNGRU eğitimleri ve smoke koşuları |
| `cnn-analyses` | Grad-CAM, zamansal gradyan, feature separability ve CNNGRU OOF raporları |
| `feature-validation` | Cache doğrulaması ile EAR ve MAR dağılım analizi |
| `featuregru-comparisons` | Fold 0 ve dört-fold FeatureGRU karşılaştırmaları, smoke ve overfitting raporları |
| `hyperparameter-optimization` | FeatureGRU pooling, hidden size, dropout ve weight decay deneyleri |
| `feature-ablation` | MediaPipe özellik ablasyonu |
| `benchmarks` | DataLoader, augmentation, CNN V2, FeatureGRU ve depolama benchmark’ları |


## Yeni koşular

`python -m src.training.train` varsayılan olarak CNNGRU koşularını `cnn-gru-experiments`, FeatureGRU koşularını `featuregru-comparisons`, MediaPipe özellik alt kümelerini `feature-ablation` altında oluşturur. Bir hiperparametre taramasında `--output-category hyperparameter-optimization` kullanın. Açıkça verilen `--output-root` tek başına koşunun üst dizinidir. İki seçenek birlikte verilirse kategori özel kökün altında oluşturulur.

Takip edilen CNN analiz betikleri `cnn-analyses` dizinine yazar. Depolama benchmark notebook’u `benchmarks/storage_benchmark` dizinini kullanır. Ayrı çalıştırılan cache doğrulama ve benchmark araçlarında çıktı hedefi olarak tablodaki ilgili dizini kullanın.

## Önceki yollar

Taşıma deney dizinlerinin adlarını ve iç yapısını korudu. Tarihsel config, log ve raporlardaki yol metinleri koşunun üretildiği konumu gösterir. Aşağıdaki eşleme mevcut konumu verir. CNN analiz komutları, eski düz `outputs/<deney>/<dosya>` yolunu benzersiz bir kategori eşleşmesi olduğunda çözebilir. Preprocessing ve EDA’nın model varlığı için kullandığı `outputs/eda/face_comparison` yolu bu taşımaya dahil değildi.

| Eski dizin adı | `outputs/` altındaki güncel yol |
| --- | --- |
| `cnngru-attention-cv-20261212-171651-7t3ipbzt` | `cnn-gru-experiments/cnngru-attention-cv-20261212-171651-7t3ipbzt` |
| `cnngru-attention-cv-20261212-204649-f865bpdj` | `cnn-gru-experiments/cnngru-attention-cv-20261212-204649-f865bpdj` |
| `cnngru-attention-cv-20261212-210518-4jxo3nq8` | `cnn-gru-experiments/cnngru-attention-cv-20261212-210518-4jxo3nq8` |
| `cnngru-attention-cv-20261212-211622-npydg4_r` | `cnn-gru-experiments/cnngru-attention-cv-20261212-211622-npydg4_r` |
| `cnngru-attention-oof-k97u1pfv` | `cnn-analyses/cnngru-attention-oof-k97u1pfv` |
| `cnngru-aug-cv-20261212-150916-cxgciq3s` | `cnn-gru-experiments/cnngru-aug-cv-20261212-150916-cxgciq3s` |
| `cnngru-aug-cv-20261212-154015-48gykgog` | `cnn-gru-experiments/cnngru-aug-cv-20261212-154015-48gykgog` |
| `cnngru-augmentation-pilot-_hgo1nq9` | `benchmarks/cnngru-augmentation-pilot-_hgo1nq9` |
| `cnngru-baseline-features-m6cee9im` | `cnn-analyses/cnngru-baseline-features-m6cee9im` |
| `cnngru-baseline-temporal-7zrdjxbi` | `cnn-analyses/cnngru-baseline-temporal-7zrdjxbi` |
| `cnngru-cnn-v2-benchmark-k6bnbk_z` | `benchmarks/cnngru-cnn-v2-benchmark-k6bnbk_z` |
| `cnngru-cv-20261211-194922-14karu6q` | `cnn-gru-experiments/cnngru-cv-20261211-194922-14karu6q` |
| `cnngru-cv-20261211-195649-6fts81r8` | `cnn-gru-experiments/cnngru-cv-20261211-195649-6fts81r8` |
| `cnngru-cv-20261212-152251-nnwm7yw3` | `cnn-gru-experiments/cnngru-cv-20261212-152251-nnwm7yw3` |
| `cnngru-feature-separability-3lhno0uf` | `cnn-analyses/cnngru-feature-separability-3lhno0uf` |
| `cnngru-loader-benchmark-0jr4wfso` | `benchmarks/cnngru-loader-benchmark-0jr4wfso` |
| `cnngru-mean-cv-20261212-161741-t8rsevgf` | `cnn-gru-experiments/cnngru-mean-cv-20261212-161741-t8rsevgf` |
| `cnngru-pooling-temporal-5_903m_k` | `cnn-analyses/cnngru-pooling-temporal-5_903m_k` |
| `cnngru-pooling-temporal-wztaw1cl` | `cnn-analyses/cnngru-pooling-temporal-wztaw1cl` |
| `cnngru-smoke-20261211-191508-151abh0v` | `cnn-gru-experiments/cnngru-smoke-20261211-191508-151abh0v` |
| `cnngru-v2-cv-20261212-182240-jxbodc38` | `cnn-gru-experiments/cnngru-v2-cv-20261212-182240-jxbodc38` |
| `feature-cache-validation-3j7rdvb4` | `feature-validation/feature-cache-validation-3j7rdvb4` |
| `feature-cache-validation-4ydsmajd` | `feature-validation/feature-cache-validation-4ydsmajd` |
| `feature-cache-validation-ocr8b5hu` | `feature-validation/feature-cache-validation-ocr8b5hu` |
| `featuregru-4fold-comparison-ck3sVPBa` | `featuregru-comparisons/featuregru-4fold-comparison-ck3sVPBa` |
| `featuregru-attention-mediapipe-smoke-20261213-003651-8_mv1gih` | `featuregru-comparisons/featuregru-attention-mediapipe-smoke-20261213-003651-8_mv1gih` |
| `featuregru-fold0-comparison-ZWxIlyx3` | `featuregru-comparisons/featuregru-fold0-comparison-ZWxIlyx3` |
| `featuregru-mediapipe-ablation-O5FU1PzE` | `feature-ablation/featuregru-mediapipe-ablation-O5FU1PzE` |
| `featuregru-mediapipe-benchmark-x6bk962r` | `benchmarks/featuregru-mediapipe-benchmark-x6bk962r` |
| `featuregru-mediapipe-dropout-AjRKQNlP` | `hyperparameter-optimization/featuregru-mediapipe-dropout-AjRKQNlP` |
| `featuregru-mediapipe-hidden-xLOp0GkT` | `hyperparameter-optimization/featuregru-mediapipe-hidden-xLOp0GkT` |
| `featuregru-mediapipe-pooling-HBs9HHhi` | `hyperparameter-optimization/featuregru-mediapipe-pooling-HBs9HHhi` |
| `featuregru-mediapipe-weight-decay-1Auo9k1P` | `hyperparameter-optimization/featuregru-mediapipe-weight-decay-1Auo9k1P` |
| `featuregru-overfitting-8iiltgrc` | `featuregru-comparisons/featuregru-overfitting-8iiltgrc` |
| `featuregru-speed-grid-v0zvvk2s` | `benchmarks/featuregru-speed-grid-v0zvvk2s` |
| `mediapipe-ear-mar-x5i4orn1` | `feature-validation/mediapipe-ear-mar-x5i4orn1` |
