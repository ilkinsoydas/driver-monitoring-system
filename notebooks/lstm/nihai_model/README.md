# MediaPipe ve LSTM ile sürücü uykululuk tespiti

## Çalıştırma
Teslim klasöründeki Driver_Drowsiness_Detection_MediaPipe_LSTM_Ensemble.ipynb dosyasını Colab'da açın. İlk hücrede ROOT dizinini kontrol edin. Tümünü çalıştırın ve Drive erişimini onaylayın. Önceki notebook'lar ve kod ZIP'i gerekmez. GPU isteğe bağlıdır. MediaPipe sürümü manifestteki sürümle eşleşmelidir. Gerekirse o sürümü destekleyen Python ortamını seçin.

REPRODUCE orijinal checkpoint'leri okur. TRAIN_FROM_SCRATCH başlangıç ağırlıklarını yeniden oluşturur. Aynı RUN_ID son epoktan devam eder, yeni eğitim için farklı bir ad kullanın. Her iki kip de orijinal kilit, veri ve karşılaştırma dosyalarını kullanır.

## Drive girdileri
/content/drive/MyDrive/driver-monitoring-system altında şu yapıyı kullanın.

- archives/metadata.zip içinde data_splits.csv, driver_mapping.csv, preprocessing_results.csv, preprocessing_test_results.csv. Açık data/metadata/ dizini de desteklenir.
- outputs/cnn_lstm/ensemble_22/run_01/ altında run.json, development_split.csv, oof_predictions.csv ve REPRODUCE için fold_0 ile fold_3 dahil her klasörde 22A.pt, last_history.csv, attn_history.csv.
- outputs/cnn_lstm/threshold_independent_test_23_v1/ altında locked_evaluation_config.json ve test_sources.json ile inference/ içinde 22A_0.csv ile 22A_3.csv arasındaki dört CSV ve karşılık gelen JSON dosyaları. test_predictions.csv ve test_metrics.csv isteğe bağlıdır. Toplu tahmin mevcutsa eksik fold sütunları oradan okunur. Varsa locked_evaluation_config.sha256 ve test_cache/sürüm/ dizinini de koruyun. Eksik test özelliklerinin yeniden çıkarılması için video gereklidir. Kayıtlı skorlar tek başına yeni çıkarımın yerini tutmaz.
- run.json içindeki cache yolunda veya CACHE ile belirtilen ZIP ya da klasörde sürümle eşleşen manifest.json ve 1639 geliştirme NPZ kaydı. Eksik test ölçümleri için işlenmiş veya ham test videoları gerekir.
- data/raw/sust-ddd/not drowsiness/n_1.mp4 gibi en az bir uyanık geliştirme videosu ve tercihen data/processed/sust-ddd/ altında aynı göreli yolda orijinal işlenmiş klip. İşlenmiş dosya yoksa yeniden kodlanan videonun kaynak özeti eşleşmelidir. archives/ içindeki sust_ddd_raw.zip veya sust-ddd.zip ile processed.zip ve processed_test.zip desteklenir.
- archives/ altında face_landmarker.task ve blaze_face_short_range.tflite. Eksikse Google'dan model özeti kontrol edilerek indirilir.

## Bağımsız tahmin
Notebook çalıştıktan sonra outputs/final_model_22A/model/orijinal/ veya model/yeni_RUN_ID/ altındaki oturum klasörünü bütün olarak alın. Yeniden yükleme denetimini verification altında inceleyin. Depodaki predict.py tek başına ağırlık içermez. Paket klasöründe uyumlu bir sanal ortam açın. Paketle üretilen sürüm listesini kullanın.

    python -m pip install -r requirements.txt
    python predict.py "ornek.mp4"

Ham video yaklaşık 10 saniye, tek yüzlü ve tercihen 720 × 1280 olmalıdır. Her fold satırı son durum, dikkat ve maksimum skorunu içerir. Skor kalibre edilmiş olasılık değildir. Bu araştırma modeli araç güvenliği için doğrulanmamıştır.

Her çalıştırma ayrı bir oturum dizini açar. predictions altında referans_test_predictions.csv, metrics altında referans_test_metrics.csv, verification altında fold_karsilastirma.csv bulunur.

## Denetim
Deney 23 yerel kaynak dosyasında üç sürücü koşulu var. Metadata dört test sürücüsü içerir. Kod kayıtlı dördünü birlikte kullanır. S11 kodu S05'e eşlenir. Kayıtlı tahminlerle tüm farklar verification/ altındadır. Yeni eğitim eski sonuçları garanti etmez. Demo görüntüleri kişisel veri içerebilir, paylaşmadan önce kullanım iznini kontrol edin.
