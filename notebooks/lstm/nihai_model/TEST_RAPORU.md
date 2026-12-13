# 22A uyumluluk ve test raporu

## Kapsam

Yerel Windows CPU ortamında Python 3.14, PyTorch 2.15.0+cpu, NumPy 2.4.4, pandas 3.0.6, MediaPipe 1.2.3 ve OpenCV 4.14.0 kullanıldı. Notebook şeması nbformat ile doğrulandı. 138 hücre içindeki kodlar sırasıyla çalıştırıldı. Testte yalnız kök yol geçici dizine yönlendirildi, etkileşimli ekran yerine Matplotlib Agg ile dosyalar oluşturuldu. Sentetik tahminler teslim dosyalarına eklenmedi.

## Gerçek yerel veriler

- 2.074 ham, 2.057 işlenmiş MP4. Dört CSV ile sürücü, sınıf, kalite ve bölüm kontrolleri geçti. S11, 23'teki eşleme uyarınca S05'e dahil edildi.
- Geliştirme 863 uyanık ve 776 uykulu, test 221 uyanık ve 197 uykulu. Doğrulama grupları sırasıyla 391, 471, 358 ve 419 klip. Eğitim ve doğrulama sürücüleri ayrık.
- 16 geliştirme, 1 test klibi dışlandı. 12 klipte hem toplam eksik yüz sayısı 10'u hem en uzun ardışık eksik sayısı 6'yı aştı. 4 klip yalnız ardışık, 1 klip yalnız toplam sınırı aştı.
- n_1.mp4 üzerinde 300 kare, 30 kare/s, 10 s, 720 × 1280 bilgileri okundu. Gerçek yüz tespiti, kırpma, kodlama, landmark ölçümü, göz ve ağız çizimleri, 100 zaman adımı ve örnek video tahmini çalıştı.

## Kaynak karşılaştırması

22'nin extract_features, fit_stats, transform ve Branch kodları korundu. Pair yalnız maksimum logit döndürür ve iki kol ayrı eğitilir. Her başlatmada iki ağ da aynı sırada kurulur. Epok sırası 42 + 10000 × fold + epok ile üretilir. Dikkat dropout tohumu 1000 artar. İlk en iyi epok 0,50 ile korunur. Tarihsel topluluk eşiği nihai kararda kullanılmaz.

23'ün yerel split_audit işlevi ve protokol metni üç test sürücüsü bekler. Bu kontrol mevcut metadata ile çalışmaz. Notebook açıkça S03, S12, S16, S19 kümesini ve 418 klibi arar. Bölümler değiştirilmedi. Eşik rules → 22A → main alanından okunur. Testte 32'lik gruplar ve çift duyarlığa taşınan dört maksimum skorun ortalaması kullanılır. Geliştirmede her doğrulama bölümü tek grup olarak 22'deki gibi hesaplanır.

## Sentetik bütünleşme kontrolleri

Gerçek metadata kapsamına uygun geçici NPZ dosyaları, örnek klip için gerçek ölçümler, sentetik geçmişler, kilit ve rastgele başlatılmış sekiz ağ kullanıldı.

|Denetim|Sonuç|
|---|---|
|İleri geçiş ve parametreler|51.265 + 53.377 = 104.642, dört bölümde 418.568|
|Özellik sırası, P90, dokuz geçerli karede nötr oran, geçersiz satırların normalizasyonu|Geçti|
|BCE, geri yayılım, norm kırpma, AdamW ve epok seçimi|İki kolda geçti|
|Epok sonrası yükleme|Her kol için 1 + 1 epok ile kesintisiz 2 epok sonundaki tüm güncel ağırlıklar birebir aynı|
|Dikkat maskesi ve görseller|Geçersiz konumlarda sıfır ağırlık, toplam yaklaşık 1, beş kare çizimi geçti|
|Kilitli eşik, eşitlikte pozitif karar, TN/FP/FN/TP ve maksimum sonrası ortalama|Geçti|
|Kasıtlı farklı başvuru skorları|1.639 ve 418 fark kaydedildi, eşleşme iddia edilmedi|
|Bağımsız paket ve güvenli yeniden yükleme|418 girdide kol ve topluluk skorları için mutlak tolerans 1e-7, kararlar eşit. Ham örneğin skor farkı sıfır|

## Açık doğrulamalar

Gerçek Drive kaynak klasörleri, özgün NPZ arşivi, ağırlıklar, kilit ve geçmişler yerelde yoktu. Dolayısıyla asıl eşik, kayıtlı skorlarla eşleşme, 50 epoka kadar sekiz tam eğitim, Colab ve GPU ortamı doğrulanmadı. Gerçek ağırlıklı paket notebook çalışınca oluşturulur. Referans sayımlarından hesaplanmış bir performans sonucu sunulmadı.

## Deney 23 referans dosyaları için ek kontrol

Güncellenen notebook 144 hücre içerir. Tüm kod hücreleri derlendi. Değiştirilen referans okuma ve karşılaştırma işlevleri yerel 418 test klibinin gerçek kimlik ve etiketleriyle, geçici sentetik skorlar ve kaynak özetleri kullanılarak ayrıca sınandı. İki toplu dosya yokken farklı sıralardaki dört CSV doğru eşleşti. Yalnız sıkıştırılmış metrik kaydı, iki toplu dosyanın birlikte bulunması ve yalnız toplu tablolardan okuma yolları geçti. Eksik veya yinelenen kimlik, tutarsız skor ve yanlış checkpoint özeti reddedildi. Nihai ortalama sabit tutulduğunda bile değişen fold skoru tespit edildi.

Gerçek Drive tahminleri ve ağırlıkları bu ek kontrolde kullanılmadı. Eğitim veya optimizasyon yapılmadı. Önceki tam çalıştırma raporu 138 hücreli sürüme aittir.
