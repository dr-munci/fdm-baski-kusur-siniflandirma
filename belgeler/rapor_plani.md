# Rapor planı

Bu belge hiçbir deney çalıştırılmadan önce yazıldı. Rapor (`RAPOR.md`) bu plana göre
`rapor/sablon.md` şablonundan üretilir; her bölümün sorusu, o soruyu yanıtlayan aşama ve
üretilecek tablo/şekil burada sabittir. Sonuç ne çıkarsa çıksın bölüm raporda yer alır.

## Projenin sorusu

FDM 3D baskı sırasında çekilen fotoğraflardan beş kusur türü (Cracking, Layer_shifting,
Off_platform, Stringing, Warping) **modelin hiç görmediği bir baskıda ve çekim gününde**
ne kadar güvenilir tanınabilir, ve bu bir baskı izleme aracına nasıl dönüştürülür?

## Önceden sabitlenen değerlendirme kuralları

Bu kurallar tüm aşamalar için geçerlidir ve sonuçlara bakılarak değiştirilmez.

1. **Örnek birimi baskı oturumudur, kare değil.** Aynı sınıfta aralarında 10 dakikadan uzun
   boşluk olan kareler ayrı oturumdur. Bir oturum hiçbir zaman iki kümeye bölünmez.
2. **Üç değerlendirme düzeyi**, zorluk sırasıyla:
   - rastgele kare bölmesi (yalnızca sızıntıyı göstermek için, A02),
   - oturum bazlı bölme %70/%15/%15 ve oturum bazlı 3 katlamalı ÇD,
   - **gün bazlı "bir günü dışarıda bırak" (başlık metriği):** 8 çekim gününün her biri
     sırayla teste ayrılır; tüm günlerin katlama dışı tahminleri birleştirilip tek skor verilir.
3. **Başlık metriği:** 5 sınıf macro-F1. Yanında: doğruluk, sınıf bazlı F1, 4 sınıf macro-F1
   (Cracking + Layer_shifting = "katman kusuru", sonradan eşleme), oturum doğruluğu
   (bir oturumun karelerinin çoğunluk oyu).
4. **Belirsizlik:** oturumlar yeniden örneklenerek %95 bootstrap güven aralığı (2000 tekrar);
   iki yöntem karşılaştırılırken eşleştirilmiş bootstrap farkı. ESA'larda 2 tohum.
5. **Ayar seçimi test verisine bakılarak yapılmaz.** Hiperparametreler önceden sabittir
   (bkz. `fdm/ayarlar.py`); seçim gereken yerde (ör. ADALINE öğrenme oranı) yalnızca eğitim
   günleri içinden ayrılan bir doğrulama günü kullanılır.
6. **Dış veri** (nimbus200, SKZ, web görselleri) yalnızca eğitime eklenir ya da ayrı test
   edilir; bizim test günlerimize hiçbir zaman karışmaz.
7. Olumsuz sonuçlar da raporlanır (işe yaramayan maske, büyük omurga, DANN vb.).

## Bölümler

| # | Bölüm | Yanıtladığı soru | Aşama | Tablo / şekil |
|---|---|---|---|---|
| 1 | Özet | Tek paragrafta sonuç ve başlık tablosu | A07, A08, A09 | T1 başlık tablosu |
| 2 | Veri seti | Kaç kare, kaç oturum, kaç gün; sınıflar günlere nasıl dağılıyor? | A01 | T2 sınıf/oturum/gün sayıları, Ş1 gün × sınıf ısı haritası, Ş2 örnek kareler |
| 3 | Veri sızıntısı | Rastgele bölme neden %100 veriyor? | A02 | T3 rastgele ↔ oturum bölmesi, Ş3 komşu kare çifti |
| 4 | Temel ESA modelleri | Sıfırdan CNN ile transfer öğrenme oturum bölmesinde ne veriyor? | A03 | T4 test + ÇD, T5 sınıf bazlı F1, Ş4 karışıklık matrisleri, Ş5 eğitim eğrileri |
| 5 | Model ve çözünürlük | Daha büyük model ya da çözünürlük yardım ediyor mu? | A04 | T6 model × çözünürlük |
| 6 | Kısa yol analizi | Model neye bakıyor? Gün, renk, baskı kafası | A05 | T7 görülmüş/yeni gün doğruluğu, T8 gri ton testi, Ş6 Grad-CAM |
| 7 | Girişi daraltmak | Parça bandı, kafa maskesi, nesne maskesi kısa yolu kesiyor mu, skoru nasıl etkiliyor? | A06 | T9 ön işleme × ÇD, Ş7 ön işleme örnekleri, Ş8 Grad-CAM karşılaştırması |
| 8 | Gün bazlı değerlendirme (ESA) | Yeni bir çekim gününde ESA'lar ne veriyor? DANN ve nesne maskesi değiştiriyor mu? | A07 | T10 gün bazlı ESA tablosu (GA ile) |
| 9 | Dondurulmuş DINOv2 | Öz-denetimli özellik + doğrusal sınıflandırıcı ince ayardan iyi mi? Tam kare ↔ nesne kırpma | A08 | T11, eşleştirilmiş bootstrap |
| 10 | Sentetik katman kayması | Layer_shifting neden bulunamıyor; sentetik örnek çözüyor mu? Varyantlar, büyük omurga | A09 | T12 varyant tablosu, T13 gün × sınıf düzeni, Ş9 sentetik örnek, Ş10 karışıklık matrisi |
| 11 | Klasik YSA modelleri | Perceptron, ADALINE, MLP, RBF, PNN, LVQ, SOM, Hopfield ve YSA dışı yöntemler aynı girdide ne veriyor? Girdi mi, sınıflandırıcı mı belirleyici? | A10 | T14 model tablosu (özellik ve ham piksel) |
| 12 | Karar güvenilirliği | "Emin değilim" eşiği ve ardışık kare oylaması ne kazandırıyor? | A11 | T15 eşik tablosu, T16 pencere tablosu, Ş11 kapsama–doğruluk eğrisi |
| 13 | Dış veri ve Kusursuz sınıfı | Başka kameradan kusursuz kare eklenebilir mi? Kamera kısa yolu, kavram aktarımı | A12 | T17 SKZ, T18 nimbus, T19 nimbus İpliklenme eklemesi |
| 14 | Dağılım dışı dedektörü | Model tanımadığı görüntüde susabiliyor mu? 5/6 sınıf × dedektörlü/dedektörsüz | A13 | T20 dört model tablosu |
| 15 | Baskı sırasında kullanım | Kare kare canlı kullanımda karar ne zaman ve ne kadar kararlı geliyor? | A14 | T21 simülasyon tablosu, Ş12 bir baskının olasılık eğrisi |
| 16 | İnternet görselleriyle test | Tamamen yabancı görsellerde davranış | A15 | T22 web testi tablosu |
| 17 | Son model ve arayüz | Arayüzdeki model nasıl eğitildi, arayüz ne gösteriyor? | A16 | arayüz ekran görüntüleri |
| 18 | Tartışma ve sınırlamalar | Ne öğrendik, ne iddia edemiyoruz, sırada ne var? | – | – |
| Ek | Yeniden üretim | Kurulum, komutlar, klasör yapısı, süreler | – | – |

## Raporun üretimi

- Her aşama `ciktilar/sonuclar/aNN_*.json` yazar; içinde `rapor` anahtarı altında hazır
  Markdown tabloları ve tekil sayılar bulunur.
- `rapor/sablon.md` içinde `{{a08:baslik_tablosu}}` biçiminde yer tutucular vardır.
- Yorum paragrafları sonuçlar görüldükten sonra `rapor/yorumlar/aNN.md` dosyalarına yazılır
  ve şablona `{{yorum:a08}}` ile girer.
- `python -m rapor.uret` → `RAPOR.md`. Eksik sonuç varsa yer tutucu "*(bu aşama henüz
  çalıştırılmadı)*" olarak kalır; rapor her zaman üretilebilir.
