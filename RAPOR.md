# FDM 3D Baskı Kusurlarının Görüntüden Sınıflandırılması

*Yapay Sinir Ağları dersi projesi — rapor. Bu dosya `python -m rapor.uret` ile
`rapor/sablon.md` şablonundan ve `ciktilar/sonuclar/` altındaki sonuç dosyalarından üretilir;
tablolardaki hiçbir sayı elle yazılmamıştır. Üretim: 15.12.2026 10:21.*

## 1. Özet

**Soru.** Baskı sırasında çekilen tek bir fotoğraftan FDM baskı kusurunun türü, modelin hiç
görmediği bir çekim gününde de tanınabilir mi?

**Bulgular.**
1. **Rastgele bölme yanıltıcı.** Aynı baskının kareleri hem eğitime hem teste düştüğü için skor
   0,95–1,00 çıkıyor; baskı oturumuna göre bölününce 0,37–0,74'e iniyor.
2. **Daha büyük ağ, daha yüksek çözünürlük, giriş maskeleme ve gün-çekişmeli eğitim** ölçülebilir
   bir kazanç sağlamadı. İnce ayarlı EfficientNet-B0 gün bazlı değerlendirmede 0,578'de kalıyor.
3. **Ana yapılandırma** dondurulmuş DINOv2 özelliği + nesneye yakınlaşma + sentetik katman
   kayması + doğrusal sınıflandırıcı: 5 sınıfta **0,765**, Cracking ile Layer_shifting
   birleştirildiğinde **0,910**. 5 sınıfta ESA'ya göre fark +0,187 [+0,069, +0,302]. ADALINE aynı
   özelliklerle 0,794 verdi; fark belirsizlik payının içinde.
4. **Son 10 karenin ortalaması** skoru 0,827'ye çıkarıyor.
5. **Zayıf nokta:** Cracking ve Layer_shifting birbirinden güvenle ayrılamıyor (F1 0,52 ve 0,55).
6. **Yabancı görüntüde** sistem çoğunlukla susuyor: internet görsellerinin %93'ü "eğitim verisine
   benzemiyor" olarak işaretleniyor.

Güven aralıkları geniş; bağımsız örnek sayısı 1895 kare değil, 40 oturum ve 8 gündür.

**Başlık tablosu — gün bazlı değerlendirme** (bir çekim günü tamamen dışarıda; 8 günün katlama
dışı tahminleri birleşik). Şans düzeyi: 5 sınıfta %20, 4 sınıfta %25.

| Yapılandırma | Tohum | Macro-F1, 5 sınıf [%95 GA] | Macro-F1, 4 sınıf [%95 GA] | Layer_shifting F1 | Oturum doğruluğu (5 / 4) |
|---|---|---|---|---|---|
| **DINOv2 (dondurulmuş) + nesne kırpma + sentetik kayma** | – | 0,765 [0,574–0,822] | 0,910 [0,674–0,946] | 0,55 | %80,0 / %97,5 |
| DINOv2 (dondurulmuş) + nesne kırpma | – | 0,660 [0,476–0,710] | 0,926 [0,688–0,966] | 0,00 | %80,0 / %95,0 |
| DINOv2 (dondurulmuş), tam kare | – | 0,572 [0,388–0,636] | 0,830 [0,601–0,892] | 0,03 | %60,0 / %75,0 |
| ESA: EfficientNet-B0, tam kare | 2 | 0,578 [0,422–0,672] | 0,714 [0,549–0,803] | 0,27 | %62,5 / %72,5 |
| ESA: EfficientNet-B0, tam kare + DANN | 2 | 0,576 [0,415–0,668] | 0,729 [0,546–0,817] | 0,24 | %65,0 / %78,8 |
| ESA: EfficientNet-B0, nesne maskesi | 2 | 0,559 [0,410–0,646] | 0,683 [0,516–0,779] | 0,22 | %66,3 / %77,5 |

## 2. Veri seti

Kaggle *FDM 3D Printing Defect Dataset*: bir FDM yazıcının yanına sabitlenmiş kamerayla baskı
sırasında çekilmiş 3072×2048 piksellik fotoğraflar, beş kusur sınıfı. Toplam **1895**
kullanılabilir kare, **40** baskı oturumu, **8** çekim günü.

| Sınıf | Türkçe ad | Kare | Kullanılabilir kare | Oturum | Gün |
| :--- | :--- | ---: | ---: | ---: | ---: |
| Cracking | Çatlama | 472 | 469 | 8 | 4 |
| Layer_shifting | Katman kayması | 364 | 359 | 5 | 2 |
| Off_platform | Platform dışı | 91 | 91 | 3 | 2 |
| Stringing | İpliklenme | 447 | 442 | 9 | 4 |
| Warping | Eğilme | 538 | 534 | 15 | 4 |
| **Toplam** |  | **1.912** | **1.895** | **40** | **8** |

![Her sınıftan bir örnek kare](rapor/sekiller/a01_ornek_kareler.png)

*Şekil: Her sınıftan bir örnek kare.*

Dosya adları çekim anını taşır (`Image_20231128195336980.jpg`). Karelerin
**%97,8** kadarı aynı sınıftaki bir önceki kareden en fazla 60 saniye sonra
çekilmiştir: veri, az sayıda baskının sık örneklenmiş kare dizilerinden oluşur. Aynı sınıfta
aralarında 10 dakikadan uzun boşluk olan kareler ayrı *oturum* sayılmıştır.

Sınıfların çekim günlerine dağılımı (kare sayısı):

| Gün | Cracking | Layer_shifting | Off_platform | Stringing | Warping | Toplam | Oturum |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2023-11-28 | 90 | 221 | – | – | – | 311 | 4 |
| 2023-11-30 | 167 | – | – | – | – | 167 | 2 |
| 2023-12-28 | – | – | 22 | 24 | 173 | 219 | 6 |
| 2024-01-02 | – | – | 69 | – | 209 | 278 | 7 |
| 2024-01-03 | – | – | – | 184 | 36 | 220 | 5 |
| 2024-01-17 | – | – | – | – | 116 | 116 | 5 |
| 2024-01-18 | 106 | 138 | – | 195 | – | 439 | 7 |
| 2024-01-24 | 106 | – | – | 39 | – | 145 | 4 |
| **Toplam** | **469** | **359** | **91** | **442** | **534** | **1.895** | **40** |

![Gün × sınıf dağılımı](rapor/sekiller/a01_gun_sinif.png)

*Şekil: Gün × sınıf dağılımı.*

**Yorum.** Sınıf başına 91–534 kare var gibi görünse de bağımsız örnek sayısı çok daha küçüktür:
toplam 40 baskı, 8 çekim günü. Tablonun en önemli satırları şunlardır: Layer_shifting yalnızca 2
günde, Off_platform yalnızca 2 günde çekilmiştir ve Cracking ile Layer_shifting hep aynı günlerde
bir aradadır. Bu düzen, raporun geri kalanındaki iki ana bulgunun (gün kısa yolu ve
Cracking ↔ Layer_shifting karışıklığı) kaynağıdır; değerlendirme kuralları bu yüzden kare değil
oturum ve gün üzerinden kurulmuştur.

## 3. Veri sızıntısı: rastgele bölme neden işe yaramaz?

**Soru.** Kareler rastgele %70/%15/%15 bölünürse ne ölçmüş oluruz?

| Model | Rastgele bölme: test doğruluğu | Macro-F1 |
| :--- | ---: | ---: |
| Basit CNN (sıfırdan) | %95,4 | 0,953 |
| MobileNetV2 | %99,6 | 0,997 |

| Ölçü | Değer |
| :--- | ---: |
| Test karesi | 285 |
| Oturumu eğitim kümesinde de bulunan test karesi | %100,0 |
| Aynı sınıftaki en yakın eğitim karesine zaman farkı (medyan) | 30 sn |
| Zaman farkı, çeyrekler arası aralık | 30–30 sn |
| En yakın eğitim karesi ≤ 60 sn uzakta olan test karesi | %94,0 |
| En yakın eğitim karesi ≤ 5 dk uzakta olan test karesi | %100,0 |

Rastgele bölmede test karelerinin %100,0 kadarının oturumu eğitim kümesinde de vardır; bir test karesi, aynı sınıftaki en yakın eğitim karesinden medyan 30 saniye uzaktadır (%94,0 kadarı en çok 60 saniye).

![Rastgele bölmede eğitim ve test kümesine düşen komşu kareler](rapor/sekiller/a02_komsu_kareler.png)

*Şekil: Rastgele bölmede eğitim ve test kümesine düşen komşu kareler.*

**Yorum.** Rastgele bölmede sıfırdan eğitilen küçük bir CNN bile %95'i, MobileNetV2 %99,6'yı
buluyor. Bu genelleme değildir: her test karesinin oturumu eğitimde de vardır ve en yakın eğitim
karesi tipik olarak 30 saniye önce ya da sonra çekilmiş, neredeyse aynı görüntüdür. Model kusuru
tanımayı değil, baskıyı hatırlamayı öğrenir. Aynı modellerin oturum bazlı bölmedeki skorları
(4. bölüm) bu farkın büyüklüğünü gösterir.

Bundan sonraki tüm deneylerde bir oturumun kareleri tek bir kümede kalır. Oturum bazlı bölme:

| Sınıf | Eğitim kare (oturum) | Doğrulama kare (oturum) | Test kare (oturum) |
| :--- | ---: | ---: | ---: |
| Cracking | 329 (4) | 71 (2) | 69 (2) |
| Layer_shifting | 244 (3) | 62 (1) | 53 (1) |
| Off_platform | 66 (1) | 3 (1) | 22 (1) |
| Stringing | 311 (6) | 60 (1) | 71 (2) |
| Warping | 372 (8) | 80 (3) | 82 (4) |
| **Toplam** | **1.322 (22)** | **276 (8)** | **297 (10)** |

## 4. Temel ESA modelleri (oturum bazlı bölme)

**Soru.** Sıfırdan eğitilen basit bir CNN ile ImageNet ağırlıklı transfer öğrenme modelleri
(MobileNetV2, EfficientNet-B0), modelin görmediği baskılarda ne kadar başarılı?

Eğitim: iki aşama (önce yalnızca sınıflandırıcı baş, sonra ince ayar), sınıf ağırlıklı çapraz
entropi + etiket yumuşatma, erken durdurma; veri artırma olarak hafif afin dönüşüm, renk
titremesi, bulanıklık ve rastgele silme. Tek test kümesi az oturum içerdiğinden oturum bazlı
3 katlamalı çapraz doğrulama (ÇD) da verilir.

| Model | Rastgele bölme, test: macro-F1 (doğruluk) | Oturum bölmesi, test: macro-F1 (doğruluk) | Oturum ÇD macro-F1 (ort ± std, 3 katlama) |
| :--- | ---: | ---: | ---: |
| Basit CNN (sıfırdan) | 0,953 (%95,4) | 0,372 (%51,5) | 0,295 ± 0,111 |
| MobileNetV2 | 0,997 (%99,6) | 0,740 (%80,8) | 0,453 ± 0,093 |
| EfficientNet-B0 | – | 0,705 (%79,1) | 0,488 ± 0,067 |

Sınıf bazlı F1:

| Model | Değerlendirme | Cracking | Layer_shifting | Off_platform | Stringing | Warping | Macro-F1 |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Basit CNN (sıfırdan) | Test | 0,65 | 0,00 | 0,09 | 0,84 | 0,29 | 0,372 |
|  | ÇD (birleşik) | 0,25 | 0,06 | 0,10 | 0,63 | 0,48 | 0,305 |
| MobileNetV2 | Test | 0,73 | 0,26 | 0,78 | 0,99 | 0,93 | 0,740 |
|  | ÇD (birleşik) | 0,39 | 0,13 | 0,37 | 0,80 | 0,71 | 0,479 |
| EfficientNet-B0 | Test | 0,73 | 0,04 | 0,84 | 0,98 | 0,94 | 0,705 |
|  | ÇD (birleşik) | 0,43 | 0,21 | 0,53 | 0,84 | 0,74 | 0,549 |

![Oturum bölmesi test kümesinde karışıklık matrisleri](rapor/sekiller/a03_karisiklik.png)

*Şekil: Oturum bölmesi test kümesinde karışıklık matrisleri.*

![Eğitim ve doğrulama eğrileri](rapor/sekiller/a03_egitim_egrileri.png)

*Şekil: Eğitim ve doğrulama eğrileri.*

**Yorum.**
- Sızıntı kaldırılınca tablo tamamen değişiyor: basit CNN 0,95'ten 0,37'ye, MobileNetV2 1,00'dan
  0,74'e iniyor. Çapraz doğrulamada skorlar daha da düşük (0,30–0,49); tek test kümesi iyimser,
  çünkü yalnızca 10 oturum içeriyor ve bazı sınıflar tek oturumla temsil ediliyor.
- Transfer öğrenme, sıfırdan eğitilen ağdan her ölçütte belirgin biçimde iyi. İki transfer modeli
  arasındaki fark ise katlamalar arası standart sapmanın içinde; tek test kümesinde MobileNetV2,
  ÇD'de EfficientNet-B0 önde. Sonraki aşamalarda ÇD'ye göre EfficientNet-B0 kullanıldı.
- Stringing ve Warping görsel olarak belirgin ve iyi genelleşiyor. Layer_shifting neredeyse hiç
  tanınmıyor (F1 0,04–0,26) ve çoğunlukla Cracking ile karışıyor; Off_platform az oturumlu olduğu
  için katlamaya göre çok oynuyor.

## 5. Daha büyük model, daha yüksek çözünürlük

**Soru.** Darboğaz model kapasitesi ya da giriş çözünürlüğü mü?

| Model | Parametre | 224 px: ÇD macro-F1 (ort ± std) | 384 px: ÇD macro-F1 (ort ± std) |
| :--- | ---: | ---: | ---: |
| MobileNetV2 | 2,2 M | 0,453 ± 0,093 | – |
| EfficientNet-B0 | 4,0 M | 0,488 ± 0,067 | 0,511 ± 0,130 |
| ResNet50 | 23,5 M | 0,475 ± 0,133 | – |
| ConvNeXt-Tiny | 27,8 M | 0,460 ± 0,136 | – |

**Yorum.** Parametre sayısı 2 milyondan 28 milyona çıkarken ÇD skoru 0,45–0,49 bandında kalıyor;
384 piksel girişin getirdiği +0,02 de katlamalar arası standart sapmanın (±0,07–0,13) çok
altında. Hiçbir model ötekinden ayırt edilebilir biçimde iyi değil. Denenen aralıkta kapasite ya da
çözünürlük darboğaz görünmüyor; en olası sınır, bağımsız baskı sayısı. Kapsam planlandığı gibi
tutuldu: 384 piksel yalnızca EfficientNet-B0 ile denendi.

## 6. Kısa yol analizi: model neye bakıyor?

**Soru.** Oturum bazlı bölmedeki başarının ne kadarı kusurun kendisinden, ne kadarı çekim
düzeninden (gün, ışık, kadraj, filament rengi) geliyor?

**Gün etkisi.** ÇD'de her test karesi için, aynı sınıftan aynı gün çekilmiş bir oturumun
eğitimde bulunup bulunmadığına bakıldı (EfficientNet-B0):

| Sınıf | Görülmüş gün: doğruluk (doğru/kare) | Yeni gün: doğruluk (doğru/kare) |
| :--- | ---: | ---: |
| Cracking | %49,8 (136/273) | %37,2 (73/196) |
| Layer_shifting | %24,9 (55/221) | %6,5 (9/138) |
| Off_platform | %95,7 (66/69) | %22,7 (5/22) |
| Stringing | %72,8 (276/379) | %82,5 (52/63) |
| Warping | %84,5 (421/498) | %13,9 (5/36) |
| **Toplam** | **%66,2 (954/1440)** | **%31,6 (144/455)** |

**Renk testi.** Test görüntüleri gri tonlamaya çevrildiğinde:

| Model | Test girişi | Macro-F1 | Cracking | Layer_shifting | Off_platform | Stringing | Warping |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| MobileNetV2 | Renkli | 0,740 | 0,73 | 0,26 | 0,78 | 0,99 | 0,93 |
|  | Gri ton | 0,581 | 0,85 | 0,14 | 0,22 | 0,96 | 0,73 |
|  | Fark | −0,159 | +0,12 | −0,12 | −0,56 | −0,04 | −0,20 |
| EfficientNet-B0 | Renkli | 0,705 | 0,73 | 0,04 | 0,84 | 0,98 | 0,94 |
|  | Gri ton | 0,534 | 0,68 | 0,07 | 0,16 | 0,94 | 0,82 |
|  | Fark | −0,171 | −0,05 | +0,04 | −0,68 | −0,04 | −0,12 |

**Grad-CAM.**

![Tam kare EfficientNet-B0: Grad-CAM örnekleri](rapor/sekiller/a05_gradcam.png)

*Şekil: Tam kare EfficientNet-B0: Grad-CAM örnekleri.*

EfficientNet-B0 için Grad-CAM enerjisinin ortalama %24,5 kadarı karenin üst %30 bandına (yalnızca baskı kafası) düşer (297 test karesi; eşit dağılmış dikkat %30 verirdi).

**Yorum.**
- **Oturum bazlı bölme de yeterli değil.** Test karesinin sınıfından aynı gün çekilmiş bir oturum
  eğitimde varsa doğruluk %66, yoksa %32 (şans %20). Aynı gün çekilen baskılar kadraj, ışık ve
  filament rengini paylaşıyor ve model bunlara yaslanıyor.
- **Sınıflar çok farklı davranıyor.** Stringing yeni günde de tanınıyor (%83): bu sınıf
  günden bağımsız öğreniliyor. Warping (%85 → %14) ve Off_platform (%96 → %23) ise neredeyse tamamen günün
  düzenine bağlı; Layer_shifting görülmüş günde bile
  ancak %25 tanınıyor.
- **Renk bir kısa yol.** Gri tonlamada macro-F1 0,16–0,17 düşüyor; düşüşün büyük kısmı
  Off_platform'dan geliyor (F1 0,8 → 0,2): model bu sınıfta büyük ölçüde renge dayanıyor.
- **Grad-CAM** örneklerinde dikkat çoğunlukla parçanın üzerinde, ama Warping örneğinde baskı
  kafasında ve arka planda. Dikkatin dörtte biri parçanın hiç bulunmadığı üst banda düşüyor.
- **Sonuç:** oturum bazlı skorların bir kısmı çekim düzeninden geliyor. Bu yüzden 8. bölümden
  itibaren başlık metriği, bir çekim gününü tamamen dışarıda bırakan değerlendirmedir.

## 7. Girişi daraltmak: parça bandı, kafa maskesi, nesne maskesi

**Soru.** Modelin bakabileceği alanı kusurun bulunduğu bölgeye daraltmak kısa yolu keser mi;
skoru nasıl etkiler?

- **Parça bandı:** karenin dikey %30–90 bandı, 224×560 giriş.
- **+ Kafa maskesi:** banttaki baskı kafası otomatik bulunup nötr griyle örtülür.
- **+ Nesne maskesi:** yalnızca baskı nesnesi (parça ve iplikler) bırakılır; renkli filament
  doygunluk eşiğiyle, gri filament SAM (Segment Anything) ile ayrılır.

![Aynı karenin dört ön işlemesi](rapor/sekiller/a06_onisleme_ornekleri.png)

*Şekil: Aynı karenin dört ön işlemesi.*

| Ön işleme | ÇD macro-F1 (ort ± std) | Oturum bölmesi, test macro-F1 | Görülmüş gün doğruluğu | Yeni gün doğruluğu | Fark |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Tam kare (224×224) | 0,488 ± 0,067 | 0,705 | %66,2 (954/1440) | %31,6 (144/455) | +34,6 puan |
| Parça bandı (224×560) | 0,488 ± 0,124 | 0,685 | %62,2 (895/1440) | %35,8 (163/455) | +26,3 puan |
| Parça bandı + kafa maskesi | 0,597 ± 0,077 | 0,732 | %74,3 (1070/1440) | %27,0 (123/455) | +47,3 puan |
| Parça bandı + nesne maskesi | 0,532 ± 0,074 | 0,718 | %57,4 (826/1440) | %34,1 (155/455) | +23,3 puan |

Yeni günde sınıf bazında doğru tahmin:

| Sınıf (yeni gün: doğru/kare) | Tam kare (224×224) | Parça bandı (224×560) | Parça bandı + kafa maskesi | Parça bandı + nesne maskesi |
| :--- | ---: | ---: | ---: | ---: |
| Cracking | 73/196 | 73/196 | 34/196 | 58/196 |
| Layer_shifting | 9/138 | 1/138 | 0/138 | 5/138 |
| Off_platform | 5/22 | 11/22 | 22/22 | 22/22 |
| Stringing | 52/63 | 63/63 | 63/63 | 60/63 |
| Warping | 5/36 | 15/36 | 4/36 | 10/36 |
| **Toplam** | **144/455** | **163/455** | **123/455** | **155/455** |

1895 karenin 1526 tanesinde nesne renk eşiğiyle, 306 tanesinde SAM ile ayrıldı; 63 karede ayırma başarısız oldu ve yalnızca baskı kafası örtüldü.

![Ön işlemeye göre Grad-CAM](rapor/sekiller/a06_gradcam.png)

*Şekil: Ön işlemeye göre Grad-CAM.*

**Yorum.**
- **Girişi daraltmak skoru düşürmüyor,** ama güvenilir bir kazanç da göstermiyor: ÇD
  skorları 0,49–0,60 arasında. En yüksek değer kafa maskesinde (0,60; tam kareden +0,11); tek
  tohum ve üç katlamayla, ±0,07–0,12 sapma varken bu bir üstünlük kanıtı sayılmaz.
- **Gün bağımlılığı kaybolmuyor.** Görülmüş gün ile yeni gün arasındaki fark her ön işlemede
  büyük kalıyor (23–47 puan); en küçük fark nesne maskesinde. Kafa maskesi görülmüş günlerdeki
  başarıyı artırırken yeni gündeki başarıyı artırmıyor: model, kafanın altında görünür kalan
  alandan da güne özgü ipucu bulabiliyor.
- **Neyi değiştiriyor?** Yeni günde Off_platform 5/22'den 22/22'ye, Stringing 52/63'ten
  60–63/63'e çıkıyor (Off_platform artışı iki maskede de var, tek oturumluk 22 kareye dayanıyor). Cracking ve Layer_shifting ise yalnızca nesne pikselleriyle de ayrılamıyor
  (Layer_shifting 0–9/138); Warping her koşulda zayıf.
- **Grad-CAM** örneklerinde daraltılmış girişlerde dikkat parçanın kenarlarına ve ipliklere
  iniyor; tam karede arka plana da yayılıyor.
- **Nesne maskesi** karelerin %97'sinde çalışıyor; 63 karede (ince gri parçalar) ayırma başarısız
  olup yalnızca kafa örtülüyor.
- **Sonuç:** ESA ince ayarında kısa yolu girişte kesmek "doğru yere bakan" ama daha başarılı
  olmayan modeller veriyor. Nesneye yakınlaşma fikri 9. bölümde, ince ayar yerine dondurulmuş bir
  temsille birlikte yeniden kullanılıyor.

## 8. Gün bazlı değerlendirme (ESA)

**Soru.** Model bir çekim gününü hiç görmediğinde ne olur? Kısa yolu girişte (nesne maskesi)
ya da eğitimde (sınıf koşullu gün-çekişmeli eğitim, DANN) bastırmak sonucu değiştirir mi?

Bu aşamadan itibaren başlık metriği budur: 8 günün her biri sırayla teste ayrılır, tahminler
birleştirilir; güven aralıkları oturumlar yeniden örneklenerek hesaplanır.

| Yapılandırma | Tohum | Macro-F1, 5 sınıf [%95 GA] | Macro-F1, 4 sınıf [%95 GA] | Layer_shifting F1 | Oturum doğruluğu (5 / 4) | Doğruluk | Tohum başına macro-F1 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ESA: EfficientNet-B0, tam kare | 2 | 0,578 [0,422–0,672] | 0,714 [0,549–0,803] | 0,27 | %62,5 / %72,5 | %60,0 | 0,612 / 0,543 |
| ESA: EfficientNet-B0, tam kare + DANN | 2 | 0,576 [0,415–0,668] | 0,729 [0,546–0,817] | 0,24 | %65,0 / %78,8 | %57,4 | 0,567 / 0,585 |
| ESA: EfficientNet-B0, nesne maskesi | 2 | 0,559 [0,410–0,646] | 0,683 [0,516–0,779] | 0,22 | %66,3 / %77,5 | %59,3 | 0,565 / 0,552 |

Tam kareye göre eşleştirilmiş bootstrap farkları:

- **ESA: EfficientNet-B0, tam kare + DANN** − ESA: EfficientNet-B0, tam kare: 5 sınıf macro-F1 farkı −0,002 (%95 GA −0,033 … +0,031; p = 0,888); 4 sınıf macro-F1 farkı +0,015 (%95 GA −0,030 … +0,061; p = 0,580).
- **ESA: EfficientNet-B0, nesne maskesi** − ESA: EfficientNet-B0, tam kare: 5 sınıf macro-F1 farkı −0,019 (%95 GA −0,100 … +0,065; p = 0,655); 4 sınıf macro-F1 farkı −0,031 (%95 GA −0,134 … +0,065; p = 0,503).

**Yorum.**
- **Kısa yolu bastırma denemeleri kazandırmadı.** DANN (−0,002) ve nesne maskesi (−0,019) ile tam
  kare arasındaki farkların aralıkları sıfırı rahatça içeriyor. Bu, yöntemlerin etkisiz olduğunu
  kanıtlamaz; 40 oturumla ±0,03 (DANN) ile ±0,1 (nesne maskesi) arasındaki farklar ayırt edilemiyor.
- **Tohum etkisi yöntem etkisinden büyük:** aynı tam kare modeli iki tohumda 0,612 ve 0,543
  veriyor. Tek tohumla yapılan bir karşılaştırma yanlış sonuca götürebilirdi.
- **Başlık skoru 0,58.** Rastgele bölmedeki 0,95–1,00 ile karşılaştırıldığında, sızıntının
  ve çekim düzeninin skoru ne kadar şişirdiği görülüyor. Layer_shifting F1 0,22–0,27'de kalıyor.

## 9. Dondurulmuş DINOv2 + doğrusal sınıflandırıcı

**Soru.** ~40 bağımsız oturumla bir ağı ince ayarlamak yerine, öz-denetimli eğitilmiş genel
bir temsili dondurup üstüne yalnızca doğrusal bir sınıflandırıcı eğitmek daha iyi genelleşir mi?
Nesneye tam çözünürlükte yakınlaşmak ince kusurları görünür kılar mı?

- Özellik: DINOv2-base, [CLS ; yama ortalaması], 1536 boyut.
- Sınıflandırıcı: standartlaştırma + lojistik regresyon (C = 0,1, önceden sabit).
- **Tam kare:** tüm fotoğraf 224×336. **Nesne kırpma:** nesne maskesinin sınır kutusu orijinal
  3072×2048 fotoğraftan kesilir, 336×336.

| Giriş | Macro-F1, 5 sınıf [%95 GA] | Macro-F1, 4 sınıf [%95 GA] | Doğruluk | Cracking | Layer_shifting | Off_platform | Stringing | Warping | Oturum doğruluğu (5 / 4) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| DINOv2 (dondurulmuş), tam kare | 0,572 [0,388–0,636] | 0,830 [0,601–0,892] | %55,1 | 0,27 | 0,03 | 0,92 | 0,97 | 0,67 | %60,0 / %75,0 |
| DINOv2 (dondurulmuş) + nesne kırpma | 0,660 [0,476–0,710] | 0,926 [0,688–0,966] | %65,7 | 0,51 | 0,00 | 0,96 | 0,95 | 0,88 | %80,0 / %95,0 |

Eşleştirilmiş bootstrap (aynı oturum örneklemlerinde fark):

- **Nesne kırpma − tam kare:** 5 sınıf +0,088 [+0,026, +0,161] (0,572 → 0,660; p = 0,003); 4 sınıf +0,096 [+0,026, +0,191] (0,830 → 0,926; p = 0,007)
- **DINOv2 nesne kırpma − EfficientNet-B0 tam kare (2 tohum ortalaması):** 5 sınıf +0,082 [−0,021, +0,196] (0,578 → 0,660; p = 0,122); 4 sınıf +0,212 [+0,109, +0,309] (0,714 → 0,926; p < 0,001)
- **DINOv2 tam kare − EfficientNet-B0 tam kare (2 tohum ortalaması):** 5 sınıf −0,006 [−0,107, +0,105] (0,578 → 0,572; p = 0,953); 4 sınıf +0,116 [+0,007, +0,221] (0,714 → 0,830; p = 0,038)
- Fark = ikinci yöntem − birinci yöntem; köşeli parantez %95 eşleştirilmiş bootstrap aralığı (2000 tekrar, oturumlar yeniden örneklenir), p iki yönlü.

**Yorum.**
- Nesneye tam çözünürlükte yakınlaşmak anlamlı bir kazanç: 5 sınıfta +0,09, 4 sınıfta +0,10
  (aralıklar sıfırı içermiyor). Çatlak gibi ince kusurlar 224 piksele küçültülmüş tam karede
  kayboluyordu; Cracking F1 0,27'den 0,51'e, Warping 0,67'den 0,88'e çıkıyor.
- Dört sınıflı görevde (Cracking + Layer_shifting birleşik) nesne kırpmalı model 0,93'e ulaşıyor
  ve oturumların %95'ini doğru sınıflandırıyor. Bu veriyle güvenle desteklenen görev budur.
- Beş sınıfta darboğaz tek bir sınıf: Layer_shifting F1 0,00. Model bu sınıfın karelerinin
  neredeyse tamamına Cracking diyor. Bir sonraki bölüm bunu ele alıyor.
- ESA ince ayarıyla karşılaştırma (8. bölüm) aynı gün bazlı katlamalar üzerindedir; doğrusal
  sınıflandırıcı belirlenimci olduğundan tohum yoktur ve C değeri ayarlanmamıştır.

## 10. Sentetik katman kayması ve Cracking ↔ Layer_shifting karışıklığı

**Soru.** Layer_shifting neden bulunamıyor? Eğitim günlerindeki nesne kırpmalarının üst kısmını
yatayda kaydırarak üretilen yapay örnekler yardımcı olur mu?

![Kaynak nesne kırpması ve sentetik katman kayması](rapor/sekiller/a09_sentetik_ornek.png)

*Şekil: Kaynak nesne kırpması ve sentetik katman kayması.*

Varyantlar (gün bazlı, 8 katlama):

| Varyant | Macro-F1 | Cracking F1 | Layer_shifting F1 | Cracking→LS | LS→Cracking |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **Ana ayar** — Cracking + Warping, 1/3, kayma %6–14 (335 sentetik kare) | **0,765** | 0,52 | 0,55 | 219 | 94 |
| Yalnız Warping, 1/3, kayma %6–14 (178 sentetik kare) | 0,695 | 0,50 | 0,18 | 172 | 294 |
| Yalnız Warping, hepsi, kayma %6–14 (534 sentetik kare) | 0,687 | 0,51 | 0,14 | 168 | 305 |
| Cracking + Warping, 1/3, kayma %12–25 (335 sentetik kare) | 0,730 | 0,48 | 0,40 | 224 | 178 |
| Layer_shifting dışı tüm sınıflar, 1/3, kayma %6–14 (512 sentetik kare) | 0,739 | 0,50 | 0,50 | 221 | 118 |
| Sentetik yok (A08, nesne kırpma) | 0,660 | 0,51 | 0,00 | 160 | 329 |
| DINOv2-**large**, ana ayar | 0,744 | 0,45 | 0,49 | 241 | 132 |

Eşleştirilmiş bootstrap:

- **Ana ayar − sentetiksiz nesne kırpma:** 5 sınıf +0,105 [+0,015, +0,172] (0,660 → 0,765; p = 0,022); 4 sınıf −0,016 [−0,041, +0,015] (0,926 → 0,910; p = 0,359)
- **Ana ayar − EfficientNet-B0 tam kare (2 tohum ortalaması):** 5 sınıf +0,187 [+0,069, +0,302] (0,578 → 0,765; p = 0,003); 4 sınıf +0,196 [+0,093, +0,304] (0,714 → 0,910; p = 0,001)
- **DINOv2-large − DINOv2-base (ikisi de ana ayar):** 5 sınıf −0,021 [−0,085, +0,037] (0,765 → 0,744; p = 0,492); 4 sınıf +0,009 [−0,037, +0,056] (0,910 → 0,919; p = 0,597)
- Fark = ikinci yöntem − birinci yöntem; köşeli parantez %95 eşleştirilmiş bootstrap aralığı (2000 tekrar, oturumlar yeniden örneklenir), p iki yönlü.

![Ana ayarın gün bazlı karışıklık matrisi](rapor/sekiller/a09_karisiklik.png)

*Şekil: Ana ayarın gün bazlı karışıklık matrisi.*

Cracking ve Layer_shifting karelerinin çekim günlerine dağılımı:

| Gün | Cracking | Layer_shifting | Diğer sınıflar |
| :--- | ---: | ---: | :--- |
| 28.11.2023 | 90 | 221 | – |
| 30.11.2023 | 167 | – | – |
| 18.01.2024 | 106 | 138 | Stringing 195 |
| 24.01.2024 | 106 | – | Stringing 39 |
| diğer 4 gün | – | – | Off_platform 91, Stringing 208, Warping 534 |

**Yorum.**
- **Neden bulunamıyor?** Gün düzeni tablosu yanıtı veriyor: Layer_shifting yalnızca iki günde
  çekilmiş ve ikisinde de aynı parçayla Cracking de var. Bir gün teste ayrıldığında eğitimde
  Layer_shifting için tek gün kalıyor; model kusuru değil günü ve parçayı öğreniyor. Sentetik
  örnek yokken iki sınıf neredeyse yer değiştirerek tahmin ediliyor (359 Layer_shifting karesinin
  329'una Cracking deniyor).
- **Sentetik kayma işe yarıyor:** Layer_shifting F1 0,00'dan 0,55'e, 5 sınıf macro-F1 0,660'tan
  0,765'e çıkıyor (+0,105, aralık sıfırı içermiyor). Bedeli, Cracking karelerinin Layer_shifting
  sanılmasının artması (160 → 219); bu yüzden 4 sınıflı skor değişmiyor (fark anlamsız).
- **Varyantlar ana ayarı geçemiyor.** Kaynaktan Cracking'i çıkarmak sonucu bozuyor (0,69):
  yapay kaymanın tam da Cracking'e benzeyen parçalarda görülmesi gerekiyor. Daha büyük kayma ve
  daha fazla kaynak sınıf da daha kötü. Varyantlar aynı test günlerinde karşılaştırıldığı için
  "ana ayar en iyisi" ifadesi iyimserdir; ana ayar önceden sabitlenmiş, varyantlar yalnızca
  duyarlılık analizi olarak sunulmuştur.
- **Daha büyük omurga kazandırmıyor:** DINOv2-large 0,744, fark anlamsız. Darboğaz temsil
  kapasitesi değil, Cracking ve Layer_shifting'in farklı günlerden bağımsız örneklerinin azlığı.

## 11. Klasik YSA modelleri ve YSA dışı yöntemler

**Soru.** Derste işlenen klasik ağlar bu görevde ne verir; belirleyici olan sınıflandırıcı mı,
girdi mi?

İki girdi: (a) ana modelin girdisi olan 1536 boyutlu DINOv2 özelliği, (b) aynı nesne
kırpmasının 32×32 gri ton ham pikselleri. Ölçekleme ve PCA her katlamada yalnızca eğitim
günlerinde öğrenilir. LVQ1, Kohonen SOM, RBF ağı, PNN, Hopfield ve ADALINE elle yazılmıştır.
Seçim gerektiren hiperparametreler (ör. ADALINE öğrenme oranı) eğitim günleri içinden ayrılan
bir doğrulama günüyle seçilir.

| Model | Grup | Macro-F1 | Doğruluk | 10 kare oy F1 | Cracking | Layer_shifting | Off_platform | Stringing | Warping |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ADALINE (LMS)* | Klasik YSA | **0,794** | %77,4 | 0,817 | 0,61 | 0,58 | 0,96 | 0,99 | 0,84 |
| SVM, doğrusal | YSA dışı | 0,765 | %72,4 | 0,802 | 0,53 | 0,59 | 0,96 | 0,96 | 0,78 |
| Lojistik regresyon (ana model) | YSA dışı | 0,765 | %72,9 | 0,814 | 0,52 | 0,55 | 0,96 | 0,96 | 0,83 |
| MLP (1 gizli katman, 256 nöron, geri yayılım) | Klasik YSA | 0,719 | %68,1 | 0,748 | 0,48 | 0,48 | 0,90 | 0,98 | 0,75 |
| SVM, RBF çekirdek | YSA dışı | 0,702 | %66,3 | 0,731 | 0,41 | 0,47 | 0,90 | 0,94 | 0,79 |
| RBF ağı (60 merkez) | Klasik YSA | 0,690 | %63,2 | 0,700 | 0,50 | 0,34 | 0,95 | 0,94 | 0,72 |
| Perceptron | Klasik YSA | 0,665 | %66,8 | 0,682 | 0,51 | 0,42 | 0,71 | 0,97 | 0,72 |
| Random Forest | YSA dışı | 0,656 | %59,6 | 0,671 | 0,32 | 0,40 | 0,94 | 0,95 | 0,67 |
| Gauss Naive Bayes | YSA dışı | 0,629 | %57,9 | 0,639 | 0,37 | 0,31 | 0,91 | 0,92 | 0,64 |
| LVQ1 (sınıf başına 6 prototip) | Klasik YSA | 0,625 | %58,3 | 0,636 | 0,42 | 0,12 | 0,92 | 0,96 | 0,70 |
| PNN (olasılıksal sinir ağı) | Klasik YSA | 0,617 | %62,9 | 0,601 | 0,56 | 0,06 | 0,84 | 0,93 | 0,69 |
| k-en yakın komşu (k=15) | YSA dışı | 0,609 | %54,7 | 0,623 | 0,39 | 0,10 | 0,97 | 0,93 | 0,66 |
| Kohonen SOM (12×12, denetimsiz) | Klasik YSA | 0,596 | %56,1 | 0,625 | 0,44 | 0,05 | 0,94 | 0,93 | 0,63 |
| Hopfield (ilişkisel bellek) | Klasik YSA | 0,337 | %33,5 | 0,372 | 0,21 | 0,48 | 0,37 | 0,29 | 0,33 |

Ham piksel girdisiyle:

| Model | Grup | Macro-F1 | Doğruluk | 10 kare oy F1 |
| :--- | :--- | ---: | ---: | ---: |
| Random Forest | YSA dışı | **0,389** | %46,2 | 0,415 |
| Lojistik regresyon | YSA dışı | 0,365 | %43,0 | 0,374 |
| SVM, RBF çekirdek | YSA dışı | 0,344 | %40,4 | 0,352 |
| LVQ1 (sınıf başına 6 prototip) | Klasik YSA | 0,340 | %38,9 | 0,361 |
| MLP (1 gizli katman, 256 nöron, geri yayılım) | Klasik YSA | 0,338 | %40,1 | 0,355 |

\* ADALINE öğrenme oranı her katlamada {1e-3, 1e-4, 1e-5} ızgarasından, eğitim günleri içinden ayrılan bir doğrulama günündeki (en çok sınıf içeren eğitim günü) dengeli doğruluğa göre seçildi; test gününe bakılmadı. Seçilen değerler: 1e-5 (8 katlama); gün bazlı macro-F1 **0,794**. Karşılaştırma için, seçim yapılmadan tüm katlamalarda sabit öğrenme oranıyla: 1e-3 → 0,206 (ıraksadı), 1e-4 → 0,568, 1e-5 → 0,794. Aynı kayıp fonksiyonunun kapalı çözümü (ridge en küçük kareler, α = 1, önceden sabit): 0,713.

**Yorum.**
- **Belirleyici olan sınıflandırıcı değil, girdi.** Aynı modeller 32×32 ham pikselle 0,34–0,39'da
  kalıyor, DINOv2 özelliğiyle 0,60–0,79'a çıkıyor (Hopfield hariç).
- **Doğrusal modeller en iyisi.** ADALINE, doğrusal SVM ve lojistik regresyon 0,77–0,79
  aralığında; aralarındaki fark ana modelin güven aralığının (±0,1) çok içinde. Doğrusal olmayan
  modeller (MLP, RBF çekirdekli SVM, RBF ağı, kNN, Random Forest) daha kötü: ~40 oturumla esnek
  modeller güne özgü ayrıntıyı ezberliyor; özellik uzayı sınıfları zaten doğrusal ayırıyor.
- **ADALINE'in öğrenme oranı kritik** ve bu kez test gününe bakılmadan seçildi: sekiz katlamanın
  sekizinde doğrulama günü 1e-5'i seçti; 1e-3 ıraksıyor. Kapalı çözüm (ridge, α = 1) 0,713'te
  kalıyor: olası bir açıklama, çevrim içi LMS'in az sayıda epokla durmasının ek bir
  düzenlileştirme gibi davranmasıdır; bu ayrıca sınanmadı.
- **Perceptron ADALINE'den kötü** (0,67 ↔ 0,79): sınıflar tam ayrılamadığı için perceptron kuralı
  yakınsamıyor; ortalama kare hata ayrılamayan veride de kararlı bir çözüm buluyor.
- **Prototip ve yoğunluk temelli ağlar (LVQ, PNN, SOM, kNN) Layer_shifting'i bulamıyor**
  (F1 0,05–0,12): bu sınıfın örnekleri özellik uzayında Cracking'e çok yakın.
- **Hopfield bir sınıflandırıcı değil, ilişkisel bellektir;** sürekli özellikleri ±1'e indirmek
  bilgiyi siliyor. Karşılaştırma için tutuldu.
- Ana model olarak lojistik regresyon korundu: olasılık verdiği için "emin değilim" eşiği ve
  olasılık ortalamalı oylama onunla kurulabiliyor; ADALINE ile farkı gürültü düzeyinde.

## 12. Karar güvenilirliği: "emin değilim" ve ardışık kare oylaması

**Soru.** Model ne zaman susmalı; aynı baskının ardışık kareleri birlikte kullanılırsa ne
kazanılır?

**"Emin değilim" eşiği** — en yüksek olasılık eşiğin altındaysa karar verilmez (ana modelin
gün bazlı katlama dışı olasılıkları):

| Eşik | Karar verilen kare | Karar verilenlerde doğruluk | Macro-F1 | Reddedilenlerin doğruluğu |
| :--- | ---: | ---: | ---: | ---: |
| yok | %100,0 | %72,9 | 0,765 | – |
| 0,50 | %96,5 | %73,8 | 0,768 | %49 |
| **0,70 (varsayılan)** | **%80,3** | **%78,1** | **0,790** | **%52** |
| 0,90 | %58,8 | %82,9 | 0,798 | %59 |

![Kapsama – doğruluk eğrisi](rapor/sekiller/a11_kapsama.png)

*Şekil: Kapsama – doğruluk eğrisi.*

**Ardışık kare oylaması** — aynı baskının son *k* karesinin olasılıkları ortalanır (yalnızca
geçmiş kareler; gerçek zamanlı kullanıma uygun):

| Pencere (kare) | Süre | Doğruluk | Macro-F1 | Cracking F1 | Layer_shifting F1 | Eşik 0,70: kapsama / doğruluk |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 (tek kare) | 0,5 dk | %73,1 | 0,765 | 0,52 | 0,56 | %80 / %78,4 |
| 3 | 1,5 dk | %78,1 | 0,807 | 0,57 | 0,61 | %72 / %81,8 |
| 5 | 2,5 dk | %79,4 | 0,818 | 0,57 | 0,63 | %71 / %82,6 |
| 10 | 5,0 dk | %80,5 | 0,827 | 0,59 | 0,64 | %69 / %84,1 |
| 20 | 10,0 dk | %81,0 | 0,830 | 0,59 | 0,65 | %63 / %86,1 |

**Yorum.**
- **Eşik gerçekten zor kareleri ayıklıyor** (reddedilenlerin yarısı yanlış olurdu), ama kazanç
  sınırlı: 0,70 eşiğiyle karelerin beşte birinden vazgeçip doğruluğu %73'ten %78'e çıkarıyoruz.
  Model yeni bir çekim gününde yanlış tahminlerine de sıklıkla yüksek güven veriyor. Eşik aynı
  katlama dışı tahminler üzerinde seçildiğinden tablo hafif iyimserdir.
- **Oylama, modeli değiştirmeden en büyük kazancı veriyor:** son 10 karenin (5 dakika)
  ortalaması macro-F1'i 0,765'ten 0,827'ye çıkarıyor; kazancın çoğu ilk 5–10 karede. Tek kare
  hataları dağınık olduğu için komşu kareler onları bastırıyor.
- **Sınırı:** bir baskının tamamı yanlış tahmin ediliyorsa (Cracking ↔ Layer_shifting) oylama
  bunu düzeltemez; Cracking ve Layer_shifting F1'leri 0,6 civarında kalıyor.

## 13. Dış veri ve Kusursuz sınıfı

**Soru.** Veri setinde kusursuz baskı yok. Başka kameralardan alınan kusursuz karelerle bir
"Kusursuz" sınıfı kurulabilir mi?

**SKZ Nozzle_Cam** (gri tonlamalı, üstten çekim; 150 iyi + 150 Stringing karesi):

|  | Nesne kırpma | Tam kare |
| :--- | ---: | ---: |
| Kamera kaynağını (biz / SKZ) ayırt etme doğruluğu | %99,8 | %100,0 |
| **A.** Kusursuz yalnızca SKZ'den: SKZ **Stringing** karelerinin "Kusursuz" denme oranı | **%100,0** | **%100,0** |
| A. Bizim test karelerimizin "Kusursuz" denme oranı | %0,0 | %0,0 |
| **B.** SKZ Stringing de eğitimde: SKZ içinde iyi / Stringing doğruluğu | %94,0 / %94,0 | %94,0 / %94,0 |
| B. Bizim test karelerimizin "Kusursuz" denme oranı | %0,0 | %0,0 |
| B. Bizim test doğruluğumuz | %81,5 | %84,2 |

**nimbus200** (önden, renkli, 256×256; kareler baskı kaydına göre bölündü):

| Bölüm | Baskı sayısı | Kare havuzu | Seçilen kare |
| :--- | ---: | ---: | ---: |
| Kusursuz, eğitim | 29 | 2.407 | 300 |
| Kusursuz, test | 29 | 2.662 | 300 |
| İpliklenme, eğitim | 12 | 1.334 | 300 |
| İpliklenme, test | 13 | 1.464 | 300 |

|  | Nesne kırpma | Tam kare |
| :--- | ---: | ---: |
| Kamera kaynağını (biz / nimbus) ayırt etme doğruluğu | %97,1 | %98,4 |
| **A.** Kusursuz yalnızca nimbus'tan: nimbus **İpliklenme** karelerine "Kusursuz" deme oranı | **%99,0** | **%100,0** |
| **B.** nimbus İpliklenme de eğitimde, görülmemiş baskılarda: kusursuz / İpliklenme doğruluğu | %94,7 / %79,3 | %94,0 / %77,0 |
| B. Bizim test karelerimize "Kusursuz" deme oranı | %0,0 | %0,0 |
| B. Bizim test doğruluğumuz (nimbus eklenmeden) | %81,5 (%81,5) | %84,2 (%83,8) |
| **C.** Yalnızca nimbus ile eğitilen kusursuz–İpliklenme ayırıcısı: nimbus test doğruluğu | %87,0 | %87,0 |
| C. Aynı ayırıcı: **bizim** İpliklenme karelerimizi (71) yakalama oranı | **%69,0** | **%53,5** |
| C. Aynı ayırıcı: bizim diğer kusurlu karelerimize İpliklenme deme oranı | %1,3 | %0,0 |

**nimbus İpliklenme karelerini eğitime eklemek** (gün bazlı):

| Gün bazlı (8 gün) | Ana model | + nimbus İpliklenme (600 kare) |
| :--- | ---: | ---: |
| 5 sınıf macro-F1 [%95 GA] | 0,765 [0,574–0,822] | 0,777 [0,584–0,836] |
| 4 sınıf macro-F1 [%95 GA] | 0,910 [0,674–0,946] | 0,918 [0,679–0,951] |
| Doğruluk | %72,9 | %74,4 |
| İpliklenme duyarlılığı (recall) | %92,1 | %95,5 |
| Sınıf F1: Cracking / Layer_shifting / Off_platform / Stringing / Warping | 0,52 / 0,55 / 0,96 / 0,96 / 0,83 | 0,55 / 0,57 / 0,97 / 0,98 / 0,83 |

Eşleştirilmiş bootstrap farkı (+ nimbus − ana model; 2000 tekrar, oturumlar yeniden örneklenir): 5 sınıf +0,013 [+0,000, +0,041] (p = 0,044); 4 sınıf +0,008 [−0,004, +0,043] (p = 0,199).

**Yorum.**
- **Model "kusursuz"u değil kamerayı öğreniyor.** Kusursuz sınıfı yalnızca dış kameradan
  gelince, o kameranın bariz kusurlu karelerinin de tamamına yakınına "Kusursuz" deniyor (A:
  SKZ %100, nimbus %99). Kamera kaynağı %97–100 doğrulukla ayırt edilebildiği için bu kısa yol
  her zaman kullanılabilir durumda.
- **Aynı kameradan kusurlu kare de eklenince** (B) model o kameranın içinde ayrım yapabiliyor ve
  bizim beş sınıftaki başarımız bozulmuyor. Ama bizim kameramızdan tek bir kusursuz kare olmadığı
  için, Kusursuz sınıfının bizim fotoğraflarımızda çalışıp çalışmadığı **ölçülemiyor**.
- **Olumlu bulgu (C): "İpliklenme" kavramı kameralar arasında kısmen taşınıyor.** Bizim veriyi
  hiç görmeyen ayırıcı, İpliklenme karelerimizin %69'unu yakalıyor ve diğer kusurlarımıza
  neredeyse hiç İpliklenme demiyor. Kusursuz kavramında böyle bir aktarım yok.
- **nimbus İpliklenme karelerini eğitime eklemek** gün bazlı skoru 0,765'ten 0,777'ye çıkarıyor.
  Fark küçük ve aralığın alt ucu sıfırda (p = 0,044): "dış veri modeli bozmuyor, belki hafifçe
  güçlendiriyor" denebilir, kesin bir iyileşme olarak sunulamaz. Arayüzdeki ana model dış veriye
  bağımlı kalmasın diye bu ekleme olmadan eğitildi.

## 14. "Eğitim verisine benzemiyor" dedektörü

**Soru.** Model tanımadığı bir kameradan gelen görüntüde yanlış ama kendinden emin bir karar
vermek yerine susabilir mi?

Dedektör: DINOv2 özellik uzayında en yakın 10 eğitim karesine ortalama kosinüs uzaklığı; eşik,
bizim karelerin katlama dışı uzaklıklarının 95. yüzdeliği.

| Model | Bizim macro-F1 | Bizim kapsama / kabulde doğruluk | Bizim karelerde red | nimbus kusursuz → | nimbus İpliklenme → | SKZ kusursuz → | SKZ İpliklenme → |
| :--- | ---: | ---: | ---: | :--- | :--- | :--- | :--- |
| A: 5 sınıf (ana) | 0,765 | %80 / %78 | – | %44 İpliklenme, %34 emin değil, %22 başka kusur | %64 İpliklenme, %22 emin değil, %14 başka kusur | %47 başka kusur, %37 emin değil, %15 İpliklenme | %69 başka kusur, %25 emin değil, %7 İpliklenme |
| B: 6 sınıf (+ nimbus Kusursuz) | 0,775 | %78 / %81 | – | %93 Kusursuz, %4 emin değil, %3 İpliklenme | %78 İpliklenme, %12 emin değil, %10 Kusursuz | %43 Kusursuz, %37 emin değil, %13 İpliklenme, %6 başka kusur | %42 emin değil, %31 başka kusur, %17 İpliklenme, %9 Kusursuz |
| C: 5 sınıf + OOD | 0,765 | %76 / %79 | %5 | %88 reddedilir, %5 emin değil, %4 İpliklenme, %3 başka kusur | %85 reddedilir, %8 İpliklenme, %5 emin değil, %2 başka kusur | %100 reddedilir | %100 reddedilir |
| D: 6 sınıf + OOD | 0,775 | %74 / %81 | %5 | %77 Kusursuz, %19 reddedilir, %2 emin değil, %2 İpliklenme | %49 İpliklenme, %32 reddedilir, %10 emin değil, %9 Kusursuz | %100 reddedilir | %100 reddedilir |

Dedektör türü karşılaştırması:

| Dedektör | Bizim karelerde red | nimbus kusursuz (test kayıtları): AUROC / red | nimbus İpliklenme (test kayıtları): AUROC / red | SKZ kusursuz: AUROC / red | SKZ İpliklenme: AUROC / red |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Kosinüs kNN (k = 10) | %5 | 0,98 / %88 | 0,97 / %85 | 1,00 / %100 | 1,00 / %100 |
| Mahalanobis (PCA 64) | %5 | 0,81 / %15 | 0,77 / %11 | 0,91 / %33 | 0,90 / %21 |

**Yorum.**
- **Dedektörsüz 5 sınıflı model (A) yabancı görüntüde susmuyor:** dış kameraların kusursuz
  karelerinin büyük kısmına bir kusur adı veriyor.
- **Dedektör (C) dış kamerayı güvenle yakalıyor:** SKZ'nin tamamı, nimbus'un %85–88'i
  reddediliyor. Bedeli, tanım gereği bizim karelerin %5'inin de reddedilmesi.
- **Kusursuz sınıfı (B, D) bizim beş sınıfı bozmuyor** ve nimbus kusursuz karelerini tanıyor; ama
  SKZ gibi üçüncü bir kamerada kusurlu karelere de "Kusursuz" diyebiliyor ve 13. bölümdeki kısa
  yol nedeniyle bizim kurulumumuzda doğrulanamıyor. Bu model küçük sayısal farklara da duyarlı
  (özellik çıkarımındaki hassasiyet değişimi skoru 0,768 ↔ 0,775 oynatıyor). Bu yüzden arayüzde
  yalnızca **deneysel** olarak yer alıyor.
- **Dedektör türü dış verilere bakılarak seçildi** (kosinüs kNN, Mahalanobis'ten açıkça iyi:
  AUROC 0,97–1,00 ↔ 0,77–0,91); eşik ise yalnızca bizim veriden. Tablodaki dış veri red oranları
  bu seçim nedeniyle iyimser sayılmalıdır.

## 15. Baskı sırasında kullanım

**Soru.** Kareler ~30 saniyede bir gelirken karar ne zaman, ne kadar kararlı ve ne kadar doğru?

Her test baskısı gün bazlı katlama dışı olasılıklarla kare kare oynatıldı; her karede yalnızca
o ana kadarki kareler kullanıldı (eşik 0,70).

| Pencere | Son kararı doğru / emin değil / yanlış | Hiç doğru karar yok | İlk doğru karar (medyan) | Kesin ama yanlış karar | Emin değilim | Ort. karar değişimi |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 kare | 22 / 5 / 10 | 0 | 0,0 dk | %14 | %17 | 3,84 |
| 5 kare | 22 / 8 / 7 | 2 | 0,0 dk | %9 | %25 | 0,35 |
| 10 kare | 23 / 7 / 7 | 3 | 0,0 dk | %8 | %27 | 0,27 |

Sınıf bazında son karar (10 kare penceresi):

| Sınıf | Baskı | Son karar doğru | Son karar: emin değil | Son karar yanlış (verilen karar) | Hiç doğru karar yok | Kararlı doğru karar (medyan) |
| :--- | ---: | ---: | ---: | :--- | ---: | ---: |
| Cracking (Çatlama) | 7 | 1 / 7 | 1 | 5 (Layer_shifting ×5) | 3 | 0,0 dk |
| Layer_shifting (Katman kayması) | 5 | 2 / 5 | 2 | 1 (Cracking) | 0 | 23,5 dk |
| Off_platform (Platform dışı) | 2 | 2 / 2 | 0 | 0 | 0 | 3,2 dk |
| Stringing (İpliklenme) | 9 | 9 / 9 | 0 | 0 | 0 | 1,5 dk |
| Warping (Eğilme) | 14 | 9 / 14 | 4 | 1 (Cracking) | 0 | 0,0 dk |
| **Toplam** | **37** | **23 / 37** | **7** | **7** | **3** |  |

![Bir baskının olasılık eğrisi: tek kare ve 10 kare penceresi](rapor/sekiller/a14_ornek_baski.png)

*Şekil: Bir baskının olasılık eğrisi: tek kare ve 10 kare penceresi.*

**Yorum.**
- **Pencere kararı kararlı yapıyor:** baskı başına karar değişimi 3,8'den 0,3'e, kesin ama yanlış
  karar oranı %14'ten %8'e iniyor. Bedeli, daha fazla "emin değilim" (%17 → %27).
- **Sınıf bazında tablo dürüst resmi veriyor:** İpliklenme 9/9 ve Platform dışı 2/2 baskıda doğru;
  Eğilme 9/14 (yanlışların çoğu yanlış karar değil, kararsızlık). Çatlama 1/7: beş baskıya
  Katman kayması deniyor. İzleme aracı bugünkü haliyle "katman kusuru var" diyebilir, türünü
  güvenle söyleyemez.
- **Sınır:** veri setinde kusurun başladığı an etiketli değil; süreler baskının (kaydın) başından
  ölçülüyor, kusurun ortaya çıkışından değil. Olasılıklar gün bazlı katlama dışı tahminlerdir,
  yani her baskı modelin hiç görmediği bir günden geliyormuş gibi değerlendirilmiştir.

## 16. İnternetten toplanan görsellerle test

**Soru.** Tamamen farklı yazıcı, kamera ve ortamdan gelen fotoğraflarda sistem nasıl davranır?

|  | Görsel | Dedektör "benzemiyor" | 5 sınıf ham doğruluk (kusurlu görseller) | Dedektörün kabul ettiği kusurlu görseller | Bunlardan kesin karar (eşik 0,70) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Tümü | 195 | %93 | %54 (93 / 172) | 13 görsel, 13 doğru | 13 görsel, 13 doğru |
| Yazıcıda / tablada | 120 | %92 | %56 (62 / 110) | 9 görsel, 9 doğru | 9 görsel, 9 doğru |
| Masada / elde | 75 | %95 | %50 (31 / 62) | 4 görsel, 4 doğru | 4 görsel, 4 doğru |

Dedektör eşiği 0,340 (14. bölümdeki hesap). Eşik yalnızca eğitim + doğrulama kareleriyle hesaplansaydı (0,435): "benzemiyor" oranı %69, dedektörün kabul ettiği kusurlu görsel 59, bunların 44 tanesi doğru.

| Etiket | Görsel | 5 sınıf ham tahmin doğru | En sık karışan (5 sınıf) | Dedektör "benzemiyor" | Deneysel 6 sınıflı model "Kusursuz" dedi |
| :--- | ---: | ---: | :--- | ---: | ---: |
| Çatlama | 31 | 15 / 31 | İpliklenme (6) | 31 / 31 | 15 / 31 |
| Katman kayması | 24 | 10 / 24 | Çatlama (7) | 24 / 24 | 19 / 24 |
| Platform dışı | 42 | 27 / 42 | İpliklenme (12) | 35 / 42 | 13 / 42 |
| İpliklenme | 39 | 32 / 39 | Eğilme (4) | 33 / 39 | 10 / 39 |
| Eğilme | 36 | 9 / 36 | Çatlama (15) | 36 / 36 | 20 / 36 |
| Kusursuz | 23 | – (sınıf modelde yok) | İpliklenme (9) | 23 / 23 | 15 / 23 |
| **Kusurlu görseller toplamı** | 172 | 93 / 172 (%54) |  |  | **77 / 172 (%45)** |

**Yorum.**
- **Sistem yabancı görüntüde büyük ölçüde susuyor:** internet görsellerinin %93'ü "eğitim
  verisine benzemiyor" olarak işaretleniyor. Kabul ettiği 13 kusurlu görselin 13'ü doğru; yani
  karar verdiğinde güvenilir, ama çok az görselde karar veriyor.
- **Dedektör kapatılsa** ham doğruluk %54 (şans %20). İpliklenme (32/39) ve Platform dışı (27/42)
  başka yazıcı ve kameralara taşınıyor; Eğilme (9/36) ve Katman kayması (10/24) taşınmıyor ve
  çoğunlukla Çatlama'ya gidiyor.
- **Deneysel Kusursuz modeli burada zararlı:** kusurlu görsellerin %45'ine "Kusursuz" diyor;
  yabancı görüntüyü Kusursuz sınıfına itiyor (13. bölümdeki kamera kısa yolunun sonucu).
- Görseller arama motorlarından toplandı, etiketler elle verildi ve 195 görsel tek tek gözden
  geçirildi; yine de bu küçük ve seçilmiş bir örneklemdir, sayılar yön gösterir.

## 17. Son model ve arayüz

Arayüz ve canlı izleme tek bir tahmin yolunu kullanır (`fdm/tahmin.py`): fotoğraf → nesne kutusu → nesne kırpması → dondurulmuş DINOv2 özelliği → ölçekleyici + lojistik regresyon; yanında "eğitim verisine benzemiyor" dedektörü. Modeller ana bölmenin **eğitim + doğrulama** kareleriyle eğitildi; **ana test kümesi (10 baskı, 297 kare) eğitimde, sentetik kaynaklarda ve dedektörde yoktur**. Hiperparametreler gün bazlı değerlendirmedeki ana modelle aynıdır; burada seçim yapılmadı.

|  | Ana model (5 sınıf) | Kusursuz modeli (6 sınıf, deneysel) |
| :--- | ---: | ---: |
| Dosya | `ciktilar/agirliklar/ana_model.joblib` | `ciktilar/agirliklar/kusursuz_model.joblib` |
| Eğitim örneği | 1.883 | 2.483 |
| – gerçek kare (eğitim + doğrulama) | 1.598 | 1.598 |
| – sentetik katman kayması | 285 | 285 |
| – dış kare (nimbus kusursuz + İpliklenme) | – | 600 |
| Ana test kümesi: macro-F1 (5 sınıf) | 0,919 | 0,924 |
| Ana test kümesi: doğruluk | %92,3 | %92,6 |
| Eşik 0,70: karar verilen kare / bunlarda doğruluk | %88,6 / %97,7 | %86,2 / %97,7 |
| Dedektör eşiği (kosinüs uzaklığı) | 0,340 | 0,338 |
| Dedektörün test karelerinde red oranı | %7,4 | %7,7 |
| Test karelerine "Kusursuz" deme oranı | – | %0,0 |

Sınıf bazında F1 (ana model, test kümesi): Çatlama 0,88, Katman kayması 0,80, Platform dışı 0,95, İpliklenme 1,00, Eğilme 0,96.

Dedektör: DINOv2 özellik uzayında en yakın 10 eğitim karesine ortalama kosinüs uzaklığı; referans kümesinde test kareleri yoktur. Eşik 14. bölümdekiyle aynı hesaptır: bizim tüm karelerin gün bazlı katlama dışı uzaklıklarının 95. yüzdeliği. Bu hesaba test karelerinin özellikleri de girer (etiketleri değil), dış veriler girmez; bu yüzden test karelerindeki red oranı bağımsız bir ölçüm sayılmamalıdır. Yalnızca eğitim + doğrulama kareleriyle aynı hesap 0,435 verir (daha gevşek bir dedektör; 16. bölümde iki eşikle de sayım var). Test kümesi tek bir bölmedir (az sayıda baskı); başlık metriği bu değil, gün bazlı değerlendirmedir.

**Yorum.** Ana test kümesindeki 0,92'lik skor başlık sonucu **değildir**: bu test kümesindeki
baskılar, eğitimde bulunan günlerde çekilmiştir (oturum bazlı bölme). Modelin hiç görmediği bir
çekim gününde beklenen başarı, gün bazlı değerlendirmedeki 0,765'tir (10 kare oylamayla 0,827).
Arayüzdeki "test örnekleri" bu yüzden gerçek kullanıma göre kolay örneklerdir; arayüz bunu
kullanıcıya açıkça söyler.

Arayüz (`streamlit run arayuz/uygulama.py`) projeyi yapıldığı sırayla anlatır: veri seti, ilk
testler (A02–A04), sorunların tek tek çözümü (A05–A11), elde edilen sonuç, dış verilerle test ve
kullanım alanları. Ayrıca iki araç sayfası vardır: tek görüntü tahmini (nesne kutusu, olasılıklar,
"emin değilim", "benzemiyor") ve baskı izleme (kare kare oynatma, pencere kararı, uyarı anı).
Canlı kullanım için `python araclar/canli_izleme.py --klasor <kamera klasörü>` aynı tahmin yolunu
kullanır.

## 18. Tartışma ve sınırlamalar

**Ne öğrendik?**
- **Değerlendirme düzeni, model seçiminden daha belirleyici.** Aynı model ailesi bölmeye göre
  1,00 ile 0,45 arasında skor alıyor. Sık örneklenmiş baskı karelerinde rastgele bölme kullanan
  sonuçlar, yeni bir baskıdaki başarıyı göstermez.
- **Az sayıda bağımsız baskıyla, hazır temsil ince ayardan iyi sonuç verdi.** Ancak kazancın
  kaynağı tek değil: tam karede DINOv2 ile ESA 5 sınıfta eşit (0,572 ↔ 0,578). Nesne kırpma tek
  başına ESA'ya göre 5 sınıfta anlamlı bir fark vermiyor (p = 0,122), 4 sınıfta veriyor. 5 sınıftaki
  anlamlı fark, sentetik kaymayla birlikte ortaya çıkıyor.

**Sınırlamalar.**
- **Küçük etkin örneklem.** 40 oturum, 8 gün; Layer_shifting yalnızca 2 günde (5 oturum),
  Off_platform 2 günde (3 oturum) var. Güven aralıkları bu yüzden yaklaşık 0,25 genişliğinde.
- **Gün ile sınıf iç içe.** Bazı günlerde tek bir sınıf çekilmiş. Gün bazlı değerlendirme bu kısa
  yolu azaltır ama tamamen kaldırmaz.
- **Tek yazıcı, tek kamera.** Başka kurulumlarda başarı ölçülen düzeyde değil; internet
  görsellerinde dedektörsüz doğruluk %54.
- **Kusursuz baskı verisi yok.** Sistem "kusur var mı?" sorusunu yanıtlamaz, yalnızca kusurun
  türünü seçer. Deneysel Kusursuz sınıfı kendi kameramızda doğrulanamadı.
- **Seçim iyimserliği.** Bu çalışma, aynı veriyle yapılmış önceki bir çalışmanın adımlarını yeni
  kodla yineliyor. Ana ayarlar (C, sentetik kayma reçetesi, 0,70 eşiği, 10 kare) o çalışmadan
  biliniyordu; dolayısıyla test günlerinden tümüyle bağımsız seçilmiş sayılmazlar.
  Çok sayıda karşılaştırma için p değerlerine düzeltme uygulanmadı.
- **Tohum sayısı.** Gün bazlı ESA'lar iki tohumla, oturum bazlı olanlar tek tohumla çalıştırıldı.

**Sonraki adım.** En çok kazandıracak şey yeni model değil, yeni veri: farklı günlerde ve farklı
parçalarla çekilmiş Layer_shifting ve Cracking baskıları ile aynı kameradan kusursuz baskılar.

## Ek: Yeniden üretim

```bash
# kurulum (CUDA'lı PyTorch için kısa yollu bir sanal ortam önerilir)
pip install -r requirements.txt

# tüm aşamalar sırayla (fdm_v2/ klasöründen)
python calistir.py --hepsi
python calistir.py --asama 8        # tek aşama
python calistir.py --durum          # hangi aşama ne zaman çalıştı

python -m rapor.uret                # RAPOR.md
streamlit run arayuz/uygulama.py    # arayüz
```

Aşama süreleri (bu çalıştırmada):

| Aşama | Süre | Çalıştırma |
|---|---|---|
| a01_veri_denetimi | 0,8 dk | 2026-12-14T20:59:47 |
| a02_sizinti | 10,0 dk | 2026-12-14T22:21:27 |
| a03_temel_esa | 28,7 dk | 2026-12-14T22:50:21 |
| a04_model_cozunurluk | 29,0 dk | 2026-12-14T23:19:33 |
| a05_kisa_yol | 1,0 dk | 2026-12-14T23:20:44 |
| a06_giris_daraltma | 149,8 dk | 2026-12-15T01:50:40 |
| a07_gun_bazli_esa | 100,7 dk | 2026-12-15T10:10:25 |
| a08_dinov2 | 0,1 dk | 2026-12-15T10:10:51 |
| a09_sentetik_kayma | 0,8 dk | 2026-12-15T10:11:52 |
| a10_klasik_modeller | 19,9 dk | 2026-12-14T22:19:34 |
| a11_karar_guvenilirligi | 0,2 dk | 2026-12-14T21:57:43 |
| a12_dis_veri | 2,9 dk | 2026-12-14T22:35:40 |
| a13_ood | 3,2 dk | 2026-12-14T22:39:04 |
| a14_canli_simulasyon | 0,2 dk | 2026-12-14T21:58:09 |
| a15_web_testi | 0,0 dk | 2026-12-14T22:49:24 |
| a16_son_model | 0,3 dk | 2026-12-14T22:43:27 |

Süreler son çalıştırmaya aittir; önbellekteki özellikler ve bitmiş katlamalar yeniden
hesaplanmaz. a07 yarıda kesilip sürdürüldü (48 eğitimin 17'si önceki koşudan), a08 ve a09 da
önbellekten yenilendi; sıfırdan çalıştırma bu aşamalarda daha uzun sürer.
