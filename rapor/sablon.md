# FDM 3D Baskı Kusurlarının Görüntüden Sınıflandırılması

*Yapay Sinir Ağları dersi projesi — rapor. Bu dosya `python -m rapor.uret` ile
`rapor/sablon.md` şablonundan ve `ciktilar/sonuclar/` altındaki sonuç dosyalarından üretilir;
tablolardaki hiçbir sayı elle yazılmamıştır. Üretim: {{meta:tarih}}.*

## 1. Özet

{{yorum:ozet}}

**Başlık tablosu — gün bazlı değerlendirme** (bir çekim günü tamamen dışarıda; 8 günün katlama
dışı tahminleri birleşik). Şans düzeyi: 5 sınıfta %20, 4 sınıfta %25.

{{ozet:baslik_tablosu}}

## 2. Veri seti

Kaggle *FDM 3D Printing Defect Dataset*: bir FDM yazıcının yanına sabitlenmiş kamerayla baskı
sırasında çekilmiş 3072×2048 piksellik fotoğraflar, beş kusur sınıfı. Toplam **{{a01:toplam_kare}}**
kullanılabilir kare, **{{a01:toplam_oturum}}** baskı oturumu, **{{a01:toplam_gun}}** çekim günü.

{{a01:sinif_tablosu}}

{{sekil:a01_ornek_kareler.png|Her sınıftan bir örnek kare}}

Dosya adları çekim anını taşır (`Image_20231128195336980.jpg`). Karelerin
**{{a01:komsu_60sn_yuzde}}** kadarı aynı sınıftaki bir önceki kareden en fazla 60 saniye sonra
çekilmiştir: veri, az sayıda baskının sık örneklenmiş kare dizilerinden oluşur. Aynı sınıfta
aralarında 10 dakikadan uzun boşluk olan kareler ayrı *oturum* sayılmıştır.

Sınıfların çekim günlerine dağılımı (kare sayısı):

{{a01:gun_sinif_tablosu}}

{{sekil:a01_gun_sinif.png|Gün × sınıf dağılımı}}

{{yorum:a01}}

## 3. Veri sızıntısı: rastgele bölme neden işe yaramaz?

**Soru.** Kareler rastgele %70/%15/%15 bölünürse ne ölçmüş oluruz?

{{a02:tablo}}

{{a02:sizinti_tablosu}}

{{a02:sizinti_metni}}

{{sekil:a02_komsu_kareler.png|Rastgele bölmede eğitim ve test kümesine düşen komşu kareler}}

{{yorum:a02}}

Bundan sonraki tüm deneylerde bir oturumun kareleri tek bir kümede kalır. Oturum bazlı bölme:

{{a01:bolme_tablosu}}

## 4. Temel ESA modelleri (oturum bazlı bölme)

**Soru.** Sıfırdan eğitilen basit bir CNN ile ImageNet ağırlıklı transfer öğrenme modelleri
(MobileNetV2, EfficientNet-B0), modelin görmediği baskılarda ne kadar başarılı?

Eğitim: iki aşama (önce yalnızca sınıflandırıcı baş, sonra ince ayar), sınıf ağırlıklı çapraz
entropi + etiket yumuşatma, erken durdurma; veri artırma olarak hafif afin dönüşüm, renk
titremesi, bulanıklık ve rastgele silme. Tek test kümesi az oturum içerdiğinden oturum bazlı
3 katlamalı çapraz doğrulama (ÇD) da verilir.

{{a03:test_cd_tablosu}}

Sınıf bazlı F1:

{{a03:sinif_f1_tablosu}}

{{sekil:a03_karisiklik.png|Oturum bölmesi test kümesinde karışıklık matrisleri}}

{{sekil:a03_egitim_egrileri.png|Eğitim ve doğrulama eğrileri}}

{{yorum:a03}}

## 5. Daha büyük model, daha yüksek çözünürlük

**Soru.** Darboğaz model kapasitesi ya da giriş çözünürlüğü mü?

{{a04:tablo}}

{{yorum:a04}}

## 6. Kısa yol analizi: model neye bakıyor?

**Soru.** Oturum bazlı bölmedeki başarının ne kadarı kusurun kendisinden, ne kadarı çekim
düzeninden (gün, ışık, kadraj, filament rengi) geliyor?

**Gün etkisi.** ÇD'de her test karesi için, aynı sınıftan aynı gün çekilmiş bir oturumun
eğitimde bulunup bulunmadığına bakıldı (EfficientNet-B0):

{{a05:gun_tablosu}}

**Renk testi.** Test görüntüleri gri tonlamaya çevrildiğinde:

{{a05:gri_ton_tablosu}}

**Grad-CAM.**

{{sekil:a05_gradcam.png|Tam kare EfficientNet-B0: Grad-CAM örnekleri}}

{{a05:ust_bant_dikkat_metni}}

{{yorum:a05}}

## 7. Girişi daraltmak: parça bandı, kafa maskesi, nesne maskesi

**Soru.** Modelin bakabileceği alanı kusurun bulunduğu bölgeye daraltmak kısa yolu keser mi;
skoru nasıl etkiler?

- **Parça bandı:** karenin dikey %30–90 bandı, 224×560 giriş.
- **+ Kafa maskesi:** banttaki baskı kafası otomatik bulunup nötr griyle örtülür.
- **+ Nesne maskesi:** yalnızca baskı nesnesi (parça ve iplikler) bırakılır; renkli filament
  doygunluk eşiğiyle, gri filament SAM (Segment Anything) ile ayrılır.

{{sekil:a06_onisleme_ornekleri.png|Aynı karenin dört ön işlemesi}}

{{a06:tablo}}

Yeni günde sınıf bazında doğru tahmin:

{{a06:yeni_gun_sinif_tablosu}}

{{a06:nesne_maskesi_metni}}

{{sekil:a06_gradcam.png|Ön işlemeye göre Grad-CAM}}

{{yorum:a06}}

## 8. Gün bazlı değerlendirme (ESA)

**Soru.** Model bir çekim gününü hiç görmediğinde ne olur? Kısa yolu girişte (nesne maskesi)
ya da eğitimde (sınıf koşullu gün-çekişmeli eğitim, DANN) bastırmak sonucu değiştirir mi?

Bu aşamadan itibaren başlık metriği budur: 8 günün her biri sırayla teste ayrılır, tahminler
birleştirilir; güven aralıkları oturumlar yeniden örneklenerek hesaplanır.

{{a07:tablo}}

Tam kareye göre eşleştirilmiş bootstrap farkları:

{{a07:eslestirilmis}}

{{yorum:a07}}

## 9. Dondurulmuş DINOv2 + doğrusal sınıflandırıcı

**Soru.** ~40 bağımsız oturumla bir ağı ince ayarlamak yerine, öz-denetimli eğitilmiş genel
bir temsili dondurup üstüne yalnızca doğrusal bir sınıflandırıcı eğitmek daha iyi genelleşir mi?
Nesneye tam çözünürlükte yakınlaşmak ince kusurları görünür kılar mı?

- Özellik: DINOv2-base, [CLS ; yama ortalaması], 1536 boyut.
- Sınıflandırıcı: standartlaştırma + lojistik regresyon (C = 0,1, önceden sabit).
- **Tam kare:** tüm fotoğraf 224×336. **Nesne kırpma:** nesne maskesinin sınır kutusu orijinal
  3072×2048 fotoğraftan kesilir, 336×336.

{{a08:tablo}}

Eşleştirilmiş bootstrap (aynı oturum örneklemlerinde fark):

{{a08:eslestirilmis}}

{{yorum:a08}}

## 10. Sentetik katman kayması ve Cracking ↔ Layer_shifting karışıklığı

**Soru.** Layer_shifting neden bulunamıyor? Eğitim günlerindeki nesne kırpmalarının üst kısmını
yatayda kaydırarak üretilen yapay örnekler yardımcı olur mu?

{{sekil:a09_sentetik_ornek.png|Kaynak nesne kırpması ve sentetik katman kayması}}

Varyantlar (gün bazlı, 8 katlama):

{{a09:varyant_tablosu}}

Eşleştirilmiş bootstrap:

{{a09:eslestirilmis}}

{{sekil:a09_karisiklik.png|Ana ayarın gün bazlı karışıklık matrisi}}

Cracking ve Layer_shifting karelerinin çekim günlerine dağılımı:

{{a09:gun_duzeni_tablosu}}

{{yorum:a09}}

## 11. Klasik YSA modelleri ve YSA dışı yöntemler

**Soru.** Derste işlenen klasik ağlar bu görevde ne verir; belirleyici olan sınıflandırıcı mı,
girdi mi?

İki girdi: (a) ana modelin girdisi olan 1536 boyutlu DINOv2 özelliği, (b) aynı nesne
kırpmasının 32×32 gri ton ham pikselleri. Ölçekleme ve PCA her katlamada yalnızca eğitim
günlerinde öğrenilir. LVQ1, Kohonen SOM, RBF ağı, PNN, Hopfield ve ADALINE elle yazılmıştır.
Seçim gerektiren hiperparametreler (ör. ADALINE öğrenme oranı) eğitim günleri içinden ayrılan
bir doğrulama günüyle seçilir.

{{a10:tablo}}

Ham piksel girdisiyle:

{{a10:piksel_tablosu}}

{{a10:adaline_notu}}

{{yorum:a10}}

## 12. Karar güvenilirliği: "emin değilim" ve ardışık kare oylaması

**Soru.** Model ne zaman susmalı; aynı baskının ardışık kareleri birlikte kullanılırsa ne
kazanılır?

**"Emin değilim" eşiği** — en yüksek olasılık eşiğin altındaysa karar verilmez (ana modelin
gün bazlı katlama dışı olasılıkları):

{{a11:esik_tablosu}}

{{sekil:a11_kapsama.png|Kapsama – doğruluk eğrisi}}

**Ardışık kare oylaması** — aynı baskının son *k* karesinin olasılıkları ortalanır (yalnızca
geçmiş kareler; gerçek zamanlı kullanıma uygun):

{{a11:pencere_tablosu}}

{{yorum:a11}}

## 13. Dış veri ve Kusursuz sınıfı

**Soru.** Veri setinde kusursuz baskı yok. Başka kameralardan alınan kusursuz karelerle bir
"Kusursuz" sınıfı kurulabilir mi?

**SKZ Nozzle_Cam** (gri tonlamalı, üstten çekim; 150 iyi + 150 Stringing karesi):

{{a12:skz_tablosu}}

**nimbus200** (önden, renkli, 256×256; kareler baskı kaydına göre bölündü):

{{a12:nimbus_secim_tablosu}}

{{a12:nimbus_tablosu}}

**nimbus İpliklenme karelerini eğitime eklemek** (gün bazlı):

{{a12:nimbus_ekleme_tablosu}}

{{yorum:a12}}

## 14. "Eğitim verisine benzemiyor" dedektörü

**Soru.** Model tanımadığı bir kameradan gelen görüntüde yanlış ama kendinden emin bir karar
vermek yerine susabilir mi?

Dedektör: DINOv2 özellik uzayında en yakın 10 eğitim karesine ortalama kosinüs uzaklığı; eşik,
bizim karelerin katlama dışı uzaklıklarının 95. yüzdeliği.

{{a13:tablo}}

Dedektör türü karşılaştırması:

{{a13:dedektor_karsilastirma}}

{{yorum:a13}}

## 15. Baskı sırasında kullanım

**Soru.** Kareler ~30 saniyede bir gelirken karar ne zaman, ne kadar kararlı ve ne kadar doğru?

Her test baskısı gün bazlı katlama dışı olasılıklarla kare kare oynatıldı; her karede yalnızca
o ana kadarki kareler kullanıldı (eşik 0,70).

{{a14:tablo}}

Sınıf bazında son karar (10 kare penceresi):

{{a14:sinif_tablosu}}

{{sekil:a14_ornek_baski.png|Bir baskının olasılık eğrisi: tek kare ve 10 kare penceresi}}

{{yorum:a14}}

## 16. İnternetten toplanan görsellerle test

**Soru.** Tamamen farklı yazıcı, kamera ve ortamdan gelen fotoğraflarda sistem nasıl davranır?

{{a15:tablo}}

{{a15:sinif_tablosu}}

{{yorum:a15}}

## 17. Son model ve arayüz

{{a16:ozet}}

{{yorum:a16}}

## 18. Tartışma ve sınırlamalar

{{yorum:tartisma}}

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

{{meta:sure_tablosu}}

Süreler son çalıştırmaya aittir; önbellekteki özellikler ve bitmiş katlamalar yeniden
hesaplanmaz. a07 yarıda kesilip sürdürüldü (48 eğitimin 17'si önceki koşudan), a08 ve a09 da
önbellekten yenilendi; sıfırdan çalıştırma bu aşamalarda daha uzun sürer.
