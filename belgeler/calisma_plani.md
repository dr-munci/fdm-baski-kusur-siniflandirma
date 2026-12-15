# Çalışma planı

Rapor planındaki (`rapor_plani.md`) her bölüm bir aşamaya bağlıdır. Aşamalar sırayla çalışır;
her biri bir öncekinin bulgusundan doğan soruyu yanıtlar.

## Klasör yapısı

```
fdm_v2/
├── README.md               kısa: kurulum ve çalıştırma
├── RAPOR.md                üretilen rapor (rapor/uret.py)
├── requirements.txt
├── calistir.py             aşamaları sırayla çalıştırır (--asama N, --hepsi, --durum, --hizli)
├── belgeler/               rapor planı, çalışma planı
├── fdm/                    çekirdek paket (aşamalar ve arayüz yalnızca bunu kullanır)
│   ├── ayarlar.py          yollar, sınıflar, sabit hiperparametreler
│   ├── veri.py             denetim, oturum ve gün gruplama, bölmeler, katlamalar
│   ├── onisleme.py         parça bandı kırpma, kafa maskesi, görüntü önbelleği
│   ├── nesne.py            baskı nesnesi maskesi (renk + SAM), nesne kutusu ve kırpması
│   ├── modeller.py         basit CNN ve ImageNet ağırlıklı ESA'lar
│   ├── egitim.py           iki aşamalı eğitim, erken durdurma, DANN
│   ├── degerlendirme.py    metrikler, 4 sınıf eşlemesi, oturum oyu, bootstrap GA
│   ├── ozellik.py          dondurulmuş DINOv2 özellik çıkarımı (diskte önbellekli)
│   ├── sentetik.py         sentetik katman kayması
│   ├── dogrusal.py         doğrusal sınıflandırıcı, gün bazlı katlama dışı tahminler
│   ├── ood.py              dağılım dışı dedektörleri
│   ├── gradcam.py          Grad-CAM
│   ├── tahmin.py           son modelle tek görüntü / kare dizisi tahmini (arayüz + canlı izleme)
│   └── cizim.py            ortak şekil stili
├── asamalar/               a01 … a16: her biri rapordaki bir bölümün deneyi
├── rapor/                  sablon.md, yorumlar/, sekiller/, uret.py
├── arayuz/                 Streamlit arayüzü
├── araclar/                canlı izleme, web görseli indirme
└── ciktilar/               sonuclar/*.json (git'te), önbellekler, ağırlıklar, özellikler (git'te değil)
```

## Aşamalar

| Aşama | Ad | İçerik | Tahmini süre (RTX 4060) |
|---|---|---|---|
| A01 | veri_denetimi | Dosya sayımı, bozuk/çift dosya, zaman damgası, oturum ve gün gruplama; oturum bölmesi ve katlamalar kaydedilir | 2 dk |
| A02 | sizinti | Rastgele kare bölmesiyle basit CNN ve MobileNetV2; komşu kare analizi | 15 dk |
| A03 | temel_esa | Oturum bölmesinde basit CNN, MobileNetV2, EfficientNet-B0: test + 3 katlamalı ÇD | 45 dk |
| A04 | model_cozunurluk | ResNet50, ConvNeXt-Tiny (224), EfficientNet-B0 (384): oturum ÇD | 60 dk |
| A05 | kisa_yol | Görülmüş/yeni gün doğruluğu, gri ton testi, Grad-CAM (A03 modelleri) | 5 dk |
| A06 | giris_daraltma | Parça bandı, + kafa maskesi, + nesne maskesi: EfficientNet-B0 oturum ÇD, Grad-CAM | 60 dk |
| A07 | gun_bazli_esa | Gün bazlı 8 katlama: EfficientNet-B0 tam kare (2 tohum), DANN (2 tohum), nesne (2 tohum) | 3 sa |
| A08 | dinov2 | Dondurulmuş DINOv2-base + lojistik regresyon: tam kare, nesne kırpma; gün bazlı | 10 dk |
| A09 | sentetik_kayma | Sentetik katman kayması: ana ayar + varyantlar + DINOv2-large; gün × sınıf düzeni | 20 dk |
| A10 | klasik_modeller | 8 klasik YSA + 6 YSA dışı yöntem, özellik ve ham piksel girdisiyle; gün bazlı | 20 dk |
| A11 | karar_guvenilirligi | "Emin değilim" eşiği, ardışık kare oylaması | 1 dk |
| A12 | dis_veri | SKZ ve nimbus200: kamera kısa yolu, Kusursuz sınıfı, İpliklenme aktarımı ve eklemesi | 10 dk |
| A13 | ood | 5/6 sınıf × dedektörlü/dedektörsüz dört model; kNN ↔ Mahalanobis | 5 dk |
| A14 | canli_simulasyon | Katlama dışı olasılıklarla baskıların kare kare oynatılması | 1 dk |
| A15 | web_testi | Etiketlenmiş internet görselleriyle test | 5 dk |
| A16 | son_model | Arayüz modeli (ana test kümesi hariç) + OOD dedektörü + deneysel Kusursuz modeli | 2 dk |

## Aşama sözleşmesi

- `python -m asamalar.aNN_ad` (çalışma klasörü `fdm_v2/`). `--hizli` çok küçük bir alt kümeyle
  duman testi yapar ve sonucu `ciktilar/hizli/` altına yazar; gerçek sonuçlara dokunmaz.
- Çıktı: `ciktilar/sonuclar/aNN_ad.json` — `{"asama", "tarih", "sure_sn", "ayar", "sonuc", "rapor"}`.
  `rapor` sözlüğü şablonun kullandığı hazır Markdown tabloları ve sayıları içerir.
- Şekiller: `rapor/sekiller/aNN_*.png`.
- Pahalı ara ürünler (önbellek, ağırlık, özellik, katlama sonucu) diskte saklanır; aşama yeniden
  çalıştırılınca var olan atlanır, `--yeniden` ile silinip baştan üretilir.
- Rastgelelik: her şey `ayarlar.TOHUM` üzerinden; aynı komut aynı sonucu verir.

## Yürütme sırası

1. Rapor planı ve bu belge (bitti).
2. Çekirdek paket `fdm/` ve A01.
3. Aşama betikleri (ESA hattı, DINOv2 hattı, dış veri hattı) — duman testleriyle.
4. Arayüz (çekirdeğe ve sonuç dosyalarına dayanır).
5. Tüm aşamalar gerçek veriyle sırayla çalıştırılır.
6. Yorumlar yazılır, rapor üretilir, arayüz uçtan uca denenir.

## Eski projeye göre bilinçli farklar

- Değerlendirme kuralları baştan sabit; gün bazlı metrik tüm ESA yapılandırmalarında 2 tohumla.
- ADALINE öğrenme oranı test günlerine bakılarak değil, eğitim günleri içinden seçilir.
- Rapordaki her sayı bir sonuç dosyasından gelir; elle yazılan tablo yoktur.
- ResNet50 384 px ve MobileNetV2'nin maske varyantları kapsam dışı bırakıldı (önceki turda bilgi
  katmadılar); rapor bunu belirtir.
