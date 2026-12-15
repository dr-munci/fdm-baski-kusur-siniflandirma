# FDM 3D Baskı Kusur Sınıflandırma — v2

FDM 3D baskı fotoğraflarından beş kusur türünü (Cracking, Layer_shifting, Off_platform,
Stringing, Warping) tanıyan ve baskıyı kare kare izleyebilen bir sistem. Yapay Sinir Ağları
dersi projesi.

Bu klasör, projenin **baştan, planlı** kurulmuş halidir: önce rapor planı yazıldı
([belgeler/rapor_plani.md](belgeler/rapor_plani.md)), her rapor bölümü bir aşamaya bağlandı
([belgeler/calisma_plani.md](belgeler/calisma_plani.md)), aşamalar sırayla çalıştırıldı ve rapor
sonuç dosyalarından otomatik üretildi.

- **Rapor:** [RAPOR.md](RAPOR.md)
- **Arayüz:** `baslat.bat` dosyasına çift tıkla (Windows) ya da `streamlit run arayuz/uygulama.py`.
  Masaüstü kısayolu için `baslat.bat`'a sağ tıkla → Gönder → Masaüstü (kısayol oluştur).
  `baslat.bat` Python ortamını sırayla `FDM_VENV`, `C:\venvs\fdm`, `%USERPROFILE%\venvs\ysa` ve
  `.venv` içinde arar.

## Kurulum

```bash
pip install -r requirements.txt
```

NVIDIA GPU için CUDA'lı PyTorch önerilir. Windows'ta Microsoft Store Python'unun uzun paket yolu
CUDA'lı torch kurulumunu bozabilir; kısa yollu bir sanal ortam kullanın
(`python -m venv C:/Users/<kullanıcı>/venvs/ysa`). Konsolda Türkçe karakter hatası için
`set PYTHONUTF8=1`.

Eğitilmiş modeller depodadır (`ciktilar/agirliklar/*.joblib`): veri seti indirmeden arayüz açılır,
sonuçlar incelenir ve kendi fotoğrafınızla tahmin yapılır. İlk tahminde DINOv2 ve SAM ağırlıkları
Hugging Face'ten iner (internet gerekir). Modeller scikit-learn 1.9.1 ile kaydedildi; farklı bir
sürüm yükleme uyarısı ya da hatası verirse bu sürümü kurun.

Deneyleri yeniden çalıştırmak ve veri setinin karelerini görmek için veri gerekir (depoda yok):

- Kaggle *FDM 3D Printing Defect Dataset* → proje klasörünün **yanına**:
  `../FDM-3D-Printing-Defect-Dataset/data/<Sınıf>/*.jpg`
- Dış veriler (yalnızca A12, A13, A15 için): `nimbus`, `skz_nozzle`, `web_test` klasörlerinin
  bulunduğu yeri `FDM_DIS_VERI` ortam değişkeniyle verin.

## Çalıştırma

Tüm komutlar bu README'nin bulunduğu klasörden çalıştırılır.

```bash
python calistir.py --durum          # hangi aşamanın sonucu var
python calistir.py --hepsi --devam  # eksik aşamaları sırayla çalıştır
python calistir.py --asama 8        # tek aşama (8-11 gibi aralık da olur)
python calistir.py --hepsi --hizli  # duman testi; sonuçlar ciktilar/hizli/ altına

python -m rapor.uret                # RAPOR.md'yi yeniden üret
streamlit run arayuz/uygulama.py    # arayüz

python araclar/canli_izleme.py --demo Warping_11      # canlı izleme demosu
python araclar/canli_izleme.py --klasor <klasör>      # gerçek kamera klasörü
```

## Aşamalar

| | Aşama | Rapor bölümü |
|---|---|---|
| A01 | veri denetimi, oturum ve gün gruplama, bölmeler | 2 |
| A02 | rastgele bölme ve veri sızıntısı | 3 |
| A03 | temel ESA modelleri (oturum bölmesi, ÇD) | 4 |
| A04 | model ve çözünürlük | 5 |
| A05 | kısa yol analizi (gün, renk, Grad-CAM) | 6 |
| A06 | girişi daraltma (bant, kafa maskesi, nesne maskesi) | 7 |
| A07 | gün bazlı değerlendirme, ESA (DANN, nesne) | 8 |
| A08 | dondurulmuş DINOv2 + doğrusal sınıflandırıcı | 9 |
| A09 | sentetik katman kayması | 10 |
| A10 | klasik YSA modelleri ve YSA dışı yöntemler | 11 |
| A11 | "emin değilim" eşiği, ardışık kare oylaması | 12 |
| A12 | dış veri ve Kusursuz sınıfı (SKZ, nimbus200) | 13 |
| A13 | dağılım dışı dedektörü | 14 |
| A14 | baskı sırasında kullanım simülasyonu | 15 |
| A15 | internet görselleriyle test | 16 |
| A16 | son model (arayüz ve canlı izleme için) | 17 |

## Klasör yapısı

```
fdm_v2/
├── RAPOR.md            üretilen rapor
├── calistir.py         aşama çalıştırıcı
├── belgeler/           rapor planı, çalışma planı
├── fdm/                çekirdek paket (veri, ön işleme, modeller, eğitim, değerlendirme,
│                       DINOv2 özellikleri, sentetik kayma, OOD, tahmin)
├── asamalar/           a01 … a16: her biri rapordaki bir bölümün deneyi
├── rapor/              sablon.md, yorumlar/, sekiller/, uret.py
├── arayuz/             Streamlit arayüzü
├── araclar/            canlı izleme, web görseli indirme
├── veri_ek/            web görseli etiketleri
└── ciktilar/           sonuclar/, bolmeler/ ve son modeller git'te; önbellek ve özellikler değil
```

Her aşama `ciktilar/sonuclar/aNN_*.json` yazar (`ayar`, ham `sonuc`, rapora giren hazır
tablolar `rapor`). Rapor şablonundaki yer tutucular bu dosyalardan doldurulur; yorum
paragrafları `rapor/yorumlar/` altındadır.

## Veri kaynağı

Ana veri: [FDM 3D Printing Defect Dataset](https://www.kaggle.com/datasets/wengmhu/fdm-3d-printing-defect-dataset),
Copyright (c) 2024 Hu Wenjing, ChenChang, MIT lisansı. Rapordaki örnek kareler bu veri setindendir.
İnternetten toplanan test görselleri telif nedeniyle depoda yoktur; yalnızca adresleri listelenir.
