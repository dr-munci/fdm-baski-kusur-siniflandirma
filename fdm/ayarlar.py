"""Yollar, sınıflar ve önceden sabitlenmiş hiperparametreler.

Buradaki değerler deney sonuçlarına bakılarak değiştirilmez (bkz. belgeler/rapor_plani.md).
Ön işleme modül düzeyinde değişen bir durum değildir: değişmez `OnIsleme` nesnesi
fonksiyonlara parametre olarak geçirilir ve ağırlıkla birlikte kaydedilir.
"""
import os
from dataclasses import asdict, dataclass
from pathlib import Path

import torch

# --- Yollar ---------------------------------------------------------------------------------
KOK = Path(__file__).resolve().parents[1]  # fdm_v2/
DEPO_KOK = KOK.parent
VERI_KLASORU = DEPO_KOK / "FDM-3D-Printing-Defect-Dataset" / "data"
DIS_VERI = Path(os.environ.get("FDM_DIS_VERI", Path.home() / "veri"))  # nimbus, skz_nozzle, web_test

CIKTI = KOK / "ciktilar"
SONUC = CIKTI / "sonuclar"      # aşama sonuçları (git'te)
BOLME = CIKTI / "bolmeler"      # denetim, bölmeler, katlamalar (git'te)
HIZLI = CIKTI / "hizli"         # --hizli çalıştırmalarının her şeyi (git'te değil)
ONBELLEK = CIKTI / "onbellek"   # ön işlenmiş görüntüler
AGIRLIK = CIKTI / "agirliklar"  # eğitilmiş modeller
OZELLIK = CIKTI / "ozellikler"  # DINOv2 özellikleri
KATLAMA = CIKTI / "katlamalar"  # katlama başına tahminler
SEKIL = KOK / "rapor" / "sekiller"

# --- Sınıflar -------------------------------------------------------------------------------
# Klasör adlarıyla birebir aynı, alfabetik sıra; etiket = bu listedeki sıra.
SINIFLAR = ["Cracking", "Layer_shifting", "Off_platform", "Stringing", "Warping"]
SINIF_SAYISI = len(SINIFLAR)
TURKCE_AD = {
    "Cracking": "Çatlama",
    "Layer_shifting": "Katman kayması",
    "Off_platform": "Platform dışı",
    "Stringing": "İpliklenme",
    "Warping": "Eğilme",
    "Kusursuz": "Kusursuz",
}
GORUNEN_AD = {ad: (f"{ad} ({tr})" if ad != tr else ad) for ad, tr in TURKCE_AD.items()}
# 4 sınıf eşlemesi (sonradan): Cracking ve Layer_shifting "Katman kusuru" olarak birleşir.
DORT_SINIF = ["Katman kusuru", "Off_platform", "Stringing", "Warping"]
DORT_SINIF_ESLEME = {0: 0, 1: 0, 2: 1, 3: 2, 4: 3}
# Veri kartındaki sınıf sayıları (toplamı 1.867; kartın genel toplamı 1.912).
KART_SAYILARI = {"Cracking": 427, "Layer_shifting": 364, "Off_platform": 91, "Stringing": 447, "Warping": 538}
KART_TOPLAM = 1912

# --- Bölme ----------------------------------------------------------------------------------
TOHUM = 42
# ESA'larda 2 tohum: bölme aynı kalır, yalnızca ağırlık başlangıcı/karıştırma/artırma değişir.
TOHUMLAR = (TOHUM, TOHUM + 1000)
EGITIM_ORANI = 0.70
DOGRULAMA_ORANI = 0.15
TEST_ORANI = 0.15
# Aynı sınıfta iki kare arasında bu kadar dakikadan uzun boşluk varsa yeni baskı oturumu başlar.
OTURUM_BOSLUK_DK = 10
KATLAMA_SAYISI = 3
BOOTSTRAP_TEKRAR = 2000

# --- Ön işleme ------------------------------------------------------------------------------
# Kamera sabit; baskı parçası karenin dikeyde %30–90 bandında, üstü baskı kafası, altı tabla.
PARCA_BANDI = (0.0, 0.30, 1.0, 0.90)  # göreli (sol, üst, sağ, alt)
BANT_BOYUTU = (224, 560)              # (yükseklik, genişlik); bant ~2,5:1
# Baskı kafası maskesi: yukarıdan aşağı koyu piksel oranının düştüğü satır kafanın alt kenarıdır.
KAFA_V_ESIKLERI = (0.30, 0.45)
KAFA_KOYU_ORANI = 0.20
MASKE_DOLGU = (124, 116, 104)  # ImageNet ortalaması; normalize edilince ~0
# Nesne maskesi (fdm/nesne.py)
SAM_KIMLIGI = "facebook/sam-vit-base"
RENK_S_ESIK = 0.25
RENK_V_ESIK = 0.25
RENK_MIN_ORAN = 0.03   # renkli piksel oranı bunun altındaysa SAM kullanılır
MASKE_GENISLETME = 3   # nesne kenarı ve tablayla temas çizgisi görünsün
BOS_MASKE_ORANI = 0.02
KUTU_PAYI = 0.12       # nesne kutusunun her yanına eklenen pay (kutu boyunun oranı)
KUTU_MIN_ORAN = 0.15   # çok küçük kutular en az bu genişliğe büyütülür
NESNE_KIRPMA_BOYUTU = 448

IMAGENET_ORT = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


@dataclass(frozen=True)
class OnIsleme:
    """Bir modelin girişini tanımlar; değişmez. `ad` önbellek klasörünün adıdır."""

    kirpma: tuple | None = None   # göreli (sol, üst, sağ, alt) ya da None (tüm kare)
    boyut: tuple = (224, 224)     # (yükseklik, genişlik)
    kafa_maskesi: bool = False    # baskı kafasının üstü gri
    nesne_maskesi: bool = False   # yalnızca baskı nesnesi görünür (kafa maskesini de kapsar)

    @property
    def ad(self):
        govde = "bant" if self.kirpma else "tam"
        ek = ("_kafa" if self.kafa_maskesi else "") + ("_nesne" if self.nesne_maskesi else "")
        yukseklik, genislik = self.boyut
        olcu = str(yukseklik) if yukseklik == genislik else f"{yukseklik}x{genislik}"
        return f"{govde}{ek}_{olcu}"

    def sozluk(self):
        """JSON'a ve ağırlık dosyasına yazılabilir biçim."""
        return asdict(self)

    @classmethod
    def sozlukten(cls, kayit):
        return cls(
            kirpma=tuple(kayit["kirpma"]) if kayit.get("kirpma") else None,
            boyut=tuple(kayit["boyut"]),
            kafa_maskesi=bool(kayit.get("kafa_maskesi", False)),
            nesne_maskesi=bool(kayit.get("nesne_maskesi", False)),
        )


TAM_224 = OnIsleme()
TAM_384 = OnIsleme(boyut=(384, 384))
BANT = OnIsleme(kirpma=PARCA_BANDI, boyut=BANT_BOYUTU)
BANT_KAFA = OnIsleme(kirpma=PARCA_BANDI, boyut=BANT_BOYUTU, kafa_maskesi=True)
BANT_NESNE = OnIsleme(kirpma=PARCA_BANDI, boyut=BANT_BOYUTU, nesne_maskesi=True)

# --- ESA eğitimi ----------------------------------------------------------------------------
PARTI = 32
EPOK = 30                 # basit CNN (tek aşama)
BAS_EPOK = 10             # transfer, aşama 1: yalnızca son katman
INCE_AYAR_EPOK = 20       # transfer, aşama 2: ince ayar
SABIR = 5                 # erken durdurma (doğrulama kaybı)
OGRENME_ORANI = 1e-3
INCE_AYAR_OGRENME_ORANI = 1e-4
AGIRLIK_AZALTMA = 1e-4
DROPOUT = 0.4
ETIKET_YUMUSATMA = 0.1
SINIF_AGIRLIKLI = True    # az örnekli sınıflar kayıpta ters frekansla ağırlıklandırılır
# Gün-çekişmeli eğitim (DANN): gradyan tersleme gücü 0'dan DANN_LAMBDA'ya çıkar.
DANN_LAMBDA = 0.5
DANN_GIZLI = 256
# İnce ayarda açılan son gövde blokları; None tüm gövdeyi açar.
INCE_AYAR_SON_BLOK = {"mobilenet_v2": 5, "efficientnet_b0": None, "resnet50": None, "convnext_tiny": None}
MODELLER = ("basit_cnn", "mobilenet_v2", "efficientnet_b0", "resnet50", "convnext_tiny")

# --- DINOv2 + doğrusal sınıflandırıcı -------------------------------------------------------
DINO_BASE = "facebook/dinov2-base"
DINO_LARGE = "facebook/dinov2-large"
DINO_OBJE_BOYUTU = (336, 336)  # (yükseklik, genişlik)
DINO_TAM_BOYUTU = (224, 336)   # en-boy korunur
# Önceden sabitlendi, ayarlanmadı: çapraz doğrulama üzerinde ayar seçim yanlılığı yaratır.
DOGRUSAL_C = 0.1
OOD_K = 10

# --- Cihaz ----------------------------------------------------------------------------------
CIHAZ = "cuda" if torch.cuda.is_available() else "cpu"
# Windows'ta işçi süreçleri yavaş başlar; CPU'da tek süreç daha hızlıdır.
# RAM darsa FDM_ISCI ortam değişkeniyle azaltılabilir (her işçi ~1 GB).
ISCI_SAYISI = int(os.environ.get("FDM_ISCI", 4 if CIHAZ == "cuda" else 0))
