"""Ortak şekil stili ve sık kullanılan grafikler (Türkçe etiket, tutarlı palet, 150 dpi).

Şekiller `rapor/sekiller/<ad>.png` olarak kaydedilir; hızlı kipte `ciktilar/hizli/sekiller/`
altına yazılır ve gerçek şekillere dokunulmaz.
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from . import ayarlar

DPI = 150
RENKLER = ["#3b6ea5", "#d98032", "#4f9d69", "#b8514e", "#7d62a8", "#8a8a8a", "#c2a23a", "#3fa3a3"]
SINIF_RENGI = dict(zip([*ayarlar.SINIFLAR, "Kusursuz"], RENKLER))
ISI_PALETI = "Blues"


def stil():
    """Ortak matplotlib ayarlarını uygular (her çizim yardımcısı kendisi çağırır)."""
    plt.rcParams.update({
        "figure.dpi": 100, "savefig.dpi": DPI, "savefig.bbox": "tight",
        "font.family": "DejaVu Sans", "font.size": 10,
        "axes.titlesize": 11, "axes.titleweight": "bold", "axes.labelsize": 10,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.alpha": 0.25, "axes.axisbelow": True,
        "axes.prop_cycle": matplotlib.cycler(color=RENKLER),
        "legend.frameon": False, "figure.facecolor": "white",
    })


def sekil_yolu(ad, hizli=False):
    """Şeklin dosya yolu. ad: uzantısız dosya adı, ör. "a01_gun_sinif"."""
    klasor = ayarlar.HIZLI / "sekiller" if hizli else ayarlar.SEKIL
    return klasor / f"{Path(ad).stem}.png"


def kaydet(sekil, ad, hizli=False):
    """Şekli 150 dpi PNG olarak kaydedip kapatır; dosya yolunu döndürür."""
    yol = sekil_yolu(ad, hizli)
    yol.parent.mkdir(parents=True, exist_ok=True)
    sekil.savefig(yol, dpi=DPI)
    plt.close(sekil)
    return yol


def kisa_ad(sinif):
    """Eksen etiketi için iki satırlı ad: "Cracking\\n(Çatlama)"."""
    turkce = ayarlar.TURKCE_AD.get(sinif)
    return f"{sinif}\n({turkce})" if turkce and turkce != sinif else sinif


def isi_haritasi(matris, satir_adlari, sutun_adlari, baslik="", x_etiketi="", y_etiketi="", eksen=None,
                 bicim="{:d}", renk_cubugu=False):
    """Hücre değerleri yazılı ısı haritası. eksen verilmezse yeni şekil açılır; (şekil, eksen) döner."""
    stil()
    matris = np.asarray(matris)
    if eksen is None:
        sekil, eksen = plt.subplots(figsize=(1.6 + 1.15 * len(sutun_adlari), 1.2 + 0.55 * len(satir_adlari)))
    else:
        sekil = eksen.figure
    goruntu = eksen.imshow(matris, cmap=ISI_PALETI, aspect="auto", vmin=0)
    eksen.grid(False)
    eksen.set_xticks(range(len(sutun_adlari)), sutun_adlari)
    eksen.set_yticks(range(len(satir_adlari)), satir_adlari)
    eksen.set(title=baslik, xlabel=x_etiketi, ylabel=y_etiketi)
    esik = matris.max() / 2 if matris.size else 0
    for satir in range(matris.shape[0]):
        for sutun in range(matris.shape[1]):
            deger = matris[satir, sutun]
            metin = bicim.format(int(deger) if "d" in bicim else deger)
            eksen.text(sutun, satir, metin, ha="center", va="center", fontsize=9,
                       color="white" if deger > esik else "#222222")
    if renk_cubugu:
        sekil.colorbar(goruntu, ax=eksen, fraction=0.046)
    return sekil, eksen


def karisiklik_matrisi(matris, siniflar=None, baslik="", eksen=None, normalize=False):
    """Karışıklık matrisi (satır: gerçek, sütun: tahmin). normalize=True satır yüzdesi gösterir."""
    siniflar = list(siniflar or ayarlar.SINIFLAR)
    matris = np.asarray(matris, dtype=float)
    adlar = [kisa_ad(s) for s in siniflar]
    if normalize:
        matris = 100 * matris / np.maximum(matris.sum(axis=1, keepdims=True), 1)
    yeni = eksen is None
    if yeni:
        _, eksen = plt.subplots(figsize=(1.6 + 1.05 * len(siniflar), 1.3 + 0.85 * len(siniflar)))
    sekil, eksen = isi_haritasi(matris, adlar, adlar, baslik, "Tahmin", "Gerçek", eksen,
                                bicim="{:.0f}" if normalize else "{:d}")
    eksen.tick_params(axis="x", labelsize=8)
    eksen.tick_params(axis="y", labelsize=8)
    if yeni:
        sekil.tight_layout()
    return sekil, eksen


def egitim_egrisi(gecmis, baslik="", eksenler=None):
    """Eğitim geçmişinden (egitim.egit çıktısı) kayıp, doğruluk ve macro-F1 eğrileri; şekil döner.

    eksenler: üç eksenlik dizi verilirse oraya çizilir (birden çok modeli tek şekilde göstermek için);
    o zaman başlık ilk eksenin y etiketine yazılır ve yerleşim çağırana kalır."""
    stil()
    epoklar = np.arange(1, len(gecmis["egitim_kayip"]) + 1)
    if eksenler is not None:
        sekil = eksenler[0].figure
        eksenler[0].set_ylabel(baslik)
        baslik = None
    else:
        sekil, eksenler = plt.subplots(1, 3, figsize=(13, 3.6))
    for eksen, anahtar, ad in zip(eksenler, ("kayip", "dogruluk", "macro_f1"), ("Kayıp", "Doğruluk", "Macro-F1")):
        eksen.plot(epoklar, gecmis[f"egitim_{anahtar}"], label="Eğitim")
        eksen.plot(epoklar, gecmis[f"dogrulama_{anahtar}"], label="Doğrulama")
        eksen.set(title=ad, xlabel="Epok")
        if anahtar != "kayip":
            eksen.set_ylim(0, 1.05)
        # İnce ayarın başladığı epok
        asamalar = gecmis.get("asama", [])
        if "ince_ayar" in asamalar:
            eksen.axvline(asamalar.index("ince_ayar") + 0.5, color="#8a8a8a", linestyle=":", linewidth=1)
        if gecmis.get("en_iyi_epok"):
            eksen.axvline(gecmis["en_iyi_epok"], color="#4f9d69", linestyle="--", linewidth=1)
        eksen.legend()
    if baslik is not None:
        sekil.suptitle(baslik)
        sekil.tight_layout()
    return sekil


def cubuk(etiketler, seriler, baslik="", y_etiketi="", hata=None, y_siniri=(0, 1.05), eksen=None, deger_yaz=True):
    """Gruplu çubuk grafik.

    seriler: {seri adı: değer listesi} ya da tek değer listesi; etiketler x ekseni gruplarıdır.
    hata: aynı yapıda (alt, üst) hata payları ya da None. (şekil, eksen) döner.
    """
    stil()
    if not isinstance(seriler, dict):
        seriler = {"": list(seriler)}
        hata = {"": hata} if hata is not None else None
    if eksen is None:
        sekil, eksen = plt.subplots(figsize=(max(5, 1.1 * len(etiketler) * max(1, len(seriler) * 0.6) + 2), 3.8))
    else:
        sekil = eksen.figure
    genislik = 0.8 / len(seriler)
    konum = np.arange(len(etiketler))
    for sira, (ad, degerler) in enumerate(seriler.items()):
        x = konum - 0.4 + genislik * (sira + 0.5)
        pay = np.asarray(hata[ad]).T if hata and hata.get(ad) is not None else None
        cubuklar = eksen.bar(x, degerler, genislik * 0.92, label=ad or None, yerr=pay, capsize=3,
                             color=RENKLER[sira % len(RENKLER)])
        if deger_yaz:
            eksen.bar_label(cubuklar, labels=[f"{d:.2f}".replace(".", ",") for d in degerler], fontsize=8, padding=2)
    eksen.set_xticks(konum, etiketler)
    eksen.set(title=baslik, ylabel=y_etiketi)
    if y_siniri:
        eksen.set_ylim(*y_siniri)
    eksen.grid(axis="x", visible=False)
    if any(seriler):
        eksen.legend()
    sekil.tight_layout()
    return sekil, eksen
