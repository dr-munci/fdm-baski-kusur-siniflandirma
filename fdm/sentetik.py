"""Sentetik katman kayması.

Eğitim günlerindeki nesne kırpmalarının üst kısmı yatayda kaydırılıp Layer_shifting etiketiyle
eğitime eklenir. Hem az oturumlu sınıfı çoğaltır hem de "kutu parça = Cracking" kısa yolunu
kırar. Test gününden kaynak alınmaz (bkz. dogrusal.gun_bazli, `sentetik` parametresi).
"""
import numpy as np
from PIL import Image

from . import ayarlar, nesne

KAYMA_ETIKETI = ayarlar.SINIFLAR.index("Layer_shifting")
ANA = "ana"
# ad -> (kaynak sınıflar, her kaç kaynak kareden biri, göreli kayma aralığı). "ana" önceden sabitlenen ayardır.
VARYANTLAR = {
    "ana": (("Cracking", "Warping"), 3, (0.06, 0.14)),
    "yalniz_warping": (("Warping",), 3, (0.06, 0.14)),
    "yalniz_warping_hepsi": (("Warping",), 1, (0.06, 0.14)),
    "buyuk_kayma": (("Cracking", "Warping"), 3, (0.12, 0.25)),
    "ls_disi_tum_siniflar": (("Cracking", "Warping", "Stringing", "Off_platform"), 3, (0.06, 0.14)),
}
VARYANT_ACIKLAMA = {
    "ana": "Cracking + Warping, 1/3, kayma %6–14",
    "yalniz_warping": "Yalnız Warping, 1/3, kayma %6–14",
    "yalniz_warping_hepsi": "Yalnız Warping, hepsi, kayma %6–14",
    "buyuk_kayma": "Cracking + Warping, 1/3, kayma %12–25",
    "ls_disi_tum_siniflar": "Layer_shifting dışı tüm sınıflar, 1/3, kayma %6–14",
}


def kaydir(goruntu, rng, kayma_araligi=(0.06, 0.14)):
    """Nesne içeriğinin üst kısmını yatayda kaydırır (yapay katman kayması).

    goruntu: nesne kırpması (gri dolgulu tuval). İçerik çok küçükse None döner.
    Kayma, içerik genişliğinin `kayma_araligi` oranı kadardır; yön rastgele.
    """
    pikseller = np.asarray(goruntu.convert("RGB")).copy()
    dolgu = np.array(ayarlar.MASKE_DOLGU)
    icerik = np.abs(pikseller.astype(int) - dolgu).sum(axis=2) > 12
    satirlar = np.where(icerik.mean(axis=1) > 0.02)[0]
    sutunlar = np.where(icerik.mean(axis=0) > 0.02)[0]
    if len(satirlar) < 20 or len(sutunlar) < 20:
        return None
    ust, alt = satirlar[0], satirlar[-1]
    kesim = int(ust + (alt - ust) * rng.uniform(0.35, 0.7))
    kayma = int((sutunlar[-1] - sutunlar[0]) * rng.uniform(*kayma_araligi)) * rng.choice([-1, 1])
    ust_kisim = pikseller[:kesim]
    kaymis = np.roll(ust_kisim, kayma, axis=1)
    # Dışarı kayan kenar tekrarlanarak doldurulur (sarmalanan piksel kalmasın).
    if kayma > 0:
        kaymis[:, :kayma] = ust_kisim[:, :1]
    else:
        kaymis[:, kayma:] = ust_kisim[:, -1:]
    pikseller[:kesim] = kaymis
    return Image.fromarray(pikseller)


def klasor(ad):
    return ayarlar.ONBELLEK / f"sentetik_{ad}"


def uret(ornekler, ad=ANA, kaynak_siniflar=None, her_kac=None, kayma_araligi=None):
    """Sentetik kayma görüntülerini üretir; [(kaynak Ornek, sentetik dosya yolu)] döndürür.

    ornekler: tüm kareler (kaynaklar sırayla `kaynak_siniflar` içinden, her `her_kac` kareden biri).
    ad VARYANTLAR içindeyse parametreler oradan gelir; değilse üçü de verilmelidir. Dosyalar
    `ciktilar/onbellek/sentetik_<ad>/` altına yazılır. Rastgelelik ayarlar.TOHUM ile sabittir ve
    kaynak listesine bağlıdır: farklı bir örnek kümesi için farklı `ad` kullanın (hızlı kipte
    "hizli_" öneki). Kaynakların nesne kırpması eksikse üretilir.
    """
    varsayilan = VARYANTLAR.get(ad.removeprefix("hizli_"), (None, None, None))
    kaynak_siniflar = kaynak_siniflar or varsayilan[0]
    her_kac = her_kac or varsayilan[1]
    kayma_araligi = kayma_araligi or varsayilan[2]
    if not kaynak_siniflar:
        raise ValueError(f"Bilinmeyen varyant '{ad}': kaynak_siniflar, her_kac ve kayma_araligi verilmeli")
    kaynaklar = [o for o in ornekler if o.sinif in kaynak_siniflar][::her_kac]
    nesne.kirpma_onbellegi_hazirla(kaynaklar, sessiz=True)
    # Tek bir üreteç sırayla tüketilir; önbellek durumundan bağımsız olsun diye her kare yeniden hesaplanır.
    rng = np.random.default_rng(ayarlar.TOHUM)
    ciftler = []
    for kaynak in kaynaklar:
        uretilen = kaydir(nesne.kirpma_yukle(kaynak), rng, kayma_araligi)
        if uretilen is None:
            continue
        hedef = klasor(ad) / f"{kaynak.sinif}_{nesne.kirpma_yolu(kaynak).name}"
        if not hedef.exists():
            hedef.parent.mkdir(parents=True, exist_ok=True)
            uretilen.save(hedef, quality=95)
        ciftler.append((kaynak, str(hedef)))
    return ciftler
