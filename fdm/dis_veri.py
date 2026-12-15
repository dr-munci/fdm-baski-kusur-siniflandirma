"""Dış veri kümeleri (nimbus200, SKZ Nozzle_Cam, web görselleri): yollar, seçim listeleri, özellikler.

Dış veri depo dışında durur (ayarlar.DIS_VERI, varsayılan ~/veri) ve yalnızca
görüntü / JSON / CSV olarak okunur. Rapor planı kural 6: dış veri yalnızca eğitime eklenir ya da
ayrı test edilir; bizim test günlerimize hiçbir zaman karışmaz.

  nimbus/     kareler/*.png (256×256, önden, renkli), secim.json {"Kusursuz_egitim", "Kusursuz_test",
              "Stringing_egitim", "Stringing_test"} -> dosya adları (eğitim ve test FARKLI baskı
              kayıtlarından), ozet.json (bölüm başına kayıt ve kare sayısı)
  skz_nozzle/ images/…, secim.json {"Kusursuz", "Stringing"} -> göreli yollar (gri ton, üstten çekim)
  web_test/gorseller/  internetten toplanan fotoğraflar; etiketleri fdm_v2/veri_ek/web_etiketleri.csv

Özellik girişleri (fdm.ozellik):
  "kirpik" : kare olduğu gibi 336×336 (nimbus kareleri zaten nesneye yakın)
  "tam"    : kare olduğu gibi 224×336 (SKZ kareleri bizim nesne kırpmamıza uymaz)
  "arayuz" : arayüzle aynı yol — nesne kırpma -> DINOv2 (fdm.tahmin ile aynı işlem)
Önbellek: ciktilar/ozellikler/<kaynak>_<giris>_<bölüm>.npz (hızlı kipte "hizli_" önekiyle, her
bölümden ilk HIZLI_KARE kare).
"""
import csv

import numpy as np

from . import asama, ayarlar, ozellik, veri

NIMBUS = ayarlar.DIS_VERI / "nimbus"
SKZ = ayarlar.DIS_VERI / "skz_nozzle"
WEB_GORSELLER = ayarlar.DIS_VERI / "web_test" / "gorseller"
WEB_ETIKETLERI = ayarlar.KOK / "veri_ek" / "web_etiketleri.csv"

KUSURSUZ = ayarlar.SINIF_SAYISI                     # 6 sınıflı modelde "Kusursuz" etiketi (5)
IPLIKLENME = ayarlar.SINIFLAR.index("Stringing")
ALTI_SINIF = [*ayarlar.SINIFLAR, "Kusursuz"]
NIMBUS_BOLUMLERI = ("Kusursuz_egitim", "Kusursuz_test", "Stringing_egitim", "Stringing_test")
SKZ_BOLUMLERI = ("Kusursuz", "Stringing")
HIZLI_KARE = 24


def _kirp(liste, hizli):
    return liste[:HIZLI_KARE] if hizli else liste


def nimbus_secimi(hizli=False):
    """{bölüm: [tam dosya yolu]} — secim.json sırasıyla (kareler baskılar arasında sırayla seçilmiştir)."""
    secim = veri.json_oku(NIMBUS / "secim.json")
    return {bolum: _kirp([str(NIMBUS / "kareler" / ad) for ad in secim[bolum]], hizli) for bolum in NIMBUS_BOLUMLERI}


def nimbus_ozeti():
    """ozet.json: {bölüm: {"kayit": baskı sayısı, "kare_havuzu", "secilen"}}."""
    return veri.json_oku(NIMBUS / "ozet.json")


def skz_secimi(hizli=False):
    """{"Kusursuz": [...], "Stringing": [...]} tam dosya yolları."""
    secim = veri.json_oku(SKZ / "secim.json")
    return {bolum: _kirp([str(SKZ / yol) for yol in secim[bolum]], hizli) for bolum in SKZ_BOLUMLERI}


def _ozellikler(kaynak, secim, giris, hizli, yeniden):
    sonuc = {}
    for bolum, yollar in secim.items():
        etiket = asama.etiket(f"{kaynak}_{giris}_{bolum}", hizli)
        if yeniden:
            asama.temizle(ayarlar.OZELLIK / f"{etiket}.npz")
        sonuc[bolum] = ozellik.cikar(yollar, giris, etiket)
    return sonuc


def nimbus_ozellikleri(giris="kirpik", hizli=False, yeniden=False):
    """nimbus karelerinin özellikleri: {bölüm: (N, 1536)}. giris: "kirpik" ya da "arayuz"."""
    return _ozellikler("nimbus", nimbus_secimi(hizli), giris, hizli, yeniden)


def skz_ozellikleri(giris="tam", hizli=False, yeniden=False):
    """SKZ karelerinin özellikleri: {bölüm: (N, 1536)}. giris: "tam" ya da "arayuz"."""
    return _ozellikler("skz", skz_secimi(hizli), giris, hizli, yeniden)


def kusursuz_eki(hizli=False, yeniden=False):
    """6 sınıflı (deneysel) modelin dış eğitim verisi: (X, y).

    nimbus eğitim kayıtlarının kusursuz kareleri "Kusursuz" (5), İpliklenme kareleri "Stringing"
    etiketiyle; arayüz yolundan (nesne kırpma -> DINOv2). İpliklenme de eklenir: Kusursuz yalnızca
    nimbus'tan gelirse model "nimbus kamerası = Kusursuz" kısa yolunu öğrenir (A12).
    """
    nimbus = nimbus_ozellikleri("arayuz", hizli, yeniden)
    x = np.concatenate([nimbus["Kusursuz_egitim"], nimbus["Stringing_egitim"]])
    y = np.r_[np.full(len(nimbus["Kusursuz_egitim"]), KUSURSUZ), np.full(len(nimbus["Stringing_egitim"]), IPLIKLENME)]
    return x, y


# --- Web görselleri ---------------------------------------------------------------------------

WEB_SUTUNLARI = ("kaynak", "dosya", "arama_sinifi", "etiket", "cekim", "durum", "adres", "not", "inceleme")


def web_etiketleri():
    """veri_ek/web_etiketleri.csv satırları (sözlük listesi; sütunlar WEB_SUTUNLARI).

    durum: "kullanildi" | "elendi"; etiket: 5 kusur sınıfı ya da "Kusursuz"; cekim: "yazicida" |
    "masada"; inceleme: "evet" ise kullanıcı görseli arayüzde tek tek gözden geçirmiştir.
    """
    with open(WEB_ETIKETLERI, encoding="utf-8", newline="") as dosya:
        return list(csv.DictReader(dosya))


def web_yolu(satir):
    return WEB_GORSELLER / satir["dosya"]
