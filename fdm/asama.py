"""Aşama betikleri için ortak iskelet: argümanlar, süre ölçümü, sonuç dosyası sözleşmesi.

Tipik aşama betiği (asamalar/aNN_ad.py):

    from fdm import asama

    def govde(hizli, yeniden):
        ...
        return ayar, sonuc, rapor      # üç sözlük

    if __name__ == "__main__":
        asama.calistir("aNN_ad", govde, "Açıklama")

Çıktı: ciktilar/sonuclar/aNN_ad.json = {"asama", "tarih", "sure_sn", "hizli", "ayar", "sonuc", "rapor"}.
`--hizli` küçük bir alt kümeyle duman testi yapar ve her şeyi ciktilar/hizli/ altına yazar.
`--yeniden` aşamanın ara ürünlerini yok sayıp baştan üretmesini ister (govde'ye iletilir).
"""
import argparse
import shutil
import time
from datetime import datetime
from pathlib import Path

from . import ayarlar, veri


def argumanlar(aciklama=""):
    """Ortak komut satırı argümanları: --hizli, --yeniden."""
    ayristirici = argparse.ArgumentParser(description=aciklama)
    ayristirici.add_argument("--hizli", action="store_true", help="Küçük alt kümeyle duman testi (ciktilar/hizli/)")
    ayristirici.add_argument("--yeniden", action="store_true", help="Var olan ara ürünleri yok say, baştan üret")
    return ayristirici.parse_args()


def sonuc_yolu(asama_adi, hizli=False):
    return (ayarlar.HIZLI if hizli else ayarlar.SONUC) / f"{asama_adi}.json"


def sonuc_yaz(asama_adi, ayar, sonuc, rapor, hizli=False, sure_sn=None):
    """Sözleşmedeki sonuç dosyasını yazar; yolunu döndürür.

    ayar: aşamanın kullandığı ayarlar; sonuc: ham sayılar; rapor: şablonun kullanacağı hazır
    Markdown tabloları (str) ve tekil sayılar.
    """
    kayit = {
        "asama": asama_adi,
        "tarih": datetime.now().isoformat(timespec="seconds"),
        "sure_sn": None if sure_sn is None else round(float(sure_sn), 1),
        "hizli": bool(hizli),
        "ayar": ayar,
        "sonuc": sonuc,
        "rapor": rapor,
    }
    return veri.json_yaz(sonuc_yolu(asama_adi, hizli), kayit)


def sonuc_oku(asama_adi, hizli=False):
    """Bir aşamanın sonuç sözlüğü; dosya yoksa None."""
    yol = sonuc_yolu(asama_adi, hizli)
    return veri.json_oku(yol) if yol.exists() else None


def hizli_alt_kume(ornekler, oturum_basina=4):
    """--hizli kipinde kullanılacak alt küme: her oturumdan zamana yayılmış birkaç kare
    (~160 kare; tüm sınıflar, oturumlar ve günler temsil edilir)."""
    return veri.alt_kume(ornekler, oturum_basina)


def etiket(ad, hizli=False):
    """Önbellek/özellik/katlama etiketi; hızlı kipte "hizli_" öneki alır (gerçek ara ürünler ezilmesin)."""
    return f"hizli_{ad}" if hizli else ad


def agirlik_yolu(ad, hizli=False):
    """Ağırlık dosyası yolu: ciktilar/agirliklar/<ad> (hızlı kipte ciktilar/hizli/agirliklar/<ad>)."""
    return (ayarlar.HIZLI / "agirliklar" if hizli else ayarlar.AGIRLIK) / ad


def temizle(*yollar):
    """Verilen dosya ve klasörleri siler (--yeniden için). Var olmayanlar atlanır."""
    for yol in yollar:
        yol = Path(yol)
        if yol.is_dir():
            shutil.rmtree(yol, ignore_errors=True)
        elif yol.exists():
            yol.unlink()


def calistir(asama_adi, govde, aciklama=""):
    """Argümanları okur, govde(hizli, yeniden) -> (ayar, sonuc, rapor) çağırır, süreyi ölçüp sonucu yazar."""
    secenek = argumanlar(aciklama)
    print(f"== {asama_adi}" + (" (hızlı)" if secenek.hizli else "") + " ==", flush=True)
    basla = time.time()
    veri.tohumla(ayarlar.TOHUM)
    ayar, sonuc, rapor = govde(secenek.hizli, secenek.yeniden)
    sure = time.time() - basla
    yol = sonuc_yaz(asama_adi, ayar, sonuc, rapor, secenek.hizli, sure)
    print(f"{asama_adi} bitti: {sure:.0f} sn  ->  {yol}", flush=True)
    return yol
