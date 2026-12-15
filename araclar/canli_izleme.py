"""Canlı baskı izleme: bir klasörü izler, yeni gelen her kareyi sınıflandırır, son k kareyle karar verir.

Gerçek kurulumda kamera (USB kamera, OctoPrint ya da Klipper anlık görüntüsü) kareleri bu klasöre
yazar. Yazıcı olmadan denemek için --demo, ana test kümesindeki bir baskının karelerini sırayla geçici
bir klasöre kopyalar (kamera benzetimi). Her iki durumda da izleyici aynı kodla çalışır
(fdm.tahmin.Izleyici — arayüzdeki "Baskı izleme" ile aynı sınıf).

Her karede:
  1. nesne kırpma -> DINOv2 -> son model (A16) olasılıkları
  2. dağılım dışı kontrolü: kare eğitim verisine benzemiyorsa karar verilmez, pencereye alınmaz
  3. son --pencere karenin olasılık ortalaması; en yüksek olasılık --esik altındaysa "emin değilim"
  4. aynı kusur art arda --ardisik karede kesinleşirse UYARI (her kusur için bir kez)
Tüm kararlar ciktilar/canli_izleme/<ad>.csv dosyasına yazılır (ad: demo oturumu ya da başlangıç zamanı).

Kullanım (çalışma klasörü fdm_v2/):
  python araclar/canli_izleme.py --demo Warping_11             # test baskısını hızlandırılmış oynat (kare arası 0,2 sn)
  python araclar/canli_izleme.py --demo Warping_11 --hiz 30    # gerçek hızda (30 sn)
  python araclar/canli_izleme.py --demo Warping_11 --hiz 0     # bekleme yok
  python araclar/canli_izleme.py --klasor D:/kamera            # gerçek kamera klasörünü izle (Ctrl+C ile durur)
"""
import argparse
import csv
import shutil
import sys
import tempfile
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # fdm_v2/: fdm paketi

from PIL import Image  # noqa: E402

from fdm import ana_model, ayarlar, tahmin, veri  # noqa: E402

KAYIT_KLASORU = ayarlar.CIKTI / "canli_izleme"
UZANTILAR = {".jpg", ".jpeg", ".png"}
SUTUNLAR = ("kare", "dosya", "tek_kare", "tek_kare_olasilik", "tek_kare_karar", "pencere_sinif", "pencere_olasilik",
            "pencere_karar", "pencere_kare", "ood_uzaklik", "durum")
KARAR_METNI = {"emin_degil": "emin değilim", "benzemiyor": "benzemiyor"}


def turkce(sinif):
    return ayarlar.TURKCE_AD.get(sinif, sinif) if sinif else "-"


def test_oturumu(ad):
    """Ana test kümesindeki bir baskının kareleri (zaman sıralı, `_aug` kopyaları hariç) ve sınıfı."""
    test = veri.bolme("oturum")["test"]
    kareler = [o for o in test if o.oturum == ad and "_aug" not in Path(o.yol).name]
    if not kareler:
        raise SystemExit(f"Test kümesinde '{ad}' oturumu yok. Seçenekler: {', '.join(sorted({o.oturum for o in test}))}")
    return [o.yol for o in sorted(kareler, key=lambda o: Path(o.yol).name)], kareler[0].sinif


def kamera_benzetimi(kareler, klasor, aralik, bitti):
    """Kareleri sırayla klasöre kopyalar. Yarım yazılmış dosya okunmasın: önce .part, sonra adlandır."""
    for yol in kareler:
        hedef = klasor / Path(yol).name
        gecici = hedef.with_suffix(".part")
        shutil.copy(yol, gecici)
        gecici.rename(hedef)
        if aralik > 0:
            time.sleep(aralik)
    bitti.set()


def satir_metni(sonuc, gercek_sinif=None):
    """Bir karenin ekrana basılan satırı."""
    tek = sonuc["tek"]
    dakika = (sonuc["kare"] - 1) * ana_model.KARE_ARALIGI_DK
    karar = sonuc["pencere_karar"]
    gosterilen = turkce(sonuc["pencere_sinif"]) if karar == "kesin" else KARAR_METNI[karar]
    metin = (f"[{dakika:5.1f} dk] kare {sonuc['kare']:3d} | tek kare: {turkce(tek.sinif):14s} %{tek.guven * 100:3.0f} | "
             f"son {sonuc['pencere_kare']:2d} kare: {gosterilen:14s} %{sonuc['pencere_guven'] * 100:3.0f}")
    if sonuc["uyari"]:
        ek = ""
        if gercek_sinif is not None:
            ek = "  (doğru)" if sonuc["uyari"] == gercek_sinif else f"  (gerçek: {turkce(gercek_sinif)})"
        metin += f"  >>> UYARI: {turkce(sonuc['uyari'])} tespit edildi{ek}"
    elif karar == "benzemiyor":
        metin += f"  ! eğitim verisine benzemiyor (uzaklık {tek.ood_uzaklik:.2f} > {tek.ood_esik:.2f}), karar yok"
    return metin


def main():
    ayristirici = argparse.ArgumentParser(description="Canlı baskı izleme")
    ayristirici.add_argument("--klasor", help="İzlenecek kamera klasörü")
    ayristirici.add_argument("--demo", help="Ana test kümesinden bir baskı oturumunu kamera gibi oynat (ör. Warping_11)")
    ayristirici.add_argument("--hiz", type=float, default=0.2, help="Demo: kareler arası saniye (gerçek kamera: 30)")
    ayristirici.add_argument("--model", default="ana", choices=list(tahmin.MODELLER), help="Son model (A16)")
    ayristirici.add_argument("--pencere", type=int, default=10, help="Karar penceresi (kare)")
    ayristirici.add_argument("--esik", type=float, default=tahmin.ESIK, help="'Emin değilim' eşiği")
    ayristirici.add_argument("--ardisik", type=int, default=3, help="Uyarı için aynı kararın art arda görülmesi gereken kare sayısı")
    ayristirici.add_argument("--ood-yok", action="store_true", help="Dağılım dışı dedektörünü kapat")
    secenek = ayristirici.parse_args()
    if not secenek.klasor and not secenek.demo:
        ayristirici.error("--klasor ya da --demo gerekli")

    izleyici = tahmin.Izleyici(secenek.model, secenek.pencere, secenek.esik, secenek.ardisik, ood=not secenek.ood_yok)
    bitti = threading.Event()
    gercek_sinif = None
    if secenek.demo:
        kareler, gercek_sinif = test_oturumu(secenek.demo)
        klasor = Path(tempfile.mkdtemp(prefix="kamera_"))
        threading.Thread(target=kamera_benzetimi, args=(kareler, klasor, secenek.hiz, bitti), daemon=True).start()
        print(f"Demo: {secenek.demo} ({len(kareler)} kare, gerçek etiket {turkce(gercek_sinif)}), kamera klasörü {klasor}", flush=True)
    else:
        klasor = Path(secenek.klasor)
        klasor.mkdir(parents=True, exist_ok=True)
        print(f"İzleniyor: {klasor} (durdurmak için Ctrl+C)", flush=True)

    KAYIT_KLASORU.mkdir(parents=True, exist_ok=True)
    kayit_yolu = KAYIT_KLASORU / f"{secenek.demo or time.strftime('%Y%m%d_%H%M%S')}.csv"
    gorulen = set()
    with open(kayit_yolu, "w", newline="", encoding="utf-8") as kayit:
        yazici = csv.writer(kayit)
        yazici.writerow(SUTUNLAR)
        try:
            while True:
                # Demo bittiyse klasörü bir kez daha tara: son kopyalanan kareler kaçmasın.
                son_tur = bitti.is_set()
                yeni = sorted(yol for yol in klasor.iterdir() if yol.suffix.lower() in UZANTILAR and yol.name not in gorulen)
                if not yeni:
                    if son_tur:
                        break
                    time.sleep(0.2)
                    continue
                for yol in yeni:
                    gorulen.add(yol.name)
                    with Image.open(yol) as goruntu:
                        sonuc = izleyici.ekle(goruntu.convert("RGB"))
                    tek, karar = sonuc["tek"], sonuc["pencere_karar"]
                    durum = "UYARI" if sonuc["uyari"] else {"kesin": "karar", "emin_degil": "bekleniyor",
                                                            "benzemiyor": "egitim verisine benzemiyor"}[karar]
                    print(satir_metni(sonuc, gercek_sinif), flush=True)
                    yazici.writerow([sonuc["kare"], yol.name, tek.sinif, round(tek.guven, 3), tek.karar,
                                     sonuc["pencere_sinif"] or "", round(sonuc["pencere_guven"], 3), karar,
                                     sonuc["pencere_kare"], round(tek.ood_uzaklik, 4), durum])
                    kayit.flush()
        except KeyboardInterrupt:
            pass
        finally:
            if secenek.demo:
                shutil.rmtree(klasor, ignore_errors=True)
    print(f"\n{izleyici.kare} kare işlendi. Kayıt: {kayit_yolu}")
    uyarilar = ", ".join(f"{turkce(sinif)} (kare {kare})" for kare, sinif in izleyici.uyarilar) or "yok"
    if gercek_sinif is not None:
        print(f"Gerçek etiket: {turkce(gercek_sinif)} | uyarılar: {uyarilar}")
    else:
        print(f"Uyarılar: {uyarilar}")


if __name__ == "__main__":
    main()
