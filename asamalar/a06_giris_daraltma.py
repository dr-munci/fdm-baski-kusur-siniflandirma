"""A06 — Girişi daraltmak: parça bandı, + kafa maskesi, + nesne maskesi kısa yolu keser mi?

EfficientNet-B0, oturum bazlı 3 katlamalı ÇD: BANT, BANT_KAFA, BANT_NESNE (tam kare satırı A03'ten
okunur). Her ön işleme için görülmüş gün / yeni gün doğruluğu (bkz. A05) ve oturum bölmesinde eğitilen
birer modelin test macro-F1'i verilir; aynı modellerle Grad-CAM karşılaştırması çizilir. Nesne
ayırmanın başarısız olup yalnızca baskı kafasının örtüldüğü kareler sayılır (`sam_basarisiz`).

Ürünler: katlamalar/oturum_<onisleme.ad>/efficientnet_b0_k<N>.json ve ağırlıklar
oturum_<onisleme.ad>_efficientnet_b0.pth (onisleme.ad: bant_224x560, bant_kafa_224x560,
bant_nesne_224x560); şekiller a06_onisleme_ornekleri.png, a06_gradcam.png.
`--yeniden` katlama ve ağırlıkları baştan üretir; görüntü önbelleği (kaynağın belirli bir işlevi)
silinmez. Tam kare ürünleri A03'e aittir, burada hiçbir zaman yeniden eğitilmez.
Hızlı kipte daraltılmış girişler tek katlamayla çalışır.
Kullanım (çalışma klasörü fdm_v2/):  python -m asamalar.a06_giris_daraltma [--hizli] [--yeniden]
"""
from collections import Counter

from PIL import Image

from asamalar import esa_ortak as ortak
from fdm import asama, ayarlar, cizim, egitim, gradcam, nesne, veri
from fdm import onisleme as _oi
from fdm.degerlendirme import md_tablo, tr, yuzde

ASAMA = "a06_giris_daraltma"
BOLME = "oturum"
MODEL = "efficientnet_b0"
TAM = ayarlar.TAM_224
DARALTMALAR = (ayarlar.BANT, ayarlar.BANT_KAFA, ayarlar.BANT_NESNE)
ONISLEMELER = (TAM, *DARALTMALAR)


def ornek_kareler(test):
    """Biri renkli (sarı), biri gri filamentli iki test karesi.

    Her test oturumunun dörtte üçündeki kare adaydır (parça belirginleşmiş olur); bantta doygun renkli
    piksel oranı en yüksek olan "sarı", en düşük olan "gri" örnektir.
    """
    oturumlar = {}
    for ornek in sorted(test, key=lambda o: o.yol):
        oturumlar.setdefault(ornek.oturum, []).append(ornek)
    adaylar = [kareler[(3 * len(kareler)) // 4 if len(kareler) > 1 else 0] for kareler in oturumlar.values()]
    oran = {o.yol: float(nesne.renk_maskesi(_oi.yukle(o.yol, ayarlar.BANT)).mean()) for o in adaylar}
    sirali = sorted(adaylar, key=lambda o: (oran[o.yol], o.yol))
    return [("Sarı filament", sirali[-1], oran[sirali[-1].yol]), ("Gri filament", sirali[0], oran[sirali[0].yol])]


def sekil_onisleme_ornekleri(ornekler, hizli):
    """Aynı karenin dört ön işlemesi (satır: örnek kare, sütun: ön işleme)."""
    import matplotlib.pyplot as plt

    cizim.stil()
    oranlar = [o.boyut[1] / o.boyut[0] for o in ONISLEMELER]
    sekil, eksenler = plt.subplots(len(ornekler), len(ONISLEMELER), squeeze=False,
                                   figsize=(1.75 * sum(oranlar), 2.05 * len(ornekler)),
                                   gridspec_kw={"width_ratios": oranlar, "wspace": 0.03, "hspace": 0.12})
    for satir, (ad, ornek, _) in enumerate(ornekler):
        for sutun, onisleme in enumerate(ONISLEMELER):
            eksen = eksenler[satir, sutun]
            eksen.imshow(_oi.yukle(ornek.yol, onisleme))
            eksen.set_xticks([])
            eksen.set_yticks([])
            eksen.grid(False)
            if sutun == 0:
                eksen.set_ylabel(f"{ad}\n{ornek.sinif}", fontsize=8)
            if satir == 0:
                eksen.set_title(ortak.ONISLEME_ADI[onisleme.ad], fontsize=9)
    return cizim.kaydet(sekil, "a06_onisleme_ornekleri", hizli)


def sekil_gradcam(ornekler, agirliklar, hizli):
    """Aynı örneklerde dört modelin Grad-CAM'i, orijinal fotoğrafa bindirilmiş (çerçeve: modelin gördüğü bant)."""
    import matplotlib.pyplot as plt

    cizim.stil()
    sekil, eksenler = plt.subplots(len(ornekler), len(ONISLEMELER), squeeze=False,
                                   figsize=(3.3 * len(ONISLEMELER), 2.45 * len(ornekler)))
    tahminler = []
    for sutun, onisleme in enumerate(ONISLEMELER):
        model, _, _ = egitim.model_yukle(agirliklar[onisleme.ad])
        for satir, (ad, ornek, _) in enumerate(ornekler):
            eksen = eksenler[satir, sutun]
            with Image.open(ornek.yol) as orijinal:
                bindirme, olasilik, tahmin = gradcam.acikla(model, MODEL, orijinal, onisleme)
            eksen.imshow(bindirme)
            eksen.set_xticks([])
            eksen.set_yticks([])
            eksen.grid(False)
            dogru = tahmin == ornek.etiket
            baslik = f"tahmin: {ayarlar.SINIFLAR[tahmin]} ({yuzde(float(olasilik[tahmin]), 0)})"
            if satir == 0:
                baslik = f"{ortak.ONISLEME_ADI[onisleme.ad]}\n{baslik}"
            eksen.set_title(baslik, fontsize=8, color="#2e7d4f" if dogru else "#b8514e")
            if sutun == 0:
                eksen.set_ylabel(f"{ad}\ngerçek: {ornek.sinif}", fontsize=8)
            tahminler.append({"ornek": ad, "onisleme": onisleme.ad, "tahmin": ayarlar.SINIFLAR[tahmin],
                              "olasilik": float(olasilik[tahmin]), "dogru": bool(dogru)})
        del model
    nesne.bellegi_bosalt()  # nesne maskeli Grad-CAM gri filamentte SAM'i yükler
    sekil.tight_layout()
    return cizim.kaydet(sekil, "a06_gradcam", hizli), tahminler


def govde(hizli, yeniden):
    tum = veri.ornekler()
    kullanilan = ortak.hizli_ornekler(tum, hizli)
    bolme = ortak.hizli_bolme(veri.bolme(BOLME), hizli)
    katlamalar = veri.katlamalar(BOLME)

    # Önbellek eğitimden önce hazırlanır: SAM ile ESA GPU belleğini paylaşmasın.
    ortak.onbellegi_hazirla(kullanilan, *DARALTMALAR)
    yontem = Counter(_oi.maske_yontemleri(kullanilan, ayarlar.BANT_NESNE).values())
    nesne.bellegi_bosalt()
    print(f"Nesne maskesi ({len(kullanilan)} kare): renk {yontem['renk']}, SAM {yontem['sam']}, "
          f"başarısız {yontem['basarisiz']}", flush=True)

    kayitlar, agirliklar = {}, {}
    for onisleme in ONISLEMELER:
        etiket = ortak.katlama_etiketi(BOLME, onisleme)
        okunan = onisleme is TAM  # tam kare A03'ün ürünü
        if not okunan:
            # Hızlı kipte tek katlama yeter (üç ön işleme × eğitim süresi kısa kalsın); önceki hızlı
            # çalıştırmadan kalan katlama dosyaları birleşik sonuca karışmasın diye klasör temizlenir.
            if hizli:
                asama.temizle(egitim.katlama_klasoru(etiket, hizli))
            egitim.katlamali_calistir(MODEL, katlamalar[:1] if hizli else katlamalar, onisleme, etiket,
                                      hizli=hizli, yeniden=yeniden)
        birlesik = ortak.cd_oku(etiket, MODEL, hizli)
        if birlesik is None:
            raise FileNotFoundError(f"{etiket}/{MODEL} katlama sonucu yok; önce a03_temel_esa çalıştırın.")
        yol, gecmis = ortak.tek_model(BOLME, MODEL, bolme, onisleme, hizli, yeniden, yalniz_oku=okunan)
        agirliklar[onisleme.ad] = yol
        kayitlar[onisleme.ad] = {
            "katlama_etiketi": etiket, "agirlik": yol.name, "cd": ortak.cd_ozeti(birlesik),
            "gun_etkisi": ortak.gun_etkisi(birlesik, katlamalar),
            "egitim": ortak.gecmis_ozeti(gecmis), "test": ortak.test_degerlendir(yol, bolme["test"]),
        }
        kayit = kayitlar[onisleme.ad]
        print(f"{onisleme.ad}: ÇD macro-F1 {kayit['cd']['macro_f1_ort']:.3f} ± {kayit['cd']['macro_f1_std']:.3f}, "
              f"test macro-F1 {kayit['test']['macro_f1']:.3f}, görülmüş gün "
              f"{yuzde(kayit['gun_etkisi']['gorulmus']['dogruluk'])}, yeni gün "
              f"{yuzde(kayit['gun_etkisi']['yeni']['dogruluk'])}", flush=True)

    ornekler = ornek_kareler(bolme["test"])
    sekil_ornek = sekil_onisleme_ornekleri(ornekler, hizli)
    sekil_cam, cam_tahminleri = sekil_gradcam(ornekler, agirliklar, hizli)

    satirlar, yeni_gun = [], []
    for onisleme in ONISLEMELER:
        kayit = kayitlar[onisleme.ad]
        gorulmus, yeni = kayit["gun_etkisi"]["gorulmus"], kayit["gun_etkisi"]["yeni"]
        fark = (ortak.YOK if None in (gorulmus["dogruluk"], yeni["dogruluk"])
                else f"{ortak.isaretli(100 * (gorulmus['dogruluk'] - yeni['dogruluk']), 1)} puan")
        satirlar.append([ortak.ONISLEME_ADI[onisleme.ad], ortak.ort_std(kayit["cd"]), tr(kayit["test"]["macro_f1"]),
                         ortak.oran_hucresi(gorulmus["dogru"], gorulmus["toplam"]),
                         ortak.oran_hucresi(yeni["dogru"], yeni["toplam"]), fark])
    for sinif in ayarlar.SINIFLAR:
        hucreler = []
        for onisleme in ONISLEMELER:
            sayim = kayitlar[onisleme.ad]["gun_etkisi"]["yeni"]["sinif"][sinif]
            hucreler.append(f"{sayim['dogru']}/{sayim['toplam']}" if sayim["toplam"] else ortak.YOK)
        yeni_gun.append([sinif, *hucreler])
    yeni_gun.append(["**Toplam**", *(f"**{kayitlar[o.ad]['gun_etkisi']['yeni']['dogru']}/"
                                     f"{kayitlar[o.ad]['gun_etkisi']['yeni']['toplam']}**" for o in ONISLEMELER)])

    ayar = {"model": MODEL, "bolme": BOLME, "tohum": ayarlar.TOHUM, "katlama_sayisi": len(katlamalar),
            "onislemeler": {o.ad: o.sozluk() for o in ONISLEMELER},
            "not": "Tam kare satırı a03_temel_esa ürünlerinden okunur. Görülmüş/yeni gün tanımı a05 ile aynı."}
    sonuc = {
        "onislemeler": kayitlar,
        "nesne_maskesi_yontemi": {"kare": len(kullanilan), **{ad: yontem[ad] for ad in ("renk", "sam", "basarisiz")}},
        "ornek_kareler": [{"ad": ad, "yol": veri.goreli(o.yol), "sinif": o.sinif, "oturum": o.oturum,
                           "renkli_piksel_orani": oran} for ad, o, oran in ornekler],
        "gradcam_tahminleri": cam_tahminleri,
        "sekiller": [sekil_ornek.name, sekil_cam.name],
    }
    rapor = {
        "tablo": md_tablo(["Ön işleme", "ÇD macro-F1 (ort ± std)", "Oturum bölmesi, test macro-F1",
                           "Görülmüş gün doğruluğu", "Yeni gün doğruluğu", "Fark"], satirlar),
        "yeni_gun_sinif_tablosu": md_tablo(["Sınıf (yeni gün: doğru/kare)",
                                            *(ortak.ONISLEME_ADI[o.ad] for o in ONISLEMELER)], yeni_gun),
        "sam_basarisiz": yontem["basarisiz"],
        "sam_kullanilan": yontem["sam"] + yontem["basarisiz"],
        "renk_maskesi_kullanilan": yontem["renk"],
        "nesne_maskesi_metni": (
            f"{len(kullanilan)} karenin {yontem['renk']} tanesinde nesne renk eşiğiyle, {yontem['sam']} tanesinde "
            f"SAM ile ayrıldı; {yontem['basarisiz']} karede ayırma başarısız oldu ve yalnızca baskı kafası örtüldü."),
    }
    return ayar, sonuc, rapor


if __name__ == "__main__":
    asama.calistir(ASAMA, govde, "Giriş daraltma: parça bandı, kafa maskesi, nesne maskesi (oturum ÇD)")
