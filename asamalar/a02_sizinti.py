"""A02 — Veri sızıntısı: rastgele kare bölmesi neden işe yaramaz?

Kareler rastgele %70/%15/%15 bölünür (veri.bolme("rastgele")), basit CNN ve MobileNetV2 eğitilip
test edilir. Sızıntı sayısallaştırılır: test karelerinin kaçının oturumu eğitimde de var, bir test
karesi aynı sınıftaki en yakın eğitim karesinden kaç saniye uzakta. Şekil: biri eğitime biri teste
düşmüş, saniyeler arayla çekilmiş üç kare çifti.

Ürünler: ağırlıklar rastgele_tam_224_<model>.pth; şekil a02_komsu_kareler.png.
Kullanım (çalışma klasörü fdm_v2/):  python -m asamalar.a02_sizinti [--hizli] [--yeniden]
"""
from datetime import datetime

import numpy as np
from PIL import Image

from asamalar import esa_ortak as ortak
from fdm import asama, ayarlar, cizim, veri
from fdm.degerlendirme import md_tablo, tr, yuzde

ASAMA = "a02_sizinti"
MODELLER = ("basit_cnn", "mobilenet_v2")
ONISLEME = ayarlar.TAM_224
CIFT_SAYISI = 3
BASLANGIC = datetime(2023, 1, 1)


def _saniye(ornek):
    """Çekim anı, sabit bir başlangıçtan saniye olarak (saat dilimi/yaz saati dönüşümü yok)."""
    return (ornek.zaman - BASLANGIC).total_seconds()


def sizinti_olculeri(bolme):
    """Rastgele bölmede eğitim ile test arasındaki yakınlık.

    Her test karesi için aynı sınıftaki en yakın eğitim karesine zaman farkı (sn) hesaplanır.
    Döner: oturumu eğitimde olan test karesi oranı, zaman farkının medyanı/çeyrekleri, ≤60 sn oranı ve
    kare bazında (test, en yakın eğitim, imzalı fark) çiftleri.
    """
    egitim_oturumlari = {o.oturum for o in bolme["egitim"]}
    ortak_oran = float(np.mean([o.oturum in egitim_oturumlari for o in bolme["test"]]))
    ciftler = []
    for sinif in ayarlar.SINIFLAR:
        egitim = sorted((o for o in bolme["egitim"] if o.sinif == sinif and o.zaman is not None), key=_saniye)
        if not egitim:
            continue
        anlar = np.array([_saniye(o) for o in egitim])
        for ornek in bolme["test"]:
            if ornek.sinif != sinif or ornek.zaman is None:
                continue
            konum = int(np.searchsorted(anlar, _saniye(ornek)))
            adaylar = [k for k in (konum - 1, konum) if 0 <= k < len(anlar)]
            en_yakin = min(adaylar, key=lambda k: abs(anlar[k] - _saniye(ornek)))
            ciftler.append((ornek, egitim[en_yakin], _saniye(ornek) - float(anlar[en_yakin])))
    farklar = np.abs([fark for _, _, fark in ciftler])
    return {
        "test_kare": len(bolme["test"]),
        "test_oturumu_egitimde_orani": ortak_oran,
        "zaman_farki_medyan_sn": float(np.median(farklar)),
        "zaman_farki_ceyrekler_sn": [float(d) for d in np.percentile(farklar, [25, 75])],
        "zaman_farki_60sn_orani": float((farklar <= 60).mean()),
        "zaman_farki_5dk_orani": float((farklar <= 300).mean()),
    }, ciftler


def cift_sec(ciftler, adet=CIFT_SAYISI):
    """Aynı oturumdan, en kısa arayla çekilmiş kare çiftleri; her sınıftan en çok bir çift."""
    en_iyi = {}
    for test, egitim, fark in ciftler:
        if test.oturum != egitim.oturum or fark == 0:
            continue
        if test.sinif not in en_iyi or abs(fark) < abs(en_iyi[test.sinif][2]):
            en_iyi[test.sinif] = (test, egitim, fark)
    return sorted(en_iyi.values(), key=lambda cift: (abs(cift[2]), cift[0].etiket))[:adet]


def _kucuk(yol):
    with Image.open(yol) as goruntu:
        goruntu.draft("RGB", (768, 512))
        return goruntu.convert("RGB").resize((480, 320), Image.Resampling.BILINEAR)


def sekil_komsu_kareler(secilen, hizli):
    """Her çift yan yana: solda eğitime, sağda teste düşen kare; başlıkta zaman farkı."""
    import matplotlib.pyplot as plt

    cizim.stil()
    oranlar = []
    for sira in range(len(secilen)):
        oranlar += ([0.12] if sira else []) + [1, 1]
    sekil, eksenler = plt.subplots(1, len(oranlar), figsize=(4.3 * len(secilen), 1.9),
                                   gridspec_kw={"width_ratios": oranlar, "wspace": 0.04})
    for eksen in eksenler:
        eksen.axis("off")
    cift_eksenleri = [eksen for eksen, oran in zip(eksenler, oranlar) if oran == 1]
    for sira, (test, egitim, fark) in enumerate(secilen):
        sol, sag = cift_eksenleri[2 * sira], cift_eksenleri[2 * sira + 1]
        sol.imshow(_kucuk(egitim.yol))
        sol.set_title(f"{test.sinif} — eğitim", fontsize=8)
        sag.imshow(_kucuk(test.yol))
        sag.set_title(f"test ({abs(fark):.0f} sn {'sonra' if fark > 0 else 'önce'})", fontsize=8)
    return cizim.kaydet(sekil, "a02_komsu_kareler", hizli)


def govde(hizli, yeniden):
    bolme = ortak.hizli_bolme(veri.bolme("rastgele"), hizli)
    olculer, ciftler = sizinti_olculeri(bolme)
    secilen = cift_sec(ciftler)
    sekil = sekil_komsu_kareler(secilen, hizli)

    modeller, satirlar = {}, []
    for model_adi in MODELLER:
        yol, gecmis = ortak.tek_model("rastgele", model_adi, bolme, ONISLEME, hizli, yeniden)
        test = ortak.test_degerlendir(yol, bolme["test"])
        modeller[model_adi] = {"agirlik": yol.name, "egitim": ortak.gecmis_ozeti(gecmis), "test": test}
        satirlar.append([ortak.MODEL_ADI[model_adi], yuzde(test["dogruluk"]), tr(test["macro_f1"])])
        print(f"{model_adi}: rastgele bölme test doğruluk {test['dogruluk']:.3f}, macro-F1 {test['macro_f1']:.3f}",
              flush=True)

    ceyrek = olculer["zaman_farki_ceyrekler_sn"]
    sizinti_satirlari = [
        ["Test karesi", olculer["test_kare"]],
        ["Oturumu eğitim kümesinde de bulunan test karesi", yuzde(olculer["test_oturumu_egitimde_orani"])],
        ["Aynı sınıftaki en yakın eğitim karesine zaman farkı (medyan)",
         f"{olculer['zaman_farki_medyan_sn']:.0f} sn"],
        ["Zaman farkı, çeyrekler arası aralık", f"{ceyrek[0]:.0f}–{ceyrek[1]:.0f} sn"],
        ["En yakın eğitim karesi ≤ 60 sn uzakta olan test karesi", yuzde(olculer["zaman_farki_60sn_orani"])],
        ["En yakın eğitim karesi ≤ 5 dk uzakta olan test karesi", yuzde(olculer["zaman_farki_5dk_orani"])],
    ]
    ayar = {"onisleme": ONISLEME.sozluk(), "modeller": list(MODELLER), "tohum": ayarlar.TOHUM,
            "bolme": "rastgele (kare bazlı, sınıfa göre katmanlı)",
            "kare": {parca: len(bolme[parca]) for parca in veri.PARCALAR}}
    sonuc = {
        "modeller": modeller,
        "sizinti": olculer,
        "secilen_ciftler": [{"sinif": test.sinif, "oturum": test.oturum, "test": veri.goreli(test.yol),
                             "egitim": veri.goreli(egitim.yol), "zaman_farki_sn": fark}
                            for test, egitim, fark in secilen],
        "sekiller": [sekil.name],
    }
    rapor = {
        "tablo": md_tablo(["Model", "Rastgele bölme: test doğruluğu", "Macro-F1"], satirlar),
        "sizinti_tablosu": md_tablo(["Ölçü", "Değer"], sizinti_satirlari),
        "sizinti_metni": (
            f"Rastgele bölmede test karelerinin {yuzde(olculer['test_oturumu_egitimde_orani'])} kadarının "
            f"oturumu eğitim kümesinde de vardır; bir test karesi, aynı sınıftaki en yakın eğitim karesinden "
            f"medyan {olculer['zaman_farki_medyan_sn']:.0f} saniye uzaktadır "
            f"({yuzde(olculer['zaman_farki_60sn_orani'])} kadarı en çok 60 saniye)."),
        "test_oturumu_egitimde_yuzde": yuzde(olculer["test_oturumu_egitimde_orani"]),
        "zaman_farki_medyan_sn": f"{olculer['zaman_farki_medyan_sn']:.0f}",
        "zaman_farki_60sn_yuzde": yuzde(olculer["zaman_farki_60sn_orani"]),
    }
    for model_adi in MODELLER:
        rapor[f"{model_adi}_dogruluk"] = yuzde(modeller[model_adi]["test"]["dogruluk"])
        rapor[f"{model_adi}_macro_f1"] = tr(modeller[model_adi]["test"]["macro_f1"])
    return ayar, sonuc, rapor


if __name__ == "__main__":
    asama.calistir(ASAMA, govde, "Rastgele kare bölmesiyle veri sızıntısı")
