"""A03 — Temel ESA modelleri: oturum bazlı bölmede basit CNN, MobileNetV2 ve EfficientNet-B0 (tam kare, 224 px).

Her model oturum bölmesinin eğitim/doğrulama kümesiyle eğitilip test kümesinde ölçülür; ayrıca oturum
bazlı 3 katlamalı ÇD yapılır. Rastgele bölme sütunu A02'nin sonucundan okunur (yoksa "–").

Ürünler: ağırlıklar oturum_tam_224_<model>.pth (+ .json eğitim geçmişi); katlamalar
katlamalar/oturum_tam_224/<model>_k<N>.json; şekiller a03_karisiklik.png, a03_egitim_egrileri.png.
A04, A05 ve A06 bu ürünleri yeniden eğitmeden kullanır.
Kullanım (çalışma klasörü fdm_v2/):  python -m asamalar.a03_temel_esa [--hizli] [--yeniden]
"""
from asamalar import esa_ortak as ortak
from fdm import asama, ayarlar, cizim, egitim, veri
from fdm.degerlendirme import md_tablo, tr, yuzde

ASAMA = "a03_temel_esa"
MODELLER = ("basit_cnn", "mobilenet_v2", "efficientnet_b0")
ONISLEME = ayarlar.TAM_224
BOLME = "oturum"


def sekil_karisiklik(modeller, hizli):
    import matplotlib.pyplot as plt

    cizim.stil()
    sekil, eksenler = plt.subplots(1, len(modeller), figsize=(5.4 * len(modeller), 4.9))
    for eksen, (model_adi, kayit) in zip(eksenler, modeller.items()):
        test = kayit["test"]
        cizim.karisiklik_matrisi(test["karisiklik"], eksen=eksen,
                                 baslik=f"{ortak.MODEL_ADI[model_adi]}\nmacro-F1 {tr(test['macro_f1'])}")
    for eksen in eksenler:
        eksen.tick_params(axis="x", labelrotation=25)
        for metin in eksen.get_xticklabels():
            metin.set_horizontalalignment("right")
    for eksen in eksenler[1:]:
        eksen.set_ylabel("")
    sekil.tight_layout()
    return cizim.kaydet(sekil, "a03_karisiklik", hizli)


def sekil_egitim_egrileri(gecmisler, hizli):
    """Model başına bir satır: kayıp, doğruluk, macro-F1 (noktalı çizgi: ince ayar başlangıcı; kesikli: en iyi epok)."""
    import matplotlib.pyplot as plt

    cizim.stil()
    sekil, eksenler = plt.subplots(len(gecmisler), 3, figsize=(12.5, 2.9 * len(gecmisler)), squeeze=False)
    for satir, (model_adi, gecmis) in zip(eksenler, gecmisler.items()):
        cizim.egitim_egrisi(gecmis, ortak.MODEL_ADI[model_adi], eksenler=satir)
    sekil.tight_layout()
    return cizim.kaydet(sekil, "a03_egitim_egrileri", hizli)


def govde(hizli, yeniden):
    bolme = ortak.hizli_bolme(veri.bolme(BOLME), hizli)
    katlamalar = veri.katlamalar(BOLME)
    etiket = ortak.katlama_etiketi(BOLME, ONISLEME)
    rastgele = (asama.sonuc_oku("a02_sizinti", hizli) or {}).get("sonuc", {}).get("modeller", {})

    modeller, gecmisler = {}, {}
    for model_adi in MODELLER:
        yol, gecmis = ortak.tek_model(BOLME, model_adi, bolme, ONISLEME, hizli, yeniden)
        test = ortak.test_degerlendir(yol, bolme["test"])
        print(f"{model_adi}: oturum bölmesi test doğruluk {test['dogruluk']:.3f}, macro-F1 {test['macro_f1']:.3f}",
              flush=True)
        egitim.katlamali_calistir(model_adi, katlamalar, ONISLEME, etiket, hizli=hizli, yeniden=yeniden)
        cd = ortak.cd_ozeti(ortak.cd_oku(etiket, model_adi, hizli))
        print(f"{model_adi}: oturum ÇD macro-F1 {cd['macro_f1_ort']:.3f} ± {cd['macro_f1_std']:.3f}", flush=True)
        gecmisler[model_adi] = gecmis
        modeller[model_adi] = {"agirlik": yol.name, "egitim": ortak.gecmis_ozeti(gecmis), "test": test, "cd": cd,
                               "rastgele_test": rastgele.get(model_adi, {}).get("test")}

    sekiller = [sekil_karisiklik(modeller, hizli), sekil_egitim_egrileri(gecmisler, hizli)]

    test_cd, sinif_f1 = [], []
    for model_adi, kayit in modeller.items():
        ad = ortak.MODEL_ADI[model_adi]
        test_cd.append([ad, ortak.f1_dogruluk(kayit["rastgele_test"]), ortak.f1_dogruluk(kayit["test"]),
                        ortak.ort_std(kayit["cd"])])
        sinif_f1.append([ad, "Test", *ortak.sinif_f1_hucreleri(kayit["test"]["sinif_f1"]),
                         tr(kayit["test"]["macro_f1"])])
        sinif_f1.append(["", "ÇD (birleşik)", *ortak.sinif_f1_hucreleri(kayit["cd"]["birlesik"]["sinif_f1"]),
                         tr(kayit["cd"]["birlesik"]["macro_f1"])])

    ayar = {"onisleme": ONISLEME.sozluk(), "modeller": list(MODELLER), "tohum": ayarlar.TOHUM,
            "bolme": BOLME, "katlama_etiketi": etiket, "katlama_sayisi": len(katlamalar),
            "kare": {parca: len(bolme[parca]) for parca in veri.PARCALAR},
            "not": "ÇD std'si katlamalar arası (ddof=0); katlama N'in eğitim tohumu tohum + N."}
    sonuc = {"modeller": modeller, "katlama_etiketi": etiket, "sekiller": [yol.name for yol in sekiller]}
    en_iyi = max(modeller, key=lambda m: modeller[m]["cd"]["macro_f1_ort"])
    rapor = {
        "test_cd_tablosu": md_tablo(
            ["Model", "Rastgele bölme, test: macro-F1 (doğruluk)", "Oturum bölmesi, test: macro-F1 (doğruluk)",
             f"Oturum ÇD macro-F1 (ort ± std, {len(modeller[en_iyi]['cd']['katlama_macro_f1'])} katlama)"], test_cd),
        "sinif_f1_tablosu": md_tablo(["Model", "Değerlendirme", *ayarlar.SINIFLAR, "Macro-F1"], sinif_f1,
                                     ["l", "l"] + ["r"] * (ayarlar.SINIF_SAYISI + 1)),
        "en_iyi_model": ortak.MODEL_ADI[en_iyi],
        "en_iyi_cd_macro_f1": ortak.ort_std(modeller[en_iyi]["cd"]),
        "test_kare": len(bolme["test"]),
        "test_oturum": modeller[en_iyi]["test"]["oturum_sayisi"],
    }
    for model_adi, kayit in modeller.items():
        rapor[f"{model_adi}_test_macro_f1"] = tr(kayit["test"]["macro_f1"])
        rapor[f"{model_adi}_test_dogruluk"] = yuzde(kayit["test"]["dogruluk"])
        rapor[f"{model_adi}_cd_macro_f1"] = ortak.ort_std(kayit["cd"])
    return ayar, sonuc, rapor


if __name__ == "__main__":
    asama.calistir(ASAMA, govde, "Oturum bölmesinde temel ESA modelleri: test + 3 katlamalı ÇD")
