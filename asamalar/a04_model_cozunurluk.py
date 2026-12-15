"""A04 — Daha büyük model, daha yüksek çözünürlük: oturum bazlı 3 katlamalı ÇD.

Yeni eğitilenler: ResNet50 ve ConvNeXt-Tiny (224 px), EfficientNet-B0 (384 px). MobileNetV2 ve
EfficientNet-B0'ın 224 px ÇD sonuçları A03'ün katlama dosyalarından okunur (yeniden eğitilmez).
384 px'te parti boyutu PARTI_384'tür: EfficientNet-B0 ince ayarında ölçülen tepe GPU belleği 32'lik
partide ~4,5 GB, 16'lık partide ~2,7 GB (bfloat16 karışık hassasiyet). 8 GB'lık boş bir GPU'ya 32 sığdığı
için 224 px ile aynı parti boyutu korunur; GPU başka işle paylaşılıyorsa 16'ya düşürün.

Ürünler: katlamalar/oturum_tam_224/{resnet50,convnext_tiny}_k<N>.json,
katlamalar/oturum_tam_384/efficientnet_b0_k<N>.json.
Kullanım (çalışma klasörü fdm_v2/):  python -m asamalar.a04_model_cozunurluk [--hizli] [--yeniden]
"""
from asamalar import esa_ortak as ortak
from fdm import asama, ayarlar, egitim, modeller, veri
from fdm.degerlendirme import md_tablo

ASAMA = "a04_model_cozunurluk"
BOLME = "oturum"
PARTI_384 = ayarlar.PARTI
# (model, ön işleme, parti boyutu) — bu aşamada eğitilenler
EGITILEN = (
    ("resnet50", ayarlar.TAM_224, None),
    ("convnext_tiny", ayarlar.TAM_224, None),
    ("efficientnet_b0", ayarlar.TAM_384, PARTI_384),
)
# A03'te eğitilmiş, yalnızca okunanlar
OKUNAN = (("mobilenet_v2", ayarlar.TAM_224), ("efficientnet_b0", ayarlar.TAM_224))
SATIR_SIRASI = ("mobilenet_v2", "efficientnet_b0", "resnet50", "convnext_tiny")
COZUNURLUKLER = (ayarlar.TAM_224, ayarlar.TAM_384)


def parametre_milyon(model_adi):
    """Modelin toplam parametre sayısı (milyon)."""
    model = modeller.model_kur(model_adi, onegitimli=False)
    return sum(p.numel() for p in model.parameters()) / 1e6


def govde(hizli, yeniden):
    katlamalar = veri.katlamalar(BOLME)
    ozetler = {}  # (model, onisleme.ad) -> ÇD özeti ya da None

    for model_adi, onisleme in OKUNAN:
        etiket = ortak.katlama_etiketi(BOLME, onisleme)
        birlesik = ortak.cd_oku(etiket, model_adi, hizli)
        if birlesik is None:
            print(f"Uyarı: {etiket}/{model_adi} katlama sonucu yok (önce a03_temel_esa); tabloda '–' görünecek.",
                  flush=True)
        ozetler[(model_adi, onisleme.ad)] = ortak.cd_ozeti(birlesik) if birlesik else None

    for model_adi, onisleme, parti in EGITILEN:
        etiket = ortak.katlama_etiketi(BOLME, onisleme)
        ortak.onbellegi_hazirla(ortak.hizli_ornekler(veri.ornekler(), hizli), onisleme)
        egitim.katlamali_calistir(model_adi, katlamalar, onisleme, etiket, hizli=hizli, yeniden=yeniden, parti=parti)
        ozet = ortak.cd_ozeti(ortak.cd_oku(etiket, model_adi, hizli))
        ozet["parti"] = parti or ayarlar.PARTI
        ozetler[(model_adi, onisleme.ad)] = ozet
        print(f"{model_adi} {onisleme.ad}: oturum ÇD macro-F1 {ozet['macro_f1_ort']:.3f} ± {ozet['macro_f1_std']:.3f}",
              flush=True)

    satirlar, ham = [], {}
    for model_adi in SATIR_SIRASI:
        milyon = parametre_milyon(model_adi)
        ham[model_adi] = {"parametre_milyon": milyon,
                          **{onisleme.ad: ozetler.get((model_adi, onisleme.ad)) for onisleme in COZUNURLUKLER}}
        satirlar.append([ortak.MODEL_ADI[model_adi], f"{milyon:.1f} M".replace(".", ","),
                         *(ortak.ort_std(ozetler.get((model_adi, onisleme.ad))) for onisleme in COZUNURLUKLER)])

    ayar = {"bolme": BOLME, "katlama_sayisi": len(katlamalar), "tohum": ayarlar.TOHUM,
            "egitilen": [{"model": m, "onisleme": o.ad, "parti": p or ayarlar.PARTI,
                          "katlama_etiketi": ortak.katlama_etiketi(BOLME, o)} for m, o, p in EGITILEN],
            "okunan": [{"model": m, "onisleme": o.ad, "katlama_etiketi": ortak.katlama_etiketi(BOLME, o)}
                       for m, o in OKUNAN],
            "not": f"384 px'te parti boyutu {PARTI_384}; diğer hiperparametreler 224 px ile aynı. "
                   "Std katlamalar arası (ddof=0)."}
    sonuc = {"modeller": ham}
    en_iyi = max((anahtar for anahtar, ozet in ozetler.items() if ozet), key=lambda a: ozetler[a]["macro_f1_ort"])
    rapor = {
        "tablo": md_tablo(["Model", "Parametre", "224 px: ÇD macro-F1 (ort ± std)", "384 px: ÇD macro-F1 (ort ± std)"],
                          satirlar),
        "en_iyi": f"{ortak.MODEL_ADI[en_iyi[0]]}, {ortak.ONISLEME_ADI[en_iyi[1]]}",
        "en_iyi_cd_macro_f1": ortak.ort_std(ozetler[en_iyi]),
        "parti_384": PARTI_384,
    }
    return ayar, sonuc, rapor


if __name__ == "__main__":
    asama.calistir(ASAMA, govde, "Model büyüklüğü ve çözünürlük: oturum bazlı ÇD")
