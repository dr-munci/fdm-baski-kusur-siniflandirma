"""A05 — Kısa yol analizi: model kusura mı, çekim düzenine mi bakıyor? (A03'ün ürünleri üzerinde; eğitim yok)

1. Gün etkisi: oturum ÇD'de her test karesi için, sınıfından aynı gün çekilmiş bir oturumun o katlamada
   modelin gördüğü veride (eğitim + doğrulama) bulunup bulunmadığına bakılır; görülmüş gün / yeni gün
   doğruluğu toplamda ve sınıf bazında verilir.
2. Gri ton testi: oturum bölmesinin test kareleri gri tonlamaya çevrilince macro-F1 ve sınıf F1'i
   (MobileNetV2, EfficientNet-B0). Filament rengi oturuma bağlı olduğundan büyük düşüş renk ezberidir.
3. Grad-CAM: her sınıftan bir test karesi (a05_gradcam.png) ve ısı haritası enerjisinin karenin üst
   %30'una (yalnızca baskı kafası; parça bu bantta yok) düşen oranı. Eşit dağılmış dikkat %30 verir.

Girdi: ağırlıklar oturum_tam_224_<model>.pth ve katlamalar/oturum_tam_224/ (a03_temel_esa).
Kullanım (çalışma klasörü fdm_v2/):  python -m asamalar.a05_kisa_yol [--hizli]
"""
import numpy as np
import torch
from PIL import Image
from torchvision import transforms

from asamalar import esa_ortak as ortak
from fdm import asama, ayarlar, cizim, degerlendirme, egitim, gradcam, veri
from fdm import onisleme as _oi
from fdm.degerlendirme import md_tablo, tr, yuzde

ASAMA = "a05_kisa_yol"
BOLME = "oturum"
ONISLEME = ayarlar.TAM_224
ANA_MODEL = "efficientnet_b0"
GRI_MODELLER = ("mobilenet_v2", "efficientnet_b0")
UST_BANT = ayarlar.PARCA_BANDI[1]  # karenin bu oranın üstünde kalan kısmı baskı kafasıdır


def gun_tablosu(etki):
    satirlar = []
    for sinif in ayarlar.SINIFLAR:
        g, y = etki["gorulmus"]["sinif"][sinif], etki["yeni"]["sinif"][sinif]
        satirlar.append([sinif, ortak.oran_hucresi(g["dogru"], g["toplam"]), ortak.oran_hucresi(y["dogru"], y["toplam"])])
    satirlar.append(["**Toplam**", *(f"**{ortak.oran_hucresi(etki[grup]['dogru'], etki[grup]['toplam'])}**"
                                     for grup in ("gorulmus", "yeni"))])
    return md_tablo(["Sınıf", "Görülmüş gün: doğruluk (doğru/kare)", "Yeni gün: doğruluk (doğru/kare)"], satirlar)


def gri_ton_testi(model, test):
    """Renkli ve gri tonlamalı test karelerinde metrikler (aynı model, aynı kareler)."""
    gri = transforms.Compose([transforms.Grayscale(num_output_channels=3), veri.donusumler(ONISLEME)[1]])
    y_gercek = [o.etiket for o in test]
    sonuc = {}
    for ad, donusum in (("renkli", None), ("gri", gri)):
        tahmin = egitim.olasilik_hesapla(model, test, ONISLEME, donusum=donusum).argmax(axis=1)
        olcum = degerlendirme.metrikler(y_gercek, tahmin)
        sonuc[ad] = {anahtar: olcum[anahtar] for anahtar in ("dogruluk", "macro_f1", "sinif_f1")}
    sonuc["macro_f1_farki"] = sonuc["gri"]["macro_f1"] - sonuc["renkli"]["macro_f1"]
    return sonuc


def gri_ton_tablosu(gri):
    satirlar = []
    for model_adi, kayit in gri.items():
        for ad, anahtar in (("Renkli", "renkli"), ("Gri ton", "gri")):
            satirlar.append([ortak.MODEL_ADI[model_adi] if anahtar == "renkli" else "", ad,
                             tr(kayit[anahtar]["macro_f1"]), *ortak.sinif_f1_hucreleri(kayit[anahtar]["sinif_f1"])])
        fark = [kayit["gri"]["sinif_f1"][s] - kayit["renkli"]["sinif_f1"][s] for s in ayarlar.SINIFLAR]
        satirlar.append(["", "Fark", ortak.isaretli(kayit["macro_f1_farki"]),
                         *(ortak.isaretli(d, 2) for d in fark)])
    return md_tablo(["Model", "Test girişi", "Macro-F1", *ayarlar.SINIFLAR], satirlar,
                    ["l", "l"] + ["r"] * (ayarlar.SINIF_SAYISI + 1))


def ust_bant_orani(model, model_adi, test):
    """Grad-CAM enerjisinin (tahmin edilen sınıf için) karenin üst bandına düşen oranı: ortalama ve sınıf bazında."""
    cihaz = next(model.parameters()).device
    oranlar = {sinif: [] for sinif in ayarlar.SINIFLAR}
    for ornek in test:
        girdi = gradcam.tensore_cevir(_oi.yukle(ornek.yol, ONISLEME)).to(cihaz)
        with torch.no_grad():
            sinif = int(model(girdi).argmax(dim=1))
        harita = gradcam.harita_hesapla(model, model_adi, girdi, sinif)
        if harita.sum() <= 0:
            continue
        oranlar[ornek.sinif].append(float(harita[:round(harita.shape[0] * UST_BANT)].sum() / harita.sum()))
    tum = [oran for liste in oranlar.values() for oran in liste]
    return {"ortalama": float(np.mean(tum)), "medyan": float(np.median(tum)), "kare": len(tum),
            "alan_payi": UST_BANT,
            "sinif": {sinif: (float(np.mean(liste)) if liste else None) for sinif, liste in oranlar.items()}}


def sekil_gradcam(model, model_adi, test, hizli):
    """Her sınıftan bir test karesi (sınıfın test karelerinin ortasındaki): orijinale bindirilmiş Grad-CAM."""
    import matplotlib.pyplot as plt

    cizim.stil()
    sekil, eksenler = plt.subplots(1, ayarlar.SINIF_SAYISI, figsize=(3.0 * ayarlar.SINIF_SAYISI, 2.5))
    secilen = []
    for eksen, sinif in zip(eksenler, ayarlar.SINIFLAR):
        kareler = sorted((o for o in test if o.sinif == sinif), key=lambda o: o.yol)
        eksen.axis("off")
        if not kareler:
            continue
        ornek = kareler[len(kareler) // 2]
        with Image.open(ornek.yol) as orijinal:
            bindirme, olasilik, tahmin = gradcam.acikla(model, model_adi, orijinal, ONISLEME)
        eksen.imshow(bindirme)
        # Kesikli çizginin üstü yalnızca baskı kafası
        eksen.axhline(UST_BANT * bindirme.height, color="white", linestyle="--", linewidth=1)
        dogru = tahmin == ornek.etiket
        eksen.set_title(f"gerçek: {sinif}\ntahmin: {ayarlar.SINIFLAR[tahmin]} ({yuzde(float(olasilik[tahmin]), 0)})",
                        fontsize=8, color="#2e7d4f" if dogru else "#b8514e")
        secilen.append({"sinif": sinif, "yol": veri.goreli(ornek.yol), "tahmin": ayarlar.SINIFLAR[tahmin],
                        "olasilik": float(olasilik[tahmin])})
    sekil.tight_layout()
    return cizim.kaydet(sekil, "a05_gradcam", hizli), secilen


def govde(hizli, yeniden):
    # Bu aşamanın kendi ara ürünü yok: her şey A03'ün ağırlık ve katlama dosyalarından hesaplanır.
    katlamalar = veri.katlamalar(BOLME)
    etiket = ortak.katlama_etiketi(BOLME, ONISLEME)
    test = ortak.hizli_bolme(veri.bolme(BOLME), hizli)["test"]

    # 1. Gün etkisi (ÇD)
    gun = {}
    for model_adi in ("basit_cnn", "mobilenet_v2", ANA_MODEL):
        birlesik = ortak.cd_oku(etiket, model_adi, hizli)
        if birlesik is None:
            if model_adi == ANA_MODEL:
                raise FileNotFoundError(f"{etiket}/{ANA_MODEL} katlama sonucu yok; önce a03_temel_esa çalıştırın.")
            continue
        gun[model_adi] = ortak.gun_etkisi(birlesik, katlamalar)
    etki = gun[ANA_MODEL]
    print(f"Gün etkisi ({ANA_MODEL}): görülmüş gün {yuzde(etki['gorulmus']['dogruluk'])} "
          f"({etki['gorulmus']['toplam']} kare), yeni gün {yuzde(etki['yeni']['dogruluk'])} "
          f"({etki['yeni']['toplam']} kare)", flush=True)

    # 2. Gri ton testi ve 3. Grad-CAM (oturum bölmesi test kümesi)
    gri, ust_bant, sekil, secilen = {}, {}, None, []
    for model_adi in GRI_MODELLER:
        yol, _ = ortak.tek_model(BOLME, model_adi, None, ONISLEME, hizli, yalniz_oku=True)
        model, _, _ = egitim.model_yukle(yol)
        gri[model_adi] = gri_ton_testi(model, test)
        ust_bant[model_adi] = ust_bant_orani(model, model_adi, test)
        print(f"{model_adi}: macro-F1 renkli {gri[model_adi]['renkli']['macro_f1']:.3f}, "
              f"gri {gri[model_adi]['gri']['macro_f1']:.3f}; üst bant dikkat oranı "
              f"{ust_bant[model_adi]['ortalama']:.3f}", flush=True)
        if model_adi == ANA_MODEL:
            sekil, secilen = sekil_gradcam(model, model_adi, test, hizli)
        del model

    fark = (etki["gorulmus"]["dogruluk"] - etki["yeni"]["dogruluk"]
            if None not in (etki["gorulmus"]["dogruluk"], etki["yeni"]["dogruluk"]) else None)
    ana_bant = ust_bant[ANA_MODEL]
    ayar = {"bolme": BOLME, "onisleme": ONISLEME.sozluk(), "katlama_etiketi": etiket, "ana_model": ANA_MODEL,
            "gri_modeller": list(GRI_MODELLER), "ust_bant": UST_BANT, "test_kare": len(test),
            "not": "Görülmüş gün: sınıfın aynı gün çekilmiş bir oturumu katlamanın eğitim + doğrulama verisinde var. "
                   "Grad-CAM tahmin edilen sınıf için, son evrişim bloğunda hesaplanır."}
    sonuc = {"gun_etkisi": gun, "gri_ton": gri, "ust_bant_dikkat": ust_bant, "gradcam_ornekleri": secilen,
             "sekiller": [sekil.name]}
    rapor = {
        "gun_tablosu": gun_tablosu(etki),
        "gri_ton_tablosu": gri_ton_tablosu(gri),
        "ust_bant_dikkat_orani": yuzde(ana_bant["ortalama"]),
        "ust_bant_dikkat_metni": (
            f"{ortak.MODEL_ADI[ANA_MODEL]} için Grad-CAM enerjisinin ortalama {yuzde(ana_bant['ortalama'])} kadarı "
            f"karenin üst {yuzde(UST_BANT, 0)} bandına (yalnızca baskı kafası) düşer "
            f"({ana_bant['kare']} test karesi; eşit dağılmış dikkat {yuzde(UST_BANT, 0)} verirdi)."),
        "ust_bant_dikkat_tablosu": md_tablo(
            ["Model", "Üst bant dikkat oranı (ort.)", *ayarlar.SINIFLAR],
            [[ortak.MODEL_ADI[m], yuzde(k["ortalama"]),
              *(yuzde(k["sinif"][s]) for s in ayarlar.SINIFLAR)] for m, k in ust_bant.items()]),
        "gorulmus_gun_dogruluk": yuzde(etki["gorulmus"]["dogruluk"]),
        "yeni_gun_dogruluk": yuzde(etki["yeni"]["dogruluk"]),
        "gun_farki_puan": ortak.YOK if fark is None else ortak.isaretli(100 * fark, 1),
        "gorulmus_gun_kare": etki["gorulmus"]["toplam"],
        "yeni_gun_kare": etki["yeni"]["toplam"],
    }
    for model_adi, kayit in gri.items():
        rapor[f"{model_adi}_renkli_macro_f1"] = tr(kayit["renkli"]["macro_f1"])
        rapor[f"{model_adi}_gri_macro_f1"] = tr(kayit["gri"]["macro_f1"])
    return ayar, sonuc, rapor


if __name__ == "__main__":
    asama.calistir(ASAMA, govde, "Kısa yol analizi: gün etkisi, gri ton testi, Grad-CAM")
