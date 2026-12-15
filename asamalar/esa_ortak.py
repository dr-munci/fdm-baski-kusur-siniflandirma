"""A02–A07 (ESA hattı) aşamalarının ortak akışı: adlandırma, tek model eğitimi, test değerlendirmesi,
ÇD özeti, gün etkisi ve tablo hücreleri.

Çekirdek mantığı (eğitim, metrik, bootstrap) burada yinelenmez; yalnızca aşamalar arasında paylaşılan
akış ve ad kuralları tutulur. Ad kuralları (arayüz ve sonraki aşamalar bunlara dayanır):

    ağırlık           ciktilar/agirliklar/<bölme>_<onisleme.ad>_<model>.pth   ör. oturum_tam_224_efficientnet_b0.pth
    eğitim geçmişi    aynı adla .json
    katlama etiketi   <bölme>_<onisleme.ad>                                   ör. oturum_tam_224, oturum_bant_nesne_224x560
    katlama dosyası   ciktilar/katlamalar/<etiket>/<model>_k<N>.json

Hızlı kipte aynı adlar ciktilar/hizli/ altında kullanılır.
"""
from collections import Counter

import numpy as np

from fdm import asama, ayarlar, degerlendirme, egitim, veri
from fdm import onisleme as _oi
from fdm.degerlendirme import tr, yuzde

MODEL_ADI = {
    "basit_cnn": "Basit CNN (sıfırdan)",
    "mobilenet_v2": "MobileNetV2",
    "efficientnet_b0": "EfficientNet-B0",
    "resnet50": "ResNet50",
    "convnext_tiny": "ConvNeXt-Tiny",
}
ONISLEME_ADI = {
    ayarlar.TAM_224.ad: "Tam kare (224×224)",
    ayarlar.TAM_384.ad: "Tam kare (384×384)",
    ayarlar.BANT.ad: "Parça bandı (224×560)",
    ayarlar.BANT_KAFA.ad: "Parça bandı + kafa maskesi",
    ayarlar.BANT_NESNE.ad: "Parça bandı + nesne maskesi",
}
# Hızlı kipte her oturumdan alınan kare sayısı (egitim.katlamali_calistir'ın hızlı alt kümesiyle aynı:
# önbelleğe alınan kareler tek bölme ve katlamalar arasında ortak kalır).
HIZLI_OTURUM_BASINA = 3
YOK = "–"


# --- Adlar -----------------------------------------------------------------------------------

def agirlik_adi(bolme_adi, onisleme, model_adi):
    return f"{bolme_adi}_{onisleme.ad}_{model_adi}.pth"


def katlama_etiketi(bolme_adi, onisleme):
    return f"{bolme_adi}_{onisleme.ad}"


def hizli_bolme(bolme, hizli):
    """Hızlı kipte her kümeden oturum başına birkaç kare; değilse bölmenin kendisi."""
    if not hizli:
        return bolme
    return {parca: veri.alt_kume(bolme[parca], HIZLI_OTURUM_BASINA) for parca in veri.PARCALAR}


def hizli_ornekler(ornekler, hizli):
    """Hızlı kipte kullanılan tüm kareler (tek bölme ve katlamaların hızlı alt kümelerinin birleşimi)."""
    return veri.alt_kume(ornekler, HIZLI_OTURUM_BASINA) if hizli else list(ornekler)


# --- Eğitim ve değerlendirme -----------------------------------------------------------------

def onbellegi_hazirla(ornekler, *onislemeler):
    """Ön işlenmiş görüntüleri eğitimden önce diske yazar; nesne maskesi için yüklenen SAM'i GPU'dan atar."""
    for onisleme in onislemeler:
        _oi.onbellek_hazirla(ornekler, onisleme)
    if any(onisleme.nesne_maskesi for onisleme in onislemeler):
        from fdm import nesne

        nesne.bellegi_bosalt()


def tek_model(bolme_adi, model_adi, bolme, onisleme, hizli, yeniden=False, yalniz_oku=False, parti=None):
    """Bir modeli bölmenin eğitim/doğrulama kümesiyle eğitir; (ağırlık yolu, eğitim geçmişi) döner.

    Ağırlık ve geçmişi diskte varsa eğitim atlanır (yeniden=True ya da hızlı kipte baştan eğitilir).
    yalniz_oku=True: başka bir aşamanın ürünü; hiçbir zaman eğitilmez, yoksa FileNotFoundError.
    """
    yol = asama.agirlik_yolu(agirlik_adi(bolme_adi, onisleme, model_adi), hizli)
    gecmis_yolu = yol.with_suffix(".json")
    hazir = yol.exists() and gecmis_yolu.exists()
    if yalniz_oku:
        if not hazir:
            raise FileNotFoundError(f"Ağırlık yok: {yol} (önce onu üreten aşamayı çalıştırın)")
    elif hazir and not (yeniden or hizli):
        print(f"{yol.name} kayıtlı, eğitim atlanıyor.", flush=True)
    else:
        print(f"\n=== {bolme_adi} bölmesi | {model_adi} | {onisleme.ad} ===", flush=True)
        egitim.egit(model_adi, bolme["egitim"], bolme["dogrulama"], onisleme, cikti_yolu=yol, hizli=hizli,
                    parti=parti)
    return yol, veri.json_oku(gecmis_yolu)


def gecmis_ozeti(gecmis):
    """Eğitim geçmişinin sonuç dosyasına yazılan kısa özeti (eğriler ağırlığın yanındaki .json'da)."""
    return {"epok_sayisi": len(gecmis["egitim_kayip"]), "en_iyi_epok": gecmis["en_iyi_epok"],
            "en_iyi_dogrulama_kayip": gecmis["en_iyi_dogrulama_kayip"],
            "en_iyi_dogrulama_f1": gecmis["en_iyi_dogrulama_f1"], "sure_sn": gecmis["sure_sn"]}


def tahmin_metrikleri(ornekler, y_tahmin):
    """Kare düzeyi metrikler + 4 sınıf macro-F1 + oturum doğruluğu + ham etiketler (sonuç dosyası için)."""
    y_gercek = np.array([o.etiket for o in ornekler])
    y_tahmin = np.asarray(y_tahmin)
    olcum = degerlendirme.metrikler(y_gercek, y_tahmin)
    olcum["macro_f1_4"] = degerlendirme.macro_f1(degerlendirme.dort_sinifa_esle(y_gercek),
                                                 degerlendirme.dort_sinifa_esle(y_tahmin), len(ayarlar.DORT_SINIF))
    olcum["oturum_dogrulugu"] = degerlendirme.oturum_dogrulugu(y_gercek, y_tahmin, [o.oturum for o in ornekler])
    olcum["oturum_sayisi"] = len({o.oturum for o in ornekler})
    olcum["y_gercek"] = y_gercek.tolist()
    olcum["y_tahmin"] = y_tahmin.tolist()
    return olcum


def test_degerlendir(agirlik_yolu, test):
    """Kayıtlı modeli test karelerinde ölçer (tahmin_metrikleri sözlüğü)."""
    olasilik = egitim.tahmin_et(agirlik_yolu, test)
    return tahmin_metrikleri(test, olasilik.argmax(axis=1))


# --- Çapraz doğrulama ------------------------------------------------------------------------

def cd_oku(etiket, model_adi, hizli):
    """Bir etiketin birleşik katlama sonucu (degerlendirme.katlamalari_birlestir); dosya yoksa None."""
    try:
        return degerlendirme.katlamalari_birlestir(etiket, model_adi, hizli)
    except FileNotFoundError:
        return None


def cd_ozeti(birlesik):
    """Birleşik katlama sonucundan katlama bazında macro-F1/doğruluk (ort, std) ve birleşik metrikler.

    Std katlamalar arası (ddof=0). `birlesik`: tüm katlamaların test tahminleri tek kümede.
    """
    numaralar = sorted(set(np.asarray(birlesik["katlama"]).tolist()))
    f1ler, dogruluklar = [], []
    for numara in numaralar:
        secim = np.asarray(birlesik["katlama"]) == numara
        y_gercek, y_tahmin = np.asarray(birlesik["y_gercek"])[secim], np.asarray(birlesik["y_tahmin"])[secim]
        f1ler.append(degerlendirme.macro_f1(y_gercek, y_tahmin))
        dogruluklar.append(float((y_gercek == y_tahmin).mean()))
    tum = degerlendirme.metrikler(birlesik["y_gercek"], birlesik["y_tahmin"])
    return {
        "katlama_sayisi": len(numaralar),
        "katlama_macro_f1": f1ler, "macro_f1_ort": float(np.mean(f1ler)), "macro_f1_std": float(np.std(f1ler)),
        "katlama_dogruluk": dogruluklar, "dogruluk_ort": float(np.mean(dogruluklar)),
        "dogruluk_std": float(np.std(dogruluklar)),
        "birlesik": {anahtar: tum[anahtar] for anahtar in ("dogruluk", "macro_f1", "sinif_f1", "karisiklik", "kare")},
    }


def gun_etkisi(birlesik, katlamalar):
    """ÇD test karelerini "görülmüş gün" / "yeni gün" diye ayırıp doğruluklarını verir.

    Görülmüş gün: karenin sınıfından, aynı gün çekilmiş başka bir oturum o katlamada modelin gördüğü
    veride (eğitim + doğrulama) var. Yeni gün: yok; model o sınıfı o günün çekim düzeninde hiç görmedi.
    Döner: {"gorulmus" | "yeni": {"dogru", "toplam", "dogruluk", "sinif": {sınıf: {"dogru", "toplam"}}}}.
    """
    gorulen = {k["katlama"]: {(o.etiket, o.gun) for parca in ("egitim", "dogrulama") for o in k[parca]}
               for k in katlamalar}
    sayim = {grup: Counter() for grup in ("gorulmus", "yeni")}
    for gercek, tahmin, gun, numara in zip(birlesik["y_gercek"], birlesik["y_tahmin"], birlesik["gunler"],
                                           birlesik["katlama"]):
        grup = "gorulmus" if (int(gercek), str(gun)) in gorulen[int(numara)] else "yeni"
        sayim[grup][(int(gercek), "toplam")] += 1
        sayim[grup][(int(gercek), "dogru")] += int(gercek == tahmin)
    sonuc = {}
    for grup, sayac in sayim.items():
        sinif = {ad: {"dogru": sayac[(i, "dogru")], "toplam": sayac[(i, "toplam")]}
                 for i, ad in enumerate(ayarlar.SINIFLAR)}
        dogru = sum(s["dogru"] for s in sinif.values())
        toplam = sum(s["toplam"] for s in sinif.values())
        sonuc[grup] = {"dogru": dogru, "toplam": toplam, "dogruluk": dogru / toplam if toplam else None,
                       "sinif": sinif}
    return sonuc


# --- Tablo hücreleri -------------------------------------------------------------------------

def ort_std(ozet, anahtar="macro_f1"):
    """ÇD özeti -> "0,612 ± 0,034"; özet yoksa "–"."""
    if not ozet:
        return YOK
    return f"{tr(ozet[f'{anahtar}_ort'])} ± {tr(ozet[f'{anahtar}_std'])}"


def f1_dogruluk(olcum):
    """Metrik sözlüğü -> "0,612 (%65,3)" (macro-F1 ve doğruluk); yoksa "–"."""
    if not olcum:
        return YOK
    return f"{tr(olcum['macro_f1'])} ({yuzde(olcum['dogruluk'])})"


def isaretli(deger, basamak=3):
    """İşaretli Türkçe ondalık: isaretli(0.012) -> "+0,012", isaretli(-0.034) -> "−0,034"."""
    return f"{deger:+.{basamak}f}".replace(".", ",").replace("-", "−")


def oran_hucresi(dogru, toplam):
    """"%65,3 (123/188)"; toplam 0 ise "–"."""
    if not toplam:
        return YOK
    return f"{yuzde(dogru / toplam)} ({dogru}/{toplam})"


def sinif_f1_hucreleri(sinif_f1, basamak=2):
    return [tr(sinif_f1[sinif], basamak) for sinif in ayarlar.SINIFLAR]
