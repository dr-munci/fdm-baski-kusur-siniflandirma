"""A07 — Gün bazlı değerlendirme (ESA): bir çekim günü tamamen dışarıda, 8 katlama, EfficientNet-B0.

Üç yapılandırma, her biri ayarlar.TOHUMLAR'daki iki tohumla (bölme aynı; ağırlık başlangıcı, karıştırma
ve artırma değişir): tam kare, tam kare + sınıf koşullu gün-çekişmeli eğitim (DANN), nesne maskesi
(BANT_NESNE). Sekiz günün katlama dışı tahminleri birleştirilir; güven aralıkları oturumlar yeniden
örneklenerek, yapılandırmalar arası farklar eşleştirilmiş bootstrap ile verilir.

Ürünler (katlama etiketleri; sonraki aşamalar degerlendirme.katlamalari_birlestir(etiket,
"efficientnet_b0") ile okur): gun_tam_t42, gun_tam_t1042, gun_dann_t42, gun_dann_t1042, gun_nesne_t42,
gun_nesne_t1042 -> katlamalar/<etiket>/efficientnet_b0_k<1..8>.json.
Hızlı kipte yalnızca ilk gün katlaması çalışır.
Kullanım (çalışma klasörü fdm_v2/):  python -m asamalar.a07_gun_bazli_esa [--hizli] [--yeniden]
"""
from asamalar import esa_ortak as ortak
from fdm import asama, ayarlar, degerlendirme, egitim, veri
from fdm.degerlendirme import ga_metni, md_tablo, tr, yuzde
from rapor.uret import BASLIK_SUTUNLARI

ASAMA = "a07_gun_bazli_esa"
MODEL = "efficientnet_b0"
# (kısa ad, tablo adı, ön işleme, DANN)
YAPILANDIRMALAR = (
    ("tam", "ESA: EfficientNet-B0, tam kare", ayarlar.TAM_224, False),
    ("dann", "ESA: EfficientNet-B0, tam kare + DANN", ayarlar.TAM_224, True),
    ("nesne", "ESA: EfficientNet-B0, nesne maskesi", ayarlar.BANT_NESNE, False),
)
TEMEL = "tam"


def etiket(kisa_ad, tohum):
    return f"gun_{kisa_ad}_t{tohum}"


def satir(ad, ozet, tohum_f1):
    """Başlık tablosu sütunları (rapor/uret.py BASLIK_SUTUNLARI sırası) + doğruluk + tohum başına macro-F1."""
    baslik = [
        ad, str(ozet["tohum_sayisi"]),
        f"{tr(ozet['macro_f1'])} [{ga_metni(ozet['macro_f1_ga'])}]",
        f"{tr(ozet['macro_f1_4'])} [{ga_metni(ozet['macro_f1_4_ga'])}]",
        tr(ozet["sinif_f1"]["Layer_shifting"], 2),
        f"{yuzde(ozet['oturum_dogrulugu'])} / {yuzde(ozet['oturum_dogrulugu_4'])}",
    ]
    return baslik, [*baslik, yuzde(ozet["dogruluk"]), " / ".join(tr(f1) for f1 in tohum_f1)]


def fark_maddesi(ad, temel_ad, fark5, fark4):
    """Eşleştirilmiş bootstrap sonucu -> Markdown maddesi."""
    def parca(fark):
        p = "< 0,001" if fark["p"] < 0.001 else f"= {tr(fark['p'])}"
        return (f"{ortak.isaretli(fark['fark'])} (%95 GA {ortak.isaretli(fark['alt'])} … "
                f"{ortak.isaretli(fark['ust'])}; p {p})")
    return (f"- **{ad}** − {temel_ad}: 5 sınıf macro-F1 farkı {parca(fark5)}; "
            f"4 sınıf macro-F1 farkı {parca(fark4)}.")


def govde(hizli, yeniden):
    katlamalar = veri.katlamalar("gun")
    if hizli:
        katlamalar = katlamalar[:1]
    kullanilan = ortak.hizli_ornekler(veri.ornekler(), hizli)
    # Önbellek eğitimden önce: nesne maskesi için yüklenen SAM, ESA ile GPU belleğini paylaşmasın.
    ortak.onbellegi_hazirla(kullanilan, *dict.fromkeys(onisleme for _, _, onisleme, _ in YAPILANDIRMALAR))

    sonuclar, etiketler = {}, {}
    for kisa_ad, _, onisleme, dann in YAPILANDIRMALAR:
        etiketler[kisa_ad] = [etiket(kisa_ad, tohum) for tohum in ayarlar.TOHUMLAR]
        for ad, tohum in zip(etiketler[kisa_ad], ayarlar.TOHUMLAR):
            if hizli:  # önceki hızlı çalıştırmadan kalan katlama dosyaları birleşik sonuca karışmasın
                asama.temizle(egitim.katlama_klasoru(ad, hizli))
            egitim.katlamali_calistir(MODEL, katlamalar, onisleme, ad, tohum=tohum, dann=dann, hizli=hizli,
                                      yeniden=yeniden)
        sonuclar[kisa_ad] = [degerlendirme.katlamalari_birlestir(ad, MODEL, hizli) for ad in etiketler[kisa_ad]]

    ozetler, tohum_ozetleri, tablo, baslik_satirlari = {}, {}, [], []
    for kisa_ad, ad, onisleme, dann in YAPILANDIRMALAR:
        ozetler[kisa_ad] = degerlendirme.ozetle(sonuclar[kisa_ad])
        tohum_ozetleri[kisa_ad] = {str(tohum): degerlendirme.ozetle(sonuc)
                                   for tohum, sonuc in zip(ayarlar.TOHUMLAR, sonuclar[kisa_ad])}
        baslik, tam = satir(ad, ozetler[kisa_ad], [o["macro_f1"] for o in tohum_ozetleri[kisa_ad].values()])
        baslik_satirlari.append(baslik)
        tablo.append(tam)
        print(f"{ad}: macro-F1 {ozetler[kisa_ad]['macro_f1']:.3f} "
              f"[{ozetler[kisa_ad]['macro_f1_ga'][0]:.3f}–{ozetler[kisa_ad]['macro_f1_ga'][1]:.3f}], "
              f"4 sınıf {ozetler[kisa_ad]['macro_f1_4']:.3f}", flush=True)

    farklar, maddeler = {}, []
    temel_ad = next(ad for kisa_ad, ad, _, _ in YAPILANDIRMALAR if kisa_ad == TEMEL)
    for kisa_ad, ad, _, _ in YAPILANDIRMALAR:
        if kisa_ad == TEMEL:
            continue
        farklar[kisa_ad] = {
            "temel": TEMEL,
            "bes_sinif": degerlendirme.eslestirilmis_bootstrap(sonuclar[TEMEL], sonuclar[kisa_ad]),
            "dort_sinif": degerlendirme.eslestirilmis_bootstrap(sonuclar[TEMEL], sonuclar[kisa_ad], dort_sinif=True),
        }
        maddeler.append(fark_maddesi(ad, temel_ad, farklar[kisa_ad]["bes_sinif"], farklar[kisa_ad]["dort_sinif"]))

    ayar = {"model": MODEL, "tohumlar": list(ayarlar.TOHUMLAR), "katlama_sayisi": len(katlamalar),
            "gunler": [k["gun"] for k in katlamalar], "bootstrap_tekrar": ayarlar.BOOTSTRAP_TEKRAR,
            "yapilandirmalar": {kisa_ad: {"ad": ad, "onisleme": onisleme.sozluk(), "dann": dann}
                                for kisa_ad, ad, onisleme, dann in YAPILANDIRMALAR},
            "dann_lambda": ayarlar.DANN_LAMBDA,
            "not": "Katlama N'in eğitim tohumu tohum + N. Değerler iki tohumun ortalaması; GA oturum bootstrap'ı."}
    sonuc = {
        "model": MODEL,
        "katlama_etiketleri": etiketler,  # yapılandırma -> tohum sırasıyla etiketler
        "etiketler": {ad: {"yapilandirma": kisa_ad, "tohum": tohum, "onisleme": onisleme.ad, "dann": dann}
                      for kisa_ad, _, onisleme, dann in YAPILANDIRMALAR
                      for ad, tohum in zip(etiketler[kisa_ad], ayarlar.TOHUMLAR)},
        "ozet": ozetler,
        "tohum_ozetleri": tohum_ozetleri,
        "eslestirilmis": farklar,
    }
    rapor = {
        "tablo": md_tablo([*BASLIK_SUTUNLARI, "Doğruluk", "Tohum başına macro-F1"], tablo),
        "baslik_satirlari": baslik_satirlari,
        "eslestirilmis": "\n".join(maddeler),
        "kare": ozetler[TEMEL]["kare"],
        "oturum_sayisi": ozetler[TEMEL]["oturum_sayisi"],
    }
    for kisa_ad in ozetler:
        rapor[f"{kisa_ad}_macro_f1"] = tr(ozetler[kisa_ad]["macro_f1"])
        rapor[f"{kisa_ad}_macro_f1_ga"] = ga_metni(ozetler[kisa_ad]["macro_f1_ga"])
        rapor[f"{kisa_ad}_macro_f1_4"] = tr(ozetler[kisa_ad]["macro_f1_4"])
    return ayar, sonuc, rapor


if __name__ == "__main__":
    asama.calistir(ASAMA, govde, "Gün bazlı 8 katlama: EfficientNet-B0 tam kare, DANN, nesne maskesi (2 tohum)")
