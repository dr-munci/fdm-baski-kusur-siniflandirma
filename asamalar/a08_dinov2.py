"""A08 — Dondurulmuş DINOv2-base + lojistik regresyon, gün bazlı: tam kare ↔ nesne kırpma.

Rapor bölümü 9. İki giriş aynı sınıflandırıcıyla (StandardScaler + lojistik regresyon, C = 0,1)
"bir günü dışarıda bırak" düzeninde ölçülür; sentetik kayma yoktur (o A09'un işi).
  tam  : tüm fotoğraf 224×336                       özellik etiketi "dinov2_tam"
  obje : nesne kırpması (SAM + renk maskesi) 336×336 özellik etiketi "dinov2_obje" (fdm.ana_model)
A07 sonuçları varsa EfficientNet-B0 tam kareye göre eşleştirilmiş bootstrap farkı da verilir;
yoksa bu satırlar atlanır ve aşama A07'den sonra yeniden çalıştırılınca dolar (özellikler ve
katlama tahminleri önbellekten gelir).

Ara ürünler: ciktilar/ozellikler/dinov2_{tam,obje}.npz, ciktilar/katlamalar/dinov2_{tam,obje}.npz|json,
ciktilar/onbellek/nesne_448/ (nesne kırpmaları; --yeniden bunu silmez).

Kullanım (çalışma klasörü fdm_v2/):  python -m asamalar.a08_dinov2 [--hizli] [--yeniden]
"""
from fdm import ana_model, asama, ayarlar, degerlendirme, ozellik
from fdm.degerlendirme import ga_metni, md_tablo, tr, yuzde

ASAMA = "a08_dinov2"
A07 = "a07_gun_bazli_esa"
ESA_MODELI = "efficientnet_b0"
ESA_YAPILANDIRMASI = "tam"   # A07'deki kısa ad: tam kare, DANN'sız
ESA_ADI = "EfficientNet-B0 tam kare"
GIRISLER = {
    "tam": "DINOv2 (dondurulmuş), tam kare",
    "obje": "DINOv2 (dondurulmuş) + nesne kırpma",
}
TAM_ETIKETI = "dinov2_tam"


# --- A08 ve A09'un ortak yardımcıları --------------------------------------------------------

def isaretli(deger, basamak=3):
    """İşaretli Türkçe ondalık: 0.105 -> "+0,105", -0.02 -> "−0,020"."""
    return f"{deger:+.{basamak}f}".replace(".", ",").replace("-", "−")


def p_metni(p):
    return "p < 0,001" if p < 0.001 else f"p = {tr(p)}"


def baslik_satiri(ad, ozet, tohum="–"):
    """Başlık tablosu satırı (rapor.uret.BASLIK_SUTUNLARI sırasında)."""
    return [ad, tohum,
            f"{tr(ozet['macro_f1'])} [{ga_metni(ozet['macro_f1_ga'])}]",
            f"{tr(ozet['macro_f1_4'])} [{ga_metni(ozet['macro_f1_4_ga'])}]",
            tr(ozet["sinif_f1"]["Layer_shifting"], 2),
            f"{yuzde(ozet['oturum_dogrulugu'])} / {yuzde(ozet['oturum_dogrulugu_4'])}"]


def fark(a, b):
    """b − a macro-F1 farkı, 5 ve 4 sınıf: {"5": {...}, "4": {...}} (degerlendirme.eslestirilmis_bootstrap)."""
    return {"5": degerlendirme.eslestirilmis_bootstrap(a, b),
            "4": degerlendirme.eslestirilmis_bootstrap(a, b, dort_sinif=True)}


def fark_maddesi(ad_b, ad_a, farklar):
    """Bir karşılaştırmanın Markdown maddesi: "- **B − A:** 5 sınıf +0,105 [−0,012, +0,201] (p = 0,080); 4 sınıf …"."""
    parca = lambda f: (f"{isaretli(f['fark'])} [{isaretli(f['alt'])}, {isaretli(f['ust'])}] "
                       f"({tr(f['a'])} → {tr(f['b'])}; {p_metni(f['p'])})")
    return f"- **{ad_b} − {ad_a}:** 5 sınıf {parca(farklar['5'])}; 4 sınıf {parca(farklar['4'])}"


def esa_tam_kare(hizli=False):
    """A07'nin EfficientNet-B0 tam kare (DANN'sız, maskesiz) gün bazlı sonuçları: (tohum başına sonuç listesi, not).

    Katlama etiketleri A07 sonuç dosyasından okunur (sonuc["katlama_etiketleri"]["tam"]: tohum
    sırasıyla etiketler) ve degerlendirme.katlamalari_birlestir ile birleştirilir. A07 yoksa ya da
    katlama dosyaları bulunamazsa (None, açıklama) döner.
    """
    kayit = asama.sonuc_oku(A07, hizli)
    if kayit is None:
        return None, ("A07 henüz çalıştırılmadı; EfficientNet-B0 karşılaştırması bu aşama A07'den sonra "
                      "yeniden çalıştırılınca eklenir.")
    sonuc = kayit.get("sonuc", {})
    etiketler = sonuc.get("katlama_etiketleri", {}).get(ESA_YAPILANDIRMASI) or []
    try:
        sonuclar = [degerlendirme.katlamalari_birlestir(etiket, sonuc.get("model", ESA_MODELI), hizli)
                    for etiket in etiketler]
    except FileNotFoundError as hata:
        return None, f"A07 katlama dosyaları okunamadı: {hata}"
    if not sonuclar:
        return None, "A07 sonuçlarında EfficientNet-B0 tam kare gün bazlı katlama etiketi bulunamadı."
    return sonuclar, f"{ESA_ADI}: A07, {len(sonuclar)} tohum ({', '.join(etiketler)})"


def esa_farki(esa, sonuc):
    """sonuc − EfficientNet tam kare farkı; kareler örtüşmüyorsa (ör. hızlı kip) (None, açıklama)."""
    try:
        return fark(esa, sonuc), None
    except (ValueError, KeyError, IndexError) as hata:
        return None, f"EfficientNet-B0 karşılaştırması yapılamadı: {hata}"


# --- Aşama -----------------------------------------------------------------------------------

def tablo(ozetler):
    satirlar = []
    for giris, ad in GIRISLER.items():
        o = ozetler[giris]
        satirlar.append([ad, f"{tr(o['macro_f1'])} [{ga_metni(o['macro_f1_ga'])}]",
                         f"{tr(o['macro_f1_4'])} [{ga_metni(o['macro_f1_4_ga'])}]", yuzde(o["dogruluk"]),
                         *(tr(o["sinif_f1"][s], 2) for s in ayarlar.SINIFLAR),
                         f"{yuzde(o['oturum_dogrulugu'])} / {yuzde(o['oturum_dogrulugu_4'])}"])
    return md_tablo(["Giriş", "Macro-F1, 5 sınıf [%95 GA]", "Macro-F1, 4 sınıf [%95 GA]", "Doğruluk",
                     *ayarlar.SINIFLAR, "Oturum doğruluğu (5 / 4)"], satirlar)


def govde(hizli, yeniden):
    ornekler = ana_model.ornek_listesi(hizli)
    tam_etiketi = asama.etiket(TAM_ETIKETI, hizli)
    if yeniden:
        asama.temizle(ayarlar.OZELLIK / f"{tam_etiketi}.npz")
    x_tam = ozellik.cikar(ornekler, "tam", tam_etiketi)
    _, x_obje = ana_model.ozellikler(hizli, yeniden=yeniden)
    ozellik.bellegi_bosalt()

    sonuclar = {
        "tam": ana_model.onbellekli_gun_bazli(TAM_ETIKETI, x_tam, ornekler, hizli=hizli, yeniden=yeniden,
                                              kunye={"ozellik_etiketi": tam_etiketi, "giris": "tam"}),
        "obje": ana_model.onbellekli_gun_bazli(ana_model.OZELLIK_ETIKETI, x_obje, ornekler, hizli=hizli,
                                               yeniden=yeniden,
                                               kunye={"ozellik_etiketi": ana_model.ozellik_etiketi(hizli),
                                                      "giris": "obje"}),
    }
    ozetler = {giris: degerlendirme.ozetle(sonuc) for giris, sonuc in sonuclar.items()}
    for giris, o in ozetler.items():
        print(f"{GIRISLER[giris]:40s} macro-F1 {o['macro_f1']:.3f} [{o['macro_f1_ga'][0]:.3f}, {o['macro_f1_ga'][1]:.3f}]"
              f"  4 sınıf {o['macro_f1_4']:.3f}  doğruluk {o['dogruluk']:.3f}", flush=True)

    farklar = {"obje_tam": fark(sonuclar["tam"], sonuclar["obje"])}
    maddeler = [fark_maddesi("Nesne kırpma", "tam kare", farklar["obje_tam"])]
    esa, esa_notu = esa_tam_kare(hizli)
    if esa is not None:
        for giris, ad in (("obje", "DINOv2 nesne kırpma"), ("tam", "DINOv2 tam kare")):
            f, hata = esa_farki(esa, sonuclar[giris])
            if f is None:
                esa_notu = hata
                break
            farklar[f"{giris}_esa"] = f
            maddeler.append(fark_maddesi(ad, f"{ESA_ADI} ({len(esa)} tohum ortalaması)", f))
    if not any(anahtar.endswith("_esa") for anahtar in farklar):
        maddeler.append(f"- *{esa_notu}*")
    maddeler.append("- Fark = ikinci yöntem − birinci yöntem; köşeli parantez %95 eşleştirilmiş bootstrap aralığı "
                    f"({ayarlar.BOOTSTRAP_TEKRAR} tekrar, oturumlar yeniden örneklenir), p iki yönlü.")

    ayar = {
        "dino": ayarlar.DINO_BASE, "C": ayarlar.DOGRUSAL_C, "tam_boyutu": list(ayarlar.DINO_TAM_BOYUTU),
        "obje_boyutu": list(ayarlar.DINO_OBJE_BOYUTU), "nesne_kirpma_boyutu": ayarlar.NESNE_KIRPMA_BOYUTU,
        "ozellik_etiketleri": {"tam": tam_etiketi, "obje": ana_model.ozellik_etiketi(hizli)},
        "kare": len(ornekler), "ozellik_boyutu": int(x_obje.shape[1]), "bootstrap_tekrar": ayarlar.BOOTSTRAP_TEKRAR,
    }
    sonuc = {
        "ozet": ozetler,
        "eslestirilmis": farklar,
        "esa_notu": esa_notu,
        "katlama_dosyalari": {"tam": TAM_ETIKETI, "obje": ana_model.OZELLIK_ETIKETI},
    }
    rapor = {
        "tablo": tablo(ozetler),
        "baslik_satirlari": [baslik_satiri(GIRISLER[giris], ozetler[giris]) for giris in ("obje", "tam")],
        "eslestirilmis": "\n".join(maddeler),
        "macro_f1_tam": tr(ozetler["tam"]["macro_f1"]),
        "macro_f1_obje": tr(ozetler["obje"]["macro_f1"]),
        "macro_f1_4_tam": tr(ozetler["tam"]["macro_f1_4"]),
        "macro_f1_4_obje": tr(ozetler["obje"]["macro_f1_4"]),
    }
    return ayar, sonuc, rapor


if __name__ == "__main__":
    asama.calistir(ASAMA, govde, "Dondurulmuş DINOv2 + lojistik regresyon: tam kare ve nesne kırpma, gün bazlı")
