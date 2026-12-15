"""A11 — Karar güvenilirliği: "emin değilim" eşiği ve ardışık kare oylaması.

Rapor bölümü 12. Ana modelin (fdm.ana_model) gün bazlı katlama dışı olasılıkları kullanılır:
hiçbir kare kendi çekim gününü görmüş bir modelden gelmez; burada yeni model eğitilmez.

  "Emin değilim" eşiği : en yüksek olasılık eşiğin altındaysa karar verilmez. Her eşik için
      kapsama (karar verilen kare oranı), karar verilenlerde doğruluk ve macro-F1, reddedilenlerin
      doğruluğu (reddedilmeseydi kaçı doğru olurdu). Tüm kareler (1.895) üzerinden.
  Ardışık kare oylaması: aynı baskının son k karesinin olasılıkları ortalanır (yalnızca geçmiş
      kareler). `_aug` kopyaları dizilerden çıkarılır; baskının ilk karelerinde pencere k'dan kısadır.

Eşik 0,70 önceden sabittir (ana_model.ESIK); tablolar seçim için değil, davranışı göstermek içindir.
Ara ürün: yok (ana_model.katlama_disi önbelleği okunur; yoksa üretilir). --yeniden etkisizdir.

Kullanım (çalışma klasörü fdm_v2/):  python -m asamalar.a11_karar_guvenilirligi [--hizli]
"""
import numpy as np

from fdm import ana_model, asama, ayarlar, cizim, degerlendirme
from fdm.degerlendirme import md_tablo, tr, yuzde

ASAMA = "a11_karar_guvenilirligi"
TABLO_ESIKLERI = (None, 0.50, 0.70, 0.90)
EGRI_ESIKLERI = tuple(round(0.30 + 0.05 * i, 2) for i in range(14))   # 0,30 … 0,95
PENCERELER = (1, 3, 5, 10, 20)
SEKIL_PENCERESI = 10


def esik_noktasi(y_gercek, olasilik, esik):
    """Bir eşikte kapsama, karar verilenlerde doğruluk ve macro-F1, reddedilenlerin doğruluğu."""
    guven, tahmin = olasilik.max(axis=1), olasilik.argmax(axis=1)
    kabul = guven >= (esik if esik is not None else -np.inf)
    dogru = tahmin == y_gercek
    return {
        "esik": esik,
        "kapsama": float(kabul.mean()),
        "karar_verilen_kare": int(kabul.sum()),
        "dogruluk": float(dogru[kabul].mean()) if kabul.any() else None,
        "macro_f1": degerlendirme.macro_f1(y_gercek[kabul], tahmin[kabul]) if kabul.any() else None,
        "reddedilen_dogruluk": float(dogru[~kabul].mean()) if (~kabul).any() else None,
    }


def kapsama_egrisi(y_gercek, olasilik):
    """Güvene göre sıralı kapsama–doğruluk eğrisi: en emin karelerden başlayarak birikimli doğruluk."""
    guven, tahmin = olasilik.max(axis=1), olasilik.argmax(axis=1)
    sira = np.argsort(-guven, kind="stable")
    dogru = (tahmin == y_gercek)[sira]
    adet = np.arange(1, len(sira) + 1)
    return {"kapsama": (adet / len(sira)).tolist(), "dogruluk": (np.cumsum(dogru) / adet).tolist(),
            "guven": guven[sira].tolist()}


def pencere_kararlari(sonuc, diziler, pencere):
    """Tüm baskılarda kayan ortalama olasılıklar: (y_gercek, olasılık) — kare sırası dizilerdeki gibidir."""
    y = np.concatenate([sonuc["y_gercek"][dizi] for dizi in diziler.values()])
    olasilik = np.concatenate([ana_model.pencere_olasiliklari(sonuc["olasilik"], dizi, pencere)
                               for dizi in diziler.values()])
    return y, olasilik


def pencere_satiri(sonuc, diziler, pencere):
    y, olasilik = pencere_kararlari(sonuc, diziler, pencere)
    olcum = degerlendirme.metrikler(y, olasilik.argmax(axis=1))
    esikli = esik_noktasi(y, olasilik, ana_model.ESIK)
    return {"pencere": pencere, "sure_dk": pencere * ana_model.KARE_ARALIGI_DK, "kare": int(len(y)),
            "dogruluk": olcum["dogruluk"], "macro_f1": olcum["macro_f1"], "sinif_f1": olcum["sinif_f1"],
            "esik_kapsama": esikli["kapsama"], "esik_dogruluk": esikli["dogruluk"], "esik_macro_f1": esikli["macro_f1"]}


def esik_tablosu(noktalar):
    satirlar = []
    for n in noktalar:
        kalin = "**" if n["esik"] == ana_model.ESIK else ""
        ad = "yok" if n["esik"] is None else tr(n["esik"], 2) + (" (varsayılan)" if n["esik"] == ana_model.ESIK else "")
        hucreler = [ad, yuzde(n["kapsama"]), yuzde(n["dogruluk"]), tr(n["macro_f1"]),
                    yuzde(n["reddedilen_dogruluk"], 0)]
        satirlar.append([f"{kalin}{h}{kalin}" for h in hucreler])
    return md_tablo(["Eşik", "Karar verilen kare", "Karar verilenlerde doğruluk", "Macro-F1", "Reddedilenlerin doğruluğu"],
                    satirlar)


def pencere_tablosu(satirlar):
    govde = []
    for s in satirlar:
        ad = f"{s['pencere']} (tek kare)" if s["pencere"] == 1 else str(s["pencere"])
        govde.append([ad, f"{tr(s['sure_dk'], 1)} dk", yuzde(s["dogruluk"]), tr(s["macro_f1"]),
                      tr(s["sinif_f1"]["Cracking"], 2), tr(s["sinif_f1"]["Layer_shifting"], 2),
                      f"{yuzde(s['esik_kapsama'], 0)} / {yuzde(s['esik_dogruluk'])}"])
    return md_tablo(["Pencere (kare)", "Süre", "Doğruluk", "Macro-F1", "Cracking F1", "Layer_shifting F1",
                     f"Eşik {tr(ana_model.ESIK, 2)}: kapsama / doğruluk"], govde)


def sekil_kapsama(egriler, isaretler, hizli):
    """Kapsama–doğruluk eğrisi: tek kare ve 10 kare penceresi; tablo eşikleri işaretli."""
    import matplotlib.pyplot as plt

    cizim.stil()
    sekil, eksen = plt.subplots(figsize=(6.4, 4.2))
    for sira, (ad, egri) in enumerate(egriler.items()):
        # İlk birkaç yüz karede oran gürültülüdür; eğri %5 kapsamadan başlatılır.
        kapsama, dogruluk = np.array(egri["kapsama"]), np.array(egri["dogruluk"])
        goster = kapsama >= 0.05
        eksen.plot(100 * kapsama[goster], 100 * dogruluk[goster], label=ad, color=cizim.RENKLER[sira], linewidth=1.8)
        for nokta in isaretler[ad]:
            eksen.scatter(100 * nokta["kapsama"], 100 * nokta["dogruluk"], color=cizim.RENKLER[sira], zorder=3, s=28)
            eksen.annotate(tr(nokta["esik"], 2), (100 * nokta["kapsama"], 100 * nokta["dogruluk"]),
                           textcoords="offset points", xytext=(4, 5), fontsize=8)
    eksen.set(xlabel="Kapsama: karar verilen kare (%)", ylabel="Karar verilenlerde doğruluk (%)",
              title="\"Emin değilim\" eşiği: kapsama – doğruluk", xlim=(0, 101))
    eksen.legend(title="Noktalar: eşik değeri", loc="lower left")
    sekil.tight_layout()
    return cizim.kaydet(sekil, "a11_kapsama", hizli)


def govde(hizli, yeniden):
    sonuc = ana_model.katlama_disi(hizli)
    y, olasilik = sonuc["y_gercek"], sonuc["olasilik"]
    diziler = ana_model.diziler(sonuc)

    tablo_noktalari = [esik_noktasi(y, olasilik, esik) for esik in TABLO_ESIKLERI]
    egri_noktalari = [esik_noktasi(y, olasilik, esik) for esik in EGRI_ESIKLERI]
    pencere_satirlari = [pencere_satiri(sonuc, diziler, pencere) for pencere in PENCERELER]

    y_p, olasilik_p = pencere_kararlari(sonuc, diziler, SEKIL_PENCERESI)
    pencere_egri_noktalari = [esik_noktasi(y_p, olasilik_p, esik) for esik in EGRI_ESIKLERI]
    egriler = {"Tek kare": kapsama_egrisi(y, olasilik),
               f"Son {SEKIL_PENCERESI} karenin ortalaması": kapsama_egrisi(y_p, olasilik_p)}
    isaretler = {
        "Tek kare": [n for n in tablo_noktalari if n["esik"] is not None],
        f"Son {SEKIL_PENCERESI} karenin ortalaması": [esik_noktasi(y_p, olasilik_p, esik) for esik in TABLO_ESIKLERI if esik],
    }
    sekil = sekil_kapsama(egriler, isaretler, hizli)

    for n in tablo_noktalari:
        print(f"eşik {n['esik']}: kapsama {n['kapsama']:.3f}  doğruluk {n['dogruluk']:.3f}  F1 {n['macro_f1']:.3f}  "
              f"reddedilende {n['reddedilen_dogruluk']}", flush=True)
    for s in pencere_satirlari:
        print(f"k={s['pencere']:2d}  doğruluk {s['dogruluk']:.3f}  F1 {s['macro_f1']:.3f}  Crack {s['sinif_f1']['Cracking']:.2f}  "
              f"LS {s['sinif_f1']['Layer_shifting']:.2f}  eşik: kapsama {s['esik_kapsama']:.3f} doğruluk {s['esik_dogruluk']:.3f}",
              flush=True)

    # Eğriler arayüz için seyreltilir (her 1/200 kapsama adımında bir nokta).
    def seyrelt(egri, adim=200):
        secim = np.unique(np.linspace(0, len(egri["kapsama"]) - 1, adim).round().astype(int))
        return {anahtar: [degerler[i] for i in secim] for anahtar, degerler in egri.items()}

    esik = next(n for n in tablo_noktalari if n["esik"] == ana_model.ESIK)
    tek, on = pencere_satirlari[0], next(s for s in pencere_satirlari if s["pencere"] == 10)
    ayar = {
        "model": ana_model.KATLAMA_ADI, "esik": ana_model.ESIK, "tablo_esikleri": list(TABLO_ESIKLERI),
        "egri_esikleri": list(EGRI_ESIKLERI), "pencereler": list(PENCERELER), "kare_araligi_dk": ana_model.KARE_ARALIGI_DK,
        "kare": int(len(y)), "dizi_karesi": int(sum(len(d) for d in diziler.values())), "oturum": len(diziler),
        "not": "Eşik tablosu tüm kareler, pencere tablosu _aug kopyaları çıkarılmış diziler üzerindendir.",
    }
    sonuc_kaydi = {
        "esik_tablosu": tablo_noktalari,
        "esik_egrisi": egri_noktalari,
        "pencere_tablosu": pencere_satirlari,
        "pencere_esik_egrisi": {str(SEKIL_PENCERESI): pencere_egri_noktalari},
        "kapsama_egrileri": {"tek_kare": seyrelt(egriler["Tek kare"]),
                             f"pencere_{SEKIL_PENCERESI}": seyrelt(egriler[f"Son {SEKIL_PENCERESI} karenin ortalaması"])},
        "sekiller": [sekil.name],
    }
    rapor = {
        "esik_tablosu": esik_tablosu(tablo_noktalari),
        "pencere_tablosu": pencere_tablosu(pencere_satirlari),
        "esik": tr(ana_model.ESIK, 2),
        "esik_kapsama": yuzde(esik["kapsama"]),
        "esik_dogruluk": yuzde(esik["dogruluk"]),
        "esik_reddedilen_dogruluk": yuzde(esik["reddedilen_dogruluk"], 0),
        "tek_kare_macro_f1": tr(tek["macro_f1"]),
        "pencere10_macro_f1": tr(on["macro_f1"]),
        "pencere10_dogruluk": yuzde(on["dogruluk"]),
    }
    return ayar, sonuc_kaydi, rapor


if __name__ == "__main__":
    asama.calistir(ASAMA, govde, "\"Emin değilim\" eşiği ve ardışık kare oylaması (ana modelin katlama dışı olasılıkları)")
