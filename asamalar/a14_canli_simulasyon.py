"""A14 — Baskı sırasında kullanım simülasyonu: her baskı canlı ilerliyormuş gibi kare kare oynatılır.

Rapor bölümü 15. Olasılıklar ana modelin (fdm.ana_model) gün bazlı katlama dışı tahminleridir:
hiçbir kare kendi çekim gününü görmüş bir modelden gelmez. Her karede yalnızca o ana kadarki
kareler kullanılır.

Karar kuralı: son k karenin olasılık ortalaması; en yüksek olasılık 0,70'in (ana_model.ESIK)
altındaysa "emin değilim" (karar yok). Kareler ~30 saniye arayla çekildiği için kare sırası × 0,5 = dakika.

Baskı başına ölçütler
  ilk_dogru_dk       : ilk doğru kararın verildiği an (baskının başından itibaren)
  kararli_dogru_dk   : bundan sonra karar hep doğru kalıyorsa o anın başlangıcı ("emin değilim" de bozar)
  yanlis_karar_orani : kesin ama yanlış karar verilen karelerin oranı (yanlış uyarı)
  degisim            : kesin kararın baskı boyunca kaç kez başka bir sınıfa döndüğü
Veri setinde kusurun başladığı an etiketli değildir; süreler baskının başından ölçülür.

Ara ürün: yok (ana_model.katlama_disi önbelleği okunur; yoksa üretilir). --yeniden etkisizdir.

Kullanım (çalışma klasörü fdm_v2/):  python -m asamalar.a14_canli_simulasyon [--hizli]
"""
import numpy as np

from fdm import ana_model, asama, ayarlar, cizim
from fdm.degerlendirme import md_tablo, tr, yuzde

ASAMA = "a14_canli_simulasyon"
PENCERELER = (1, 5, 10)
EN_AZ_KARE = 5
SINIF_PENCERESI = 10
EMIN_DEGIL = -1


def kararlar(olasilik, dizi, pencere, esik=ana_model.ESIK):
    """Bir baskının kare kare kararları: (karar dizisi; −1 = emin değilim, pencere olasılıkları)."""
    ortalama = ana_model.pencere_olasiliklari(olasilik, dizi, pencere)
    return np.where(ortalama.max(axis=1) >= esik, ortalama.argmax(axis=1), EMIN_DEGIL), ortalama


def baski_kaydi(karar, gercek):
    """Bir baskının simülasyon ölçütleri."""
    dogru = karar == gercek
    ilk = int(np.argmax(dogru)) if dogru.any() else None
    kararli = None
    if dogru[-1]:
        yanlis = np.where(~dogru)[0]
        kararli = int(yanlis[-1] + 1) if len(yanlis) else 0
    kesin = karar[karar >= 0]
    dakika = lambda kare: None if kare is None else kare * ana_model.KARE_ARALIGI_DK
    return {
        "sinif": ayarlar.SINIFLAR[gercek],
        "kare": int(len(karar)),
        "ilk_dogru_dk": dakika(ilk),
        "kararli_dogru_dk": dakika(kararli),
        "son_karar": "dogru" if dogru[-1] else ("emin_degilim" if karar[-1] < 0 else "yanlis"),
        "son_karar_sinif": None if karar[-1] < 0 else ayarlar.SINIFLAR[karar[-1]],
        "dogru_kare_orani": float(dogru.mean()),
        "yanlis_karar_orani": float(np.mean((karar >= 0) & ~dogru)),
        "emin_degilim_orani": float(np.mean(karar < 0)),
        "degisim": int(np.sum(kesin[1:] != kesin[:-1])) if len(kesin) > 1 else 0,
    }


def ozetle(baskilar):
    """Bir pencere için tüm baskıların özeti ve sınıf bazında dökümü."""
    kayitlar = list(baskilar.values())
    medyan = lambda degerler: float(np.median(degerler)) if degerler else None
    say = lambda liste, durum: sum(k["son_karar"] == durum for k in liste)
    ilkler = [k["ilk_dogru_dk"] for k in kayitlar if k["ilk_dogru_dk"] is not None]
    kararlilar = [k["kararli_dogru_dk"] for k in kayitlar if k["kararli_dogru_dk"] is not None]
    ozet = {
        "baski_sayisi": len(kayitlar),
        "son_karari_dogru": say(kayitlar, "dogru"),
        "son_karari_emin_degilim": say(kayitlar, "emin_degilim"),
        "son_karari_yanlis": say(kayitlar, "yanlis"),
        "hic_dogru_karar_yok": sum(k["ilk_dogru_dk"] is None for k in kayitlar),
        "kararli_dogruya_ulasan": len(kararlilar),
        "ilk_dogru_dk_medyan": medyan(ilkler),
        "kararli_dogru_dk_medyan": medyan(kararlilar),
        "yanlis_karar_orani_ort": float(np.mean([k["yanlis_karar_orani"] for k in kayitlar])),
        "emin_degilim_orani_ort": float(np.mean([k["emin_degilim_orani"] for k in kayitlar])),
        "degisim_ort": float(np.mean([k["degisim"] for k in kayitlar])),
        "sinif_bazinda": {},
    }
    for sinif in ayarlar.SINIFLAR:
        alt = [k for k in kayitlar if k["sinif"] == sinif]
        if alt:
            ozet["sinif_bazinda"][sinif] = {
                "baski": len(alt),
                "son_karari_dogru": say(alt, "dogru"),
                "son_karari_emin_degilim": say(alt, "emin_degilim"),
                "son_karari_yanlis": [k["son_karar_sinif"] for k in alt if k["son_karar"] == "yanlis"],
                "hic_dogru_yok": sum(k["ilk_dogru_dk"] is None for k in alt),
                "kararli_dogru_dk_medyan": medyan([k["kararli_dogru_dk"] for k in alt if k["kararli_dogru_dk"] is not None]),
            }
    return ozet


def tablo(pencereler):
    satirlar = []
    for pencere, kayit in pencereler.items():
        o = kayit["ozet"]
        dk = lambda deger: "–" if deger is None else f"{tr(deger, 1)} dk"
        satirlar.append([f"{pencere} kare",
                         f"{o['son_karari_dogru']} / {o['son_karari_emin_degilim']} / {o['son_karari_yanlis']}",
                         o["hic_dogru_karar_yok"], dk(o["ilk_dogru_dk_medyan"]),
                         yuzde(o["yanlis_karar_orani_ort"], 0), yuzde(o["emin_degilim_orani_ort"], 0),
                         tr(o["degisim_ort"], 2)])
    return md_tablo(["Pencere", "Son kararı doğru / emin değil / yanlış", "Hiç doğru karar yok",
                     "İlk doğru karar (medyan)", "Kesin ama yanlış karar", "Emin değilim", "Ort. karar değişimi"], satirlar)


def sinif_tablosu(ozet):
    satirlar = []
    for sinif, s in ozet["sinif_bazinda"].items():
        yanlislar = ", ".join(f"{ad} ×{adet}" if adet > 1 else ad
                              for ad, adet in sorted({y: s["son_karari_yanlis"].count(y) for y in s["son_karari_yanlis"]}.items()))
        satirlar.append([ayarlar.GORUNEN_AD[sinif], s["baski"], f"{s['son_karari_dogru']} / {s['baski']}",
                         s["son_karari_emin_degilim"], f"{len(s['son_karari_yanlis'])}" + (f" ({yanlislar})" if yanlislar else ""),
                         s["hic_dogru_yok"],
                         "–" if s["kararli_dogru_dk_medyan"] is None else f"{tr(s['kararli_dogru_dk_medyan'], 1)} dk"])
    toplam = lambda anahtar: sum(s[anahtar] for s in ozet["sinif_bazinda"].values())
    satirlar.append(["**Toplam**", f"**{ozet['baski_sayisi']}**", f"**{ozet['son_karari_dogru']} / {ozet['baski_sayisi']}**",
                     f"**{ozet['son_karari_emin_degilim']}**", f"**{ozet['son_karari_yanlis']}**",
                     f"**{toplam('hic_dogru_yok')}**", ""])
    return md_tablo(["Sınıf", "Baskı", "Son karar doğru", "Son karar: emin değil", "Son karar yanlış (verilen karar)",
                     "Hiç doğru karar yok", "Kararlı doğru karar (medyan)"], satirlar, ["l", "r", "r", "r", "l", "r", "r"])


def ornek_baski_sec(pencereler):
    """Şekil için baskı: tek kare kararı en çok değişen ama 10 kare penceresinde son kararı doğru olan
    baskı (eşitlikte en uzun). Tek kareyle pencerenin farkını en açık gösteren örnektir."""
    tek, genis = pencereler[1]["baskilar"], pencereler[SINIF_PENCERESI]["baskilar"]
    adaylar = [ad for ad in tek if genis[ad]["son_karar"] == "dogru"] or list(tek)
    return max(adaylar, key=lambda ad: (tek[ad]["degisim"], tek[ad]["kare"], ad))


def sekil_ornek_baski(sonuc, dizi, oturum, hizli):
    """Bir baskının olasılık eğrisi (gerçek sınıf): tek kare ve 10 kare penceresi; altında kare kare kararlar."""
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap
    from matplotlib.patches import Patch

    cizim.stil()
    gercek = int(sonuc["y_gercek"][dizi[0]])
    dakika = np.arange(len(dizi)) * ana_model.KARE_ARALIGI_DK
    karar_tek, olasilik_tek = kararlar(sonuc["olasilik"], dizi, 1)
    karar_genis, olasilik_genis = kararlar(sonuc["olasilik"], dizi, SINIF_PENCERESI)
    sekil, (ust, alt) = plt.subplots(2, 1, figsize=(9, 4.8), sharex=True, gridspec_kw={"height_ratios": [3.2, 1]})
    ust.plot(dakika, olasilik_tek[:, gercek], color="#8a8a8a", linewidth=0.9, marker="o", markersize=2.5, label="Tek kare")
    ust.plot(dakika, olasilik_genis[:, gercek], color=cizim.SINIF_RENGI[ayarlar.SINIFLAR[gercek]], linewidth=2.2,
             label=f"Son {SINIF_PENCERESI} karenin ortalaması")
    ust.axhline(ana_model.ESIK, color="#b8514e", linestyle="--", linewidth=1, label=f"Eşik {tr(ana_model.ESIK, 2)}")
    ust.set(ylim=(0, 1.03), ylabel=f"P({ayarlar.SINIFLAR[gercek]})",
            title=f"Baskı {oturum} — gerçek sınıf: {ayarlar.GORUNEN_AD[ayarlar.SINIFLAR[gercek]]}")
    ust.legend(loc="lower right", ncols=3, fontsize=8)
    # Karar şeritleri: sınıf rengi; gri = emin değilim.
    renkler = ["#d9d9d9", *(cizim.SINIF_RENGI[s] for s in ayarlar.SINIFLAR)]
    serit = np.stack([karar_genis, karar_tek]) + 1
    kenar = ana_model.KARE_ARALIGI_DK / 2
    alt.imshow(serit, aspect="auto", cmap=ListedColormap(renkler), vmin=0, vmax=len(renkler) - 1, interpolation="nearest",
               extent=(dakika[0] - kenar, dakika[-1] + kenar, -0.5, 1.5), origin="lower")
    alt.set_yticks([0, 1], [f"{SINIF_PENCERESI} kare", "Tek kare"])
    alt.grid(False)
    alt.set(xlabel="Baskının başından itibaren süre (dk)", ylabel="Karar")
    gorulen = sorted({int(k) for k in serit.ravel()})
    alt.legend(handles=[Patch(color=renkler[k], label="Emin değilim" if k == 0 else ayarlar.SINIFLAR[k - 1]) for k in gorulen],
               loc="upper center", bbox_to_anchor=(0.5, -0.55), ncols=len(gorulen), fontsize=8)
    sekil.tight_layout()
    return cizim.kaydet(sekil, "a14_ornek_baski", hizli)


def govde(hizli, yeniden):
    sonuc = ana_model.katlama_disi(hizli)
    en_az = 3 if hizli else EN_AZ_KARE   # hızlı kipte oturum başına yalnızca birkaç kare vardır
    diziler = {oturum: dizi for oturum, dizi in ana_model.diziler(sonuc).items() if len(dizi) >= en_az}

    pencereler = {}
    for pencere in PENCERELER:
        baskilar = {}
        for oturum, dizi in diziler.items():
            gercek = int(sonuc["y_gercek"][dizi[0]])
            baskilar[oturum] = {"gun": str(sonuc["gunler"][dizi[0]]),
                                **baski_kaydi(kararlar(sonuc["olasilik"], dizi, pencere)[0], gercek)}
        pencereler[pencere] = {"ozet": ozetle(baskilar), "baskilar": baskilar}
        o = pencereler[pencere]["ozet"]
        print(f"Pencere {pencere:2d}: {o['baski_sayisi']} baskı | son karar doğru/emin değil/yanlış "
              f"{o['son_karari_dogru']}/{o['son_karari_emin_degilim']}/{o['son_karari_yanlis']} | hiç doğru yok "
              f"{o['hic_dogru_karar_yok']} | yanlış karar {o['yanlis_karar_orani_ort']:.3f} | emin değilim "
              f"{o['emin_degilim_orani_ort']:.3f} | değişim {o['degisim_ort']:.2f}", flush=True)

    ornek = ornek_baski_sec(pencereler)
    sekil = sekil_ornek_baski(sonuc, diziler[ornek], ornek, hizli)

    genis = pencereler[SINIF_PENCERESI]["ozet"]
    tek = pencereler[1]["ozet"]
    ayar = {
        "model": ana_model.KATLAMA_ADI, "esik": ana_model.ESIK, "pencereler": list(PENCERELER), "en_az_kare": en_az,
        "kare_araligi_dk": ana_model.KARE_ARALIGI_DK, "sinif_tablosu_penceresi": SINIF_PENCERESI,
    }
    sonuc_kaydi = {
        "baski_sayisi": len(diziler),
        "pencereler": {str(pencere): kayit for pencere, kayit in pencereler.items()},
        "ornek_baski": ornek,
        "sekiller": [sekil.name],
    }
    rapor = {
        "tablo": tablo(pencereler),
        "sinif_tablosu": sinif_tablosu(genis),
        "baski_sayisi": len(diziler),
        "en_az_kare": en_az,
        "degisim_tek_kare": tr(tek["degisim_ort"], 1),
        "degisim_10_kare": tr(genis["degisim_ort"], 1),
        "yanlis_karar_tek_kare": yuzde(tek["yanlis_karar_orani_ort"], 0),
        "yanlis_karar_10_kare": yuzde(genis["yanlis_karar_orani_ort"], 0),
        "ornek_baski": ornek,
    }
    return ayar, sonuc_kaydi, rapor


if __name__ == "__main__":
    asama.calistir(ASAMA, govde, "Baskı sırasında kullanım simülasyonu (ana modelin katlama dışı olasılıkları)")
