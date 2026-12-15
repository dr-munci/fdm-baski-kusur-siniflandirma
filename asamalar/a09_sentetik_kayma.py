"""A09 — Sentetik katman kayması: ana ayar, varyantlar, DINOv2-large; Cracking ↔ Layer_shifting.

Rapor bölümü 10. Hepsi gün bazlı (8 katlama), DINOv2 nesne kırpma özellikleri + lojistik regresyon:
  ana ayar        : kaynak Cracking + Warping, her 3 kareden biri, kayma %6–14 (fdm.ana_model)
  varyantlar      : fdm.sentetik.VARYANTLAR içindeki diğer ayarlar (kaynak sınıfı, adet, kayma)
  sentetik yok    : A08'in nesne kırpma satırı
  DINOv2-large    : ana ayar, büyük omurga
Ana ayar önceden sabitlenmiştir; varyantlar yalnızca duyarlılık analizi içindir (seçim yapılmaz).
Dış veri (nimbus İpliklenme) burada YOKTUR; o A12'nin işidir.

Ara ürünler: ciktilar/onbellek/sentetik_<varyant>/, ciktilar/ozellikler/sentetik_<varyant>[_large].npz,
dinov2_obje_large.npz, ciktilar/katlamalar/{ana_model, sentetik_<varyant>, ana_model_large}.npz|json.
A07 sonuçları sonradan gelirse aşama yeniden çalıştırılır: hepsi önbellekten okunur, yalnızca
EfficientNet-B0 karşılaştırma satırları eklenir.

Kullanım (çalışma klasörü fdm_v2/):  python -m asamalar.a09_sentetik_kayma [--hizli] [--yeniden]
"""
from collections import Counter

import numpy as np
from PIL import Image

from asamalar.a08_dinov2 import ESA_ADI, baslik_satiri, esa_farki, esa_tam_kare, fark, fark_maddesi
from fdm import ana_model, asama, ayarlar, cizim, degerlendirme, nesne, ozellik, sentetik
from fdm.degerlendirme import md_tablo, tam_sayi, tr

ASAMA = "a09_sentetik_kayma"
CRACKING, KAYMA = ayarlar.SINIFLAR.index("Cracking"), ayarlar.SINIFLAR.index("Layer_shifting")
SENTETIKSIZ = "sentetik_yok"
BUYUK = "ana_large"
BUYUK_KATLAMA = ana_model.KATLAMA_ADI + ana_model.BUYUK_EKI


def satir_ozeti(sonuc, sentetik_kare):
    """Varyant tablosunun bir satırı için sayılar (tam özet + iki yönlü karışıklık sayıları)."""
    ozet = degerlendirme.ozetle(sonuc)
    matris = np.asarray(ozet["karisiklik"])
    ozet["cracking_ls"] = int(matris[CRACKING, KAYMA])
    ozet["ls_cracking"] = int(matris[KAYMA, CRACKING])
    ozet["sentetik_kare"] = int(sentetik_kare)
    return ozet


def varyant_tablosu(ozetler, adlar):
    satirlar = []
    for anahtar, ad in adlar.items():
        o = ozetler[anahtar]
        kalin = "**" if anahtar == sentetik.ANA else ""
        satirlar.append([ad, f"{kalin}{tr(o['macro_f1'])}{kalin}", tr(o["sinif_f1"]["Cracking"], 2),
                         tr(o["sinif_f1"]["Layer_shifting"], 2), o["cracking_ls"], o["ls_cracking"]])
    return md_tablo(["Varyant", "Macro-F1", "Cracking F1", "Layer_shifting F1", "Cracking→LS", "LS→Cracking"], satirlar)


def gun_duzeni(ornekler):
    """Cracking ve Layer_shifting'in günlere dağılımı: (Markdown tablo, ham satırlar)."""
    sayac = Counter((o.gun, o.sinif) for o in ornekler)
    gunler = sorted({o.gun for o in ornekler})
    gun_metni = lambda gun: f"{gun[6:]}.{gun[4:6]}.{gun[:4]}"
    hucre = lambda n: tam_sayi(n) if n else "–"
    satirlar, ham, digerleri = [], [], []
    for gun in gunler:
        diger = {s: sayac[(gun, s)] for s in ayarlar.SINIFLAR if s not in ("Cracking", "Layer_shifting") and sayac[(gun, s)]}
        kayit = {"gun": gun, "Cracking": sayac[(gun, "Cracking")], "Layer_shifting": sayac[(gun, "Layer_shifting")],
                 "diger": diger}
        ham.append(kayit)
        if not (kayit["Cracking"] or kayit["Layer_shifting"]):
            digerleri.append(kayit)
            continue
        satirlar.append([gun_metni(gun), hucre(kayit["Cracking"]), hucre(kayit["Layer_shifting"]),
                         ", ".join(f"{s} {tam_sayi(n)}" for s, n in diger.items()) or "–"])
    if digerleri:
        toplam = Counter()
        for kayit in digerleri:
            toplam.update(kayit["diger"])
        satirlar.append([f"diğer {len(digerleri)} gün", "–", "–",
                         ", ".join(f"{s} {tam_sayi(toplam[s])}" for s in ayarlar.SINIFLAR if toplam[s])])
    tablo = md_tablo(["Gün", "Cracking", "Layer_shifting", "Diğer sınıflar"], satirlar, ["l", "r", "r", "l"])
    return tablo, ham


def sekil_sentetik_ornek(ciftler, hizli):
    """Üç kaynak nesne kırpması (üst) ve sentetik kaymış hâlleri (alt)."""
    import matplotlib.pyplot as plt

    cizim.stil()
    # Kaynak sınıfların her birinden örnek olsun: listenin başı, ortası ve sonu.
    secilen = [ciftler[i] for i in sorted({0, len(ciftler) // 2, len(ciftler) - 1})]
    sekil, eksenler = plt.subplots(2, len(secilen), figsize=(3.1 * len(secilen), 6.4), squeeze=False)
    for sutun, (kaynak, hedef) in enumerate(secilen):
        with Image.open(hedef) as goruntu:
            uretilen = goruntu.convert("RGB")
        for satir, (goruntu, ad) in enumerate(((nesne.kirpma_yukle(kaynak), f"Kaynak: {ayarlar.GORUNEN_AD[kaynak.sinif]}"),
                                               (uretilen, "Sentetik katman kayması"))):
            eksenler[satir, sutun].imshow(goruntu)
            eksenler[satir, sutun].set_title(ad, fontsize=9)
            eksenler[satir, sutun].axis("off")
    sekil.tight_layout()
    return cizim.kaydet(sekil, "a09_sentetik_ornek", hizli)


def sekil_karisiklik(ozet, hizli):
    sekil, _ = cizim.karisiklik_matrisi(
        ozet["karisiklik"], baslik=f"Ana ayar, gün bazlı (macro-F1 {tr(ozet['macro_f1'])})")
    return cizim.kaydet(sekil, "a09_karisiklik", hizli)


def govde(hizli, yeniden):
    ornekler, x = ana_model.ozellikler(hizli)
    onbellek = dict(hizli=hizli, yeniden=yeniden)

    # --- base omurga: ana ayar, varyantlar, sentetik yok ---
    sonuclar, ozetler, adlar = {}, {}, {}
    for varyant in sentetik.VARYANTLAR:
        x_s, kaynak_gunler, _ = ana_model.sentetik(hizli, varyant, yeniden=yeniden)
        if varyant == sentetik.ANA:
            sonuclar[varyant] = ana_model.katlama_disi(**onbellek)
        else:
            sonuclar[varyant] = ana_model.onbellekli_gun_bazli(
                f"sentetik_{varyant}", x, ornekler, (x_s, kaynak_gunler), **onbellek,
                kunye={"sentetik_etiketi": ana_model.sentetik_etiketi(hizli, varyant), "varyant": varyant})
        ozetler[varyant] = satir_ozeti(sonuclar[varyant], len(x_s))
        aciklama = f"{sentetik.VARYANT_ACIKLAMA[varyant]} ({tam_sayi(len(x_s))} sentetik kare)"
        adlar[varyant] = f"**Ana ayar** — {aciklama}" if varyant == sentetik.ANA else aciklama
    sonuclar[SENTETIKSIZ] = ana_model.onbellekli_gun_bazli(
        ana_model.OZELLIK_ETIKETI, x, ornekler, **onbellek,
        kunye={"ozellik_etiketi": ana_model.ozellik_etiketi(hizli), "giris": "obje"})
    ozetler[SENTETIKSIZ] = satir_ozeti(sonuclar[SENTETIKSIZ], 0)
    adlar[SENTETIKSIZ] = "Sentetik yok (A08, nesne kırpma)"

    # --- DINOv2-large, ana ayar ---
    ozellik.bellegi_bosalt()
    _, x_buyuk = ana_model.ozellikler(hizli, ayarlar.DINO_LARGE, yeniden=yeniden)
    xs_buyuk, gunler_buyuk, _ = ana_model.sentetik(hizli, sentetik.ANA, ayarlar.DINO_LARGE)
    ozellik.bellegi_bosalt()
    sonuclar[BUYUK] = ana_model.onbellekli_gun_bazli(
        BUYUK_KATLAMA, x_buyuk, ornekler, (xs_buyuk, gunler_buyuk), **onbellek,
        kunye={"ozellik_etiketi": ana_model.ozellik_etiketi(hizli, ayarlar.DINO_LARGE), "dino": ayarlar.DINO_LARGE,
               "sentetik_etiketi": ana_model.sentetik_etiketi(hizli, sentetik.ANA, ayarlar.DINO_LARGE)})
    ozetler[BUYUK] = satir_ozeti(sonuclar[BUYUK], len(xs_buyuk))
    adlar[BUYUK] = "DINOv2-**large**, ana ayar"

    for anahtar, o in ozetler.items():
        print(f"{anahtar:22s} macro-F1 {o['macro_f1']:.3f}  4 sınıf {o['macro_f1_4']:.3f}  doğr. {o['dogruluk']:.3f}  "
              f"Crack {o['sinif_f1']['Cracking']:.2f}  LS {o['sinif_f1']['Layer_shifting']:.2f}  "
              f"C→LS {o['cracking_ls']}  LS→C {o['ls_cracking']}  (sentetik {o['sentetik_kare']})", flush=True)

    # --- eşleştirilmiş bootstrap ---
    ana, ana_ozet = sonuclar[sentetik.ANA], ozetler[sentetik.ANA]
    farklar = {"ana_sentetiksiz": fark(sonuclar[SENTETIKSIZ], ana), "ana_large": fark(ana, sonuclar[BUYUK])}
    maddeler = [fark_maddesi("Ana ayar", "sentetiksiz nesne kırpma", farklar["ana_sentetiksiz"])]
    esa, esa_notu = esa_tam_kare(hizli)
    if esa is not None:
        farklar_esa, hata = esa_farki(esa, ana)
        if farklar_esa is None:
            esa_notu = hata
        else:
            farklar["ana_esa"] = farklar_esa
            maddeler.append(fark_maddesi("Ana ayar", f"{ESA_ADI} ({len(esa)} tohum ortalaması)", farklar_esa))
    if "ana_esa" not in farklar:
        maddeler.append(f"- *{esa_notu}*")
    maddeler.append(fark_maddesi("DINOv2-large", "DINOv2-base (ikisi de ana ayar)", farklar["ana_large"]))
    maddeler.append("- Fark = ikinci yöntem − birinci yöntem; köşeli parantez %95 eşleştirilmiş bootstrap aralığı "
                    f"({ayarlar.BOOTSTRAP_TEKRAR} tekrar, oturumlar yeniden örneklenir), p iki yönlü.")

    duzen_tablosu, duzen = gun_duzeni(ornekler)
    ciftler = ana_model.sentetik_ciftleri(hizli)
    sekiller = [sekil_sentetik_ornek(ciftler, hizli), sekil_karisiklik(ana_ozet, hizli)]

    ana_ayar = sentetik.VARYANTLAR[sentetik.ANA]
    ayar = {
        "dino": ayarlar.DINO_BASE, "dino_buyuk": ayarlar.DINO_LARGE, "C": ayarlar.DOGRUSAL_C,
        "ana_ayar": {"kaynak_siniflar": list(ana_ayar[0]), "her_kac": ana_ayar[1], "kayma_araligi": list(ana_ayar[2])},
        "varyantlar": {ad: {"kaynak_siniflar": list(v[0]), "her_kac": v[1], "kayma_araligi": list(v[2])}
                       for ad, v in sentetik.VARYANTLAR.items()},
        "ozellik_etiketi": ana_model.ozellik_etiketi(hizli), "sentetik_etiketi": ana_model.sentetik_etiketi(hizli),
        "kare": len(ornekler), "bootstrap_tekrar": ayarlar.BOOTSTRAP_TEKRAR,
    }
    sonuc = {
        "ana": {**ana_ozet, "siniflar": ayarlar.SINIFLAR, "katlama_dosyasi": ana_model.KATLAMA_ADI},
        "varyantlar": {anahtar: {**o, "ad": adlar[anahtar].replace("**", "")} for anahtar, o in ozetler.items()},
        "eslestirilmis": farklar,
        "esa_notu": esa_notu,
        "gun_duzeni": duzen,
        "sekiller": [yol.name for yol in sekiller],
    }
    rapor = {
        "varyant_tablosu": varyant_tablosu(ozetler, adlar),
        "baslik_satirlari": [baslik_satiri(f"**{ana_model.BASLIK}**", ana_ozet)],
        "eslestirilmis": "\n".join(maddeler),
        "gun_duzeni_tablosu": duzen_tablosu,
        "sentetik_kare": ana_ozet["sentetik_kare"],
        "macro_f1_ana": tr(ana_ozet["macro_f1"]),
        "macro_f1_4_ana": tr(ana_ozet["macro_f1_4"]),
        "macro_f1_sentetiksiz": tr(ozetler[SENTETIKSIZ]["macro_f1"]),
        "macro_f1_large": tr(ozetler[BUYUK]["macro_f1"]),
        "ls_f1_ana": tr(ana_ozet["sinif_f1"]["Layer_shifting"], 2),
        "ls_f1_sentetiksiz": tr(ozetler[SENTETIKSIZ]["sinif_f1"]["Layer_shifting"], 2),
    }
    return ayar, sonuc, rapor


if __name__ == "__main__":
    asama.calistir(ASAMA, govde, "Sentetik katman kayması: ana ayar, varyantlar, DINOv2-large; gün bazlı")
