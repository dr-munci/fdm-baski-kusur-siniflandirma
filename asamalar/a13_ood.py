"""A13 — "Eğitim verisine benzemiyor" (dağılım dışı, OOD) dedektörü ve Kusursuz sınıfı: dört model.

Rapor bölümü 14. Model tanımadığı bir kameradan gelen görüntüde yanlış ama kendinden emin bir karar
vermek yerine susabilir mi?

  A  5 sınıf (ana model)             DINOv2 + nesne kırpma + sentetik kayma + lojistik regresyon
  B  6 sınıf (+ Kusursuz, deneysel)  A + nimbus eğitim kayıtlarının kusursuz ("Kusursuz") ve İpliklenme kareleri
  C  5 sınıf + OOD dedektörü         A; kare eğitim verisine benzemiyorsa karar verilmez
  D  6 sınıf + OOD dedektörü         B; dedektörün referansına nimbus eğitim kareleri de girer

Dedektör: DINOv2 özelliklerinde en yakın k = 10 eğitim karesine ortalama kosinüs uzaklığı (fdm.ood.KnnOOD).
Eşik: bizim karelerin gün bazlı KATLAMA DIŞI uzaklıklarının 95. yüzdeliği (her kare, kendi çekim günü
dışındaki karelere sorulur) — yeni bir günde bizim karelerin ~%5'i reddedilir. Eşik yalnızca bizim
veriden gelir; dış verilere bakılmaz. Karşılaştırma dedektörü: Mahalanobis (PCA 64 + Ledoit-Wolf).
Dedektör TÜRÜ (kNN) önceki turda dış verilere bakılarak seçilmişti; AUROC'lar bu yüzden iyimserdir.

Ölçümler
  bizim veri : gün bazlı 8 katlama (A: ana_model.katlama_disi; B: aynı döngü + nimbus eğitim kareleri).
               Macro-F1 bizim 5 sınıf üzerinden; "Kusursuz" tahmini yanlış sayılır.
  dış veri   : nimbus TEST kayıtları (eğitimde hiç kullanılmayan baskılar) ve SKZ (tamamen dış kamera).
               Kareler arayüzle aynı yoldan geçer (nesne kırpma -> DINOv2; fdm.ozellik giris="arayuz"):
               ölçülen, arayüze bir nimbus ya da SKZ fotoğrafı yüklendiğinde olacak olandır. Dış karelere
               tüm bizim veriyle (B, D: + nimbus eğitim kareleri) eğitilen model ve dedektör uygulanır.
  kararlar   : dedektör reddi > "emin değilim" (en yüksek olasılık < 0,70) > sınıf.

Ara ürünler: ciktilar/ozellikler/{nimbus_arayuz_*, skz_arayuz_*}.npz. --yeniden bunları baştan çıkarır.
Kullanım (çalışma klasörü fdm_v2/):  python -m asamalar.a13_ood [--hizli] [--yeniden]
"""
import numpy as np
from sklearn.metrics import roc_auc_score

from fdm import ana_model, asama, ayarlar, degerlendirme, dis_veri, dogrusal, ood, ozellik, sentetik
from fdm.degerlendirme import md_tablo, tr, yuzde

ASAMA = "a13_ood"
KUSURSUZ, IPLIKLENME = dis_veri.KUSURSUZ, dis_veri.IPLIKLENME
OOD_YUZDELIK = 0.95
MODELLER = {   # ad -> (taban model, dedektör açık mı, tablo adı)
    "A": ("A", False, "A: 5 sınıf (ana)"),
    "B": ("B", False, "B: 6 sınıf (+ nimbus Kusursuz)"),
    "C": ("A", True, "C: 5 sınıf + OOD"),
    "D": ("B", True, "D: 6 sınıf + OOD"),
}
DIS_KUMELER = {   # anahtar -> (kaynak, bölüm, ad)
    "nimbus_kusursuz": ("nimbus", "Kusursuz_test", "nimbus kusursuz (test kayıtları)"),
    "nimbus_ipliklenme": ("nimbus", "Stringing_test", "nimbus İpliklenme (test kayıtları)"),
    "skz_kusursuz": ("skz", "Kusursuz", "SKZ kusursuz"),
    "skz_ipliklenme": ("skz", "Stringing", "SKZ İpliklenme"),
}
DEDEKTORLER = {"knn": ("Kosinüs kNN (k = 10)", ood.KnnOOD), "mahalanobis": ("Mahalanobis (PCA 64)", ood.MahalanobisOOD)}
PAYLAR = (("kusursuz", "Kusursuz"), ("ipliklenme", "İpliklenme"), ("diger_kusur", "başka kusur"),
          ("emin_degilim", "emin değil"), ("ood_reddi", "reddedilir"))


def hizala(sonuc, ornekler):
    """Gün sırasındaki sonuç sözlüğünü ornekler sırasına çevirir: (tahmin, güven)."""
    konum = {str(yol): i for i, yol in enumerate(sonuc["yollar"])}
    sira = np.array([konum[str(o.yol)] for o in ornekler])
    olasilik = np.asarray(sonuc["olasilik"])[sira]
    return olasilik.argmax(axis=1), olasilik.max(axis=1)


def paylar(tahmin, guven, red, esik):
    """Kararların dağılımı: Kusursuz / İpliklenme / başka kusur / emin değilim / dedektör reddi (toplam 1)."""
    karar_yok = red | (guven < esik)
    return {
        "kusursuz": float(np.mean((tahmin == KUSURSUZ) & ~karar_yok)),
        "ipliklenme": float(np.mean((tahmin == IPLIKLENME) & ~karar_yok)),
        "diger_kusur": float(np.mean((tahmin != KUSURSUZ) & (tahmin != IPLIKLENME) & ~karar_yok)),
        "emin_degilim": float(np.mean((guven < esik) & ~red)),
        "ood_reddi": float(np.mean(red)),
        "kare": int(len(tahmin)),
    }


def pay_metni(p, alt_sinir=0.005):
    """ "%93 Kusursuz, %3 İpliklenme, %3 emin değil" — büyükten küçüğe, %0,5 altı atlanır."""
    parcalar = sorted(((p[anahtar], ad) for anahtar, ad in PAYLAR if p[anahtar] >= alt_sinir), reverse=True)
    return ", ".join(f"{yuzde(oran, 0)} {ad}" for oran, ad in parcalar)


def model_tablosu(sonuclar):
    satirlar = []
    for ad, (_, dedektorlu, baslik) in MODELLER.items():
        r = sonuclar[ad]
        satirlar.append([baslik, tr(r["bizim_macro_f1"]),
                         f"{yuzde(r['bizim_kapsama'], 0)} / {yuzde(r['bizim_kabulde_dogruluk'], 0)}",
                         yuzde(r["bizim_ood_reddi"], 0) if dedektorlu else "–",
                         *[pay_metni(r["dis"][kume]) for kume in DIS_KUMELER]])
    basliklar = ["Model", "Bizim macro-F1", "Bizim kapsama / kabulde doğruluk", "Bizim karelerde red",
                 "nimbus kusursuz →", "nimbus İpliklenme →", "SKZ kusursuz →", "SKZ İpliklenme →"]
    return md_tablo(basliklar, satirlar, ["l", "r", "r", "r", "l", "l", "l", "l"])


def dedektor_tablosu(karsilastirma):
    satirlar = []
    for anahtar, (ad, _) in DEDEKTORLER.items():
        k = karsilastirma[anahtar]
        satirlar.append([ad, yuzde(k["bizim_red"], 0),
                         *[f"{tr(k['dis'][kume]['auroc'], 2)} / {yuzde(k['dis'][kume]['red'], 0)}" for kume in DIS_KUMELER]])
    basliklar = ["Dedektör", "Bizim karelerde red", *[f"{ad}: AUROC / red" for _, _, ad in DIS_KUMELER.values()]]
    return md_tablo(basliklar, satirlar)


def govde(hizli, yeniden):
    ornekler, x = ana_model.ozellikler(hizli)
    x_s, _, _ = ana_model.sentetik(hizli)
    y = np.array([o.etiket for o in ornekler])
    gunler = np.array([o.gun for o in ornekler])
    esik = ana_model.ESIK

    # Dış kareler arayüz yolundan
    kaynaklar = {"nimbus": dis_veri.nimbus_ozellikleri("arayuz", hizli, yeniden),
                 "skz": dis_veri.skz_ozellikleri("arayuz", hizli, yeniden)}
    ozellik.bellegi_bosalt()
    dis = {kume: kaynaklar[kaynak][bolum] for kume, (kaynak, bolum, _) in DIS_KUMELER.items()}
    ek_x, ek_y = dis_veri.kusursuz_eki(hizli)

    # --- bizim veri, gün bazlı: kararlar ve katlama dışı uzaklıklar ---
    katlama_disi = {"A": ana_model.katlama_disi(hizli), "B": ana_model.gun_bazli(hizli, ek_egitim=(ek_x, ek_y))}
    bizim = {}
    for taban, ek in (("A", None), ("B", ek_x)):
        tahmin, guven = hizala(katlama_disi[taban], ornekler)
        bizim[taban] = {"tahmin": tahmin, "guven": guven, "uzaklik": ood.gun_bazli_uzaklik(x, gunler, ek)}

    # --- dış veri için modeller: tüm bizim veri (B: + nimbus eğitim kayıtları) ---
    x5 = np.concatenate([x, x_s])
    y5 = np.concatenate([y, np.full(len(x_s), sentetik.KAYMA_ETIKETI)])
    son = {"A": (dogrusal.egit(x5, y5), ood.KnnOOD().fit(x)),
           "B": (dogrusal.egit(np.concatenate([x5, ek_x]), np.concatenate([y5, ek_y])),
                 ood.KnnOOD().fit(np.concatenate([x, ek_x])))}
    dis_cikti = {}
    for taban, (model, dedektor) in son.items():
        for kume, x_dis in dis.items():
            olasilik = dogrusal.olasiliklar(model, x_dis, len(dis_veri.ALTI_SINIF))
            dis_cikti[taban, kume] = (olasilik.argmax(axis=1), olasilik.max(axis=1), dedektor.uzaklik(x_dis))

    sonuclar = {}
    for ad, (taban, dedektorlu, baslik) in MODELLER.items():
        b = bizim[taban]
        kesme = ood.esik(b["uzaklik"], OOD_YUZDELIK) if dedektorlu else np.inf
        red = b["uzaklik"] > kesme
        kabul = ~red & (b["guven"] >= esik)
        satir = {
            "ad": baslik, "taban": taban, "dedektor": dedektorlu,
            "bizim_macro_f1": degerlendirme.macro_f1(y, b["tahmin"]),
            "bizim_dogruluk": float(np.mean(b["tahmin"] == y)),
            "bizim_kusursuz_denen": float(np.mean(b["tahmin"] == KUSURSUZ)),
            "bizim_kapsama": float(kabul.mean()),
            "bizim_kabulde_dogruluk": float(np.mean(b["tahmin"][kabul] == y[kabul])) if kabul.any() else None,
            "bizim_ood_reddi": float(red.mean()),
            "ood_esigi": float(kesme) if dedektorlu else None,
            "dis": {},
        }
        for kume in DIS_KUMELER:
            tahmin, guven, uzaklik = dis_cikti[taban, kume]
            satir["dis"][kume] = paylar(tahmin, guven, uzaklik > kesme, esik)
        sonuclar[ad] = satir
        print(f"\n{baslik}: bizim F1 {satir['bizim_macro_f1']:.3f}  doğr. {satir['bizim_dogruluk']:.3f}  kapsama "
              f"{satir['bizim_kapsama']:.3f}  kabulde doğr. {satir['bizim_kabulde_dogruluk']:.3f}  red {satir['bizim_ood_reddi']:.3f}  "
              f"bizim karelere Kusursuz {satir['bizim_kusursuz_denen']:.4f}  eşik {satir['ood_esigi']}", flush=True)
        for kume, p in satir["dis"].items():
            print(f"   {DIS_KUMELER[kume][2]:36s} Kusursuz {p['kusursuz']:.3f}  İplik. {p['ipliklenme']:.3f}  diğer "
                  f"{p['diger_kusur']:.3f}  emin değil {p['emin_degilim']:.3f}  red {p['ood_reddi']:.3f}", flush=True)

    # --- dedektör türü karşılaştırması (referans: yalnızca bizim kareler; C modelinin dedektörü) ---
    karsilastirma = {}
    for anahtar, (ad, sinif) in DEDEKTORLER.items():
        ic = bizim["A"]["uzaklik"] if anahtar == "knn" else ood.gun_bazli_uzaklik(x, gunler, dedektor=sinif)
        kesme = ood.esik(ic, OOD_YUZDELIK)
        tam = sinif().fit(x)
        kayit = {"ad": ad, "esik": kesme, "bizim_red": float(np.mean(ic > kesme)), "dis": {}}
        for kume, x_dis in dis.items():
            uzaklik = tam.uzaklik(x_dis)
            auroc = roc_auc_score(np.r_[np.zeros(len(ic)), np.ones(len(uzaklik))], np.r_[ic, uzaklik])
            kayit["dis"][kume] = {"auroc": float(auroc), "red": float(np.mean(uzaklik > kesme)),
                                  "uzaklik_ortanca": float(np.median(uzaklik))}
        karsilastirma[anahtar] = kayit
        print(f"\n{ad}: eşik {kesme:.3f}  " + "  ".join(
            f"{kume} AUROC {k['auroc']:.3f} red {k['red']:.3f}" for kume, k in kayit["dis"].items()), flush=True)

    ayar = {
        "esik": esik, "ood_k": ayarlar.OOD_K, "ood_yuzdelik": OOD_YUZDELIK, "dino": ayarlar.DINO_BASE,
        "dis_giris": "arayuz (nesne kırpma -> DINOv2)", "kare": int(len(y)),
        "nimbus_egitim_kare": int(len(ek_x)), "dis_kare": {kume: int(len(v)) for kume, v in dis.items()},
        "dis_kumeler": {kume: ad for kume, (_, _, ad) in DIS_KUMELER.items()},
        "not": "Bizim veri gün bazlı katlama dışı; dış karelere tüm bizim veriyle eğitilen model uygulanır.",
    }
    yuvarla = lambda dizi: np.round(np.asarray(dizi, dtype=float), 4).tolist()
    sonuc = {
        "modeller": sonuclar,
        "dedektor_karsilastirma": karsilastirma,
        # Arayüzdeki uzaklık dağılımı grafiği için (C modelinin dedektörü)
        "uzakliklar": {"esik": sonuclar["C"]["ood_esigi"], "bizim": yuvarla(bizim["A"]["uzaklik"]),
                       **{kume: yuvarla(dis_cikti["A", kume][2]) for kume in DIS_KUMELER}},
    }
    c, knn, mah = sonuclar["C"], karsilastirma["knn"], karsilastirma["mahalanobis"]
    aralik = lambda k, alan, bicim: " – ".join(bicim(f(v[alan] for v in k["dis"].values())) for f in (min, max))
    rapor = {
        "tablo": model_tablosu(sonuclar),
        "dedektor_karsilastirma": dedektor_tablosu(karsilastirma),
        "ood_esigi": tr(c["ood_esigi"]),
        "bizim_red": yuzde(c["bizim_ood_reddi"], 0),
        "skz_red": yuzde(min(c["dis"]["skz_kusursuz"]["ood_reddi"], c["dis"]["skz_ipliklenme"]["ood_reddi"]), 0),
        "nimbus_red": " – ".join(yuzde(v, 0) for v in sorted(c["dis"][k]["ood_reddi"] for k in ("nimbus_kusursuz", "nimbus_ipliklenme"))),
        "knn_auroc": aralik(knn, "auroc", lambda v: tr(v, 2)),
        "mahalanobis_auroc": aralik(mah, "auroc", lambda v: tr(v, 2)),
        "macro_f1_a": tr(sonuclar["A"]["bizim_macro_f1"]),
        "macro_f1_b": tr(sonuclar["B"]["bizim_macro_f1"]),
        "bizim_kusursuz_denen_b": yuzde(sonuclar["B"]["bizim_kusursuz_denen"]),
    }
    return ayar, sonuc, rapor


if __name__ == "__main__":
    asama.calistir(ASAMA, govde, "Dağılım dışı dedektörü ve Kusursuz sınıfı: 5/6 sınıf × dedektörlü/dedektörsüz dört model")
