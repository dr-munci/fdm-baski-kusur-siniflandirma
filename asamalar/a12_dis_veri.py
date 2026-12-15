"""A12 — Dış veri ve Kusursuz sınıfı: SKZ Nozzle_Cam, nimbus200, nimbus İpliklenme eklemesi.

Rapor bölümü 13. Veri setinde kusursuz baskı yok; başka kameralardan alınan kusursuz karelerle bir
"Kusursuz" sınıfı kurulabilir mi? Asıl soru: model kusursuzu mu öğreniyor, yoksa "şu kamera =
Kusursuz" kısa yolunu mu? Bunu sınamak için aynı dış kameradan gelen KUSURLU (İpliklenme) kareler
modele sorulur.

Deney düzeni (1 ve 2): DINOv2 özellikleri + doğrusal sınıflandırıcı (ana modelle aynı C; sentetik
kayma yok). Bizim eğitim verisi: ana bölmenin (veri.bolme("oturum")) test kümesi DIŞINDAKİ kareleri
(eğitim + doğrulama); sınama: ana test kümesi ve eğitimde kullanılmayan dış kareler. İki sütun:
bizim karelerin girişi nesne kırpma / tam kare.

  1. SKZ (gri ton, üstten çekim; 150 iyi + 150 Stringing; baskı oturumu bilgisi yok). SKZ kareleri
     bizim nesne kırpmamıza uymadığından iki sütunda da tam kare (224×336) girer. İlk 100'er kare eğitim.
       kamera : bizim / SKZ kaynağını tek doğrusal sınırla ayırt etme doğruluğu
       A      : Kusursuz yalnızca SKZ'den -> SKZ Stringing karelerinin "Kusursuz" denme oranı
       B      : SKZ Stringing de eğitimde -> SKZ içinde iyi / Stringing ayrımı
  2. nimbus200 (önden, renkli, 256×256; eğitim ve test kareleri FARKLI baskı kayıtlarından).
     Kareler zaten nesneye yakın: olduğu gibi 336×336 girer.
       A, B   : SKZ'deki gibi (B görülmemiş baskılarda ölçülür)
       C      : yalnızca nimbus ile eğitilen kusursuz–İpliklenme ayırıcısı bizim karelere uygulanır (aktarım)
  3. nimbus İpliklenme karelerini (600) eğitime eklemek: ana modelin gün bazlı döngüsünde her
     katlamada eğitime girer (ana_model.gun_bazli(ek_egitim=…)); Kusursuz eklenmez. Ana modelle
     eşleştirilmiş bootstrap farkı. Dış veri hiçbir zaman test gününe girmez (rapor planı kural 6).

Ara ürünler: ciktilar/ozellikler/{skz_tam_*, nimbus_kirpik_*}.npz; bizim özellikler A08/A09'dan.
--yeniden dış özellikleri baştan çıkarır.

Kullanım (çalışma klasörü fdm_v2/):  python -m asamalar.a12_dis_veri [--hizli] [--yeniden]
"""
import numpy as np

from asamalar.a08_dinov2 import TAM_ETIKETI, fark, isaretli, p_metni
from fdm import ana_model, asama, ayarlar, degerlendirme, dis_veri, dogrusal, ozellik, veri
from fdm.degerlendirme import ga_metni, md_tablo, tam_sayi, tr, yuzde

ASAMA = "a12_dis_veri"
KUSURSUZ, IPLIKLENME = dis_veri.KUSURSUZ, dis_veri.IPLIKLENME
GIRISLER = {"obje": "Nesne kırpma", "tam": "Tam kare"}
SKZ_EGITIM = 100          # her SKZ bölümünden eğitime giren kare (kalan 50 sınama)
KAMERA_BIZIM_SKZ = 200    # kamera ayırıcısının eğitimindeki bizim kare sayısı (SKZ deneyi)
KAMERA_BIZIM_NIMBUS = 300
KAMERA_NIMBUS = 150       # her nimbus eğitim bölümünden


def tahminci(x, y):
    """Ana modelin sınıflandırıcısını (ölçekleyici + lojistik regresyon) eğitir; predict fonksiyonu döner."""
    model = dogrusal.egit(x, y)
    return lambda z: np.asarray(model.predict(z), dtype=int)


def pay(tahmin, sinif):
    return float(np.mean(tahmin == sinif))


def skz_deneyi(bizim, y, test, skz, egitim_adedi):
    """SKZ: kamera ayırt edilebilirliği, A (yalnızca iyi kareler), B (iyi + Stringing)."""
    iyi, kusurlu = skz["Kusursuz"], skz["Stringing"]
    n = egitim_adedi
    x_e, y_e, x_t, y_t = bizim[~test], y[~test], bizim[test], y[test]
    # A: Kusursuz yalnızca SKZ'den, kusurlar yalnızca bizden
    f = tahminci(np.concatenate([x_e, iyi[:n]]), np.concatenate([y_e, np.full(n, KUSURSUZ)]))
    t_iyi, t_kusurlu, t_bizim = f(iyi[n:]), f(kusurlu), f(x_t)
    a = {"skz_iyi_kusursuz": pay(t_iyi, KUSURSUZ), "skz_stringing_kusursuz": pay(t_kusurlu, KUSURSUZ),
         "skz_stringing_stringing": pay(t_kusurlu, IPLIKLENME), "bizim_test_kusursuz": pay(t_bizim, KUSURSUZ),
         "bizim_test_dogruluk": float(np.mean(t_bizim == y_t)),
         "skz_iyi_test_kare": int(len(t_iyi)), "skz_stringing_test_kare": int(len(t_kusurlu))}
    # B: SKZ Stringing de eğitime girer; aynı kamera içinde ayırabiliyor mu?
    f = tahminci(np.concatenate([x_e, iyi[:n], kusurlu[:n]]),
                 np.concatenate([y_e, np.full(n, KUSURSUZ), np.full(n, IPLIKLENME)]))
    t_iyi, t_kusurlu, t_bizim = f(iyi[n:]), f(kusurlu[n:]), f(x_t)
    b = {"skz_iyi_kusursuz": pay(t_iyi, KUSURSUZ), "skz_stringing_stringing": pay(t_kusurlu, IPLIKLENME),
         "bizim_test_kusursuz": pay(t_bizim, KUSURSUZ), "bizim_test_dogruluk": float(np.mean(t_bizim == y_t)),
         "skz_iyi_test_kare": int(len(t_iyi)), "skz_stringing_test_kare": int(len(t_kusurlu))}
    # Kamera: tek bir doğrusal sınır kaynağı ne kadar iyi buluyor? (0 = biz, 1 = SKZ)
    bizim_e = x_e[:KAMERA_BIZIM_SKZ]
    kamera = tahminci(np.concatenate([bizim_e, iyi[:n]]), np.r_[np.zeros(len(bizim_e)), np.ones(n)])
    kamera_dogruluk = float(np.mean(np.r_[kamera(x_t) == 0, kamera(kusurlu) == 1]))
    return {"A_yalniz_iyi": a, "B_iyi_ve_stringing": b, "kamera_ayirt_dogrulugu": kamera_dogruluk}


def nimbus_deneyi(bizim, y, test, nimbus):
    """nimbus: kamera ayırt edilebilirliği, A, B (görülmemiş baskılar), C (yalnızca nimbus ile ikili ayırıcı)."""
    k_e, k_t = nimbus["Kusursuz_egitim"], nimbus["Kusursuz_test"]
    i_e, i_t = nimbus["Stringing_egitim"], nimbus["Stringing_test"]
    x_e, y_e, x_t, y_t = bizim[~test], y[~test], bizim[test], y[test]

    f = tahminci(np.concatenate([x_e, k_e]), np.concatenate([y_e, np.full(len(k_e), KUSURSUZ)]))
    t_k, t_i, t_b = f(k_t), f(i_t), f(x_t)
    a = {"nimbus_iyi_kusursuz": pay(t_k, KUSURSUZ), "nimbus_stringing_kusursuz": pay(t_i, KUSURSUZ),
         "nimbus_stringing_stringing": pay(t_i, IPLIKLENME), "bizim_test_kusursuz": pay(t_b, KUSURSUZ),
         "bizim_test_dogruluk": float(np.mean(t_b == y_t))}

    f = tahminci(np.concatenate([x_e, k_e, i_e]),
                 np.concatenate([y_e, np.full(len(k_e), KUSURSUZ), np.full(len(i_e), IPLIKLENME)]))
    t_k, t_i, t_b = f(k_t), f(i_t), f(x_t)
    b = {"nimbus_iyi_kusursuz": pay(t_k, KUSURSUZ), "nimbus_stringing_stringing": pay(t_i, IPLIKLENME),
         "nimbus_stringing_kusursuz": pay(t_i, KUSURSUZ), "bizim_test_kusursuz": pay(t_b, KUSURSUZ),
         "bizim_test_dogruluk": float(np.mean(t_b == y_t)),
         "bizim_stringing_stringing": pay(t_b[y_t == IPLIKLENME], IPLIKLENME)}

    # Bizim verinin tek başına test doğruluğu (dış veri eklenmeden): B satırının karşılaştırması.
    yalniz_bizim = float(np.mean(tahminci(x_e, y_e)(x_t) == y_t))

    # C: yalnızca nimbus ile ikili ayırıcı (0 = kusursuz, 1 = İpliklenme), bizim test karelerine uygulanır.
    ikili = tahminci(np.concatenate([k_e, i_e]), np.r_[np.zeros(len(k_e)), np.ones(len(i_e))])
    c = {"nimbus_test_dogruluk": float(np.mean(np.r_[ikili(k_t) == 0, ikili(i_t) == 1])),
         "bizim_stringing_stringing_der": pay(ikili(x_t[y_t == IPLIKLENME]), 1),
         "bizim_diger_kusurlar_stringing_der": pay(ikili(x_t[y_t != IPLIKLENME]), 1),
         "bizim_stringing_kare": int((y_t == IPLIKLENME).sum()), "bizim_diger_kare": int((y_t != IPLIKLENME).sum())}

    bizim_e = x_e[:KAMERA_BIZIM_NIMBUS]
    dis_e = np.concatenate([k_e[:KAMERA_NIMBUS], i_e[:KAMERA_NIMBUS]])
    kamera = tahminci(np.concatenate([bizim_e, dis_e]), np.r_[np.zeros(len(bizim_e)), np.ones(len(dis_e))])
    kamera_dogruluk = float(np.mean(np.r_[kamera(x_t) == 0, kamera(k_t) == 1, kamera(i_t) == 1]))
    return {"A_yalniz_iyi": a, "B_iyi_ve_stringing": b, "C_yalniz_nimbus_ikili": c,
            "kamera_ayirt_dogrulugu": kamera_dogruluk, "bizim_test_dogruluk_eklemesiz": yalniz_bizim}


# --- Tablolar ---------------------------------------------------------------------------------

def _satir(ad, sonuclar, hucre):
    return [ad, *[hucre(sonuclar[giris]) for giris in GIRISLER]]


def skz_tablosu(s):
    y = lambda v: yuzde(v, 1)
    satirlar = [
        _satir("Kamera kaynağını (biz / SKZ) ayırt etme doğruluğu", s, lambda r: y(r["kamera_ayirt_dogrulugu"])),
        _satir("**A.** Kusursuz yalnızca SKZ'den: SKZ **Stringing** karelerinin \"Kusursuz\" denme oranı", s,
               lambda r: f"**{y(r['A_yalniz_iyi']['skz_stringing_kusursuz'])}**"),
        _satir("A. Bizim test karelerimizin \"Kusursuz\" denme oranı", s, lambda r: y(r["A_yalniz_iyi"]["bizim_test_kusursuz"])),
        _satir("**B.** SKZ Stringing de eğitimde: SKZ içinde iyi / Stringing doğruluğu", s,
               lambda r: f"{y(r['B_iyi_ve_stringing']['skz_iyi_kusursuz'])} / {y(r['B_iyi_ve_stringing']['skz_stringing_stringing'])}"),
        _satir("B. Bizim test karelerimizin \"Kusursuz\" denme oranı", s, lambda r: y(r["B_iyi_ve_stringing"]["bizim_test_kusursuz"])),
        _satir("B. Bizim test doğruluğumuz", s, lambda r: y(r["B_iyi_ve_stringing"]["bizim_test_dogruluk"])),
    ]
    return md_tablo(["", *GIRISLER.values()], satirlar)


def nimbus_secim_tablosu(ozet, secim):
    adlar = {"Kusursuz_egitim": "Kusursuz, eğitim", "Kusursuz_test": "Kusursuz, test",
             "Stringing_egitim": "İpliklenme, eğitim", "Stringing_test": "İpliklenme, test"}
    satirlar = [[adlar[b], ozet[b]["kayit"], tam_sayi(ozet[b]["kare_havuzu"]), tam_sayi(len(secim[b]))]
                for b in dis_veri.NIMBUS_BOLUMLERI]
    return md_tablo(["Bölüm", "Baskı sayısı", "Kare havuzu", "Seçilen kare"], satirlar)


def nimbus_tablosu(s):
    y = lambda v: yuzde(v, 1)
    a, b, c = "A_yalniz_iyi", "B_iyi_ve_stringing", "C_yalniz_nimbus_ikili"
    iplik_kare = next(iter(s.values()))[c]["bizim_stringing_kare"]
    satirlar = [
        _satir("Kamera kaynağını (biz / nimbus) ayırt etme doğruluğu", s, lambda r: y(r["kamera_ayirt_dogrulugu"])),
        _satir("**A.** Kusursuz yalnızca nimbus'tan: nimbus **İpliklenme** karelerine \"Kusursuz\" deme oranı", s,
               lambda r: f"**{y(r[a]['nimbus_stringing_kusursuz'])}**"),
        _satir("**B.** nimbus İpliklenme de eğitimde, görülmemiş baskılarda: kusursuz / İpliklenme doğruluğu", s,
               lambda r: f"{y(r[b]['nimbus_iyi_kusursuz'])} / {y(r[b]['nimbus_stringing_stringing'])}"),
        _satir("B. Bizim test karelerimize \"Kusursuz\" deme oranı", s, lambda r: y(r[b]["bizim_test_kusursuz"])),
        _satir("B. Bizim test doğruluğumuz (nimbus eklenmeden)", s,
               lambda r: f"{y(r[b]['bizim_test_dogruluk'])} ({y(r['bizim_test_dogruluk_eklemesiz'])})"),
        _satir("**C.** Yalnızca nimbus ile eğitilen kusursuz–İpliklenme ayırıcısı: nimbus test doğruluğu", s,
               lambda r: y(r[c]["nimbus_test_dogruluk"])),
        _satir(f"C. Aynı ayırıcı: **bizim** İpliklenme karelerimizi ({iplik_kare}) yakalama oranı", s,
               lambda r: f"**{y(r[c]['bizim_stringing_stringing_der'])}**"),
        _satir("C. Aynı ayırıcı: bizim diğer kusurlu karelerimize İpliklenme deme oranı", s,
               lambda r: y(r[c]["bizim_diger_kusurlar_stringing_der"])),
    ]
    return md_tablo(["", *GIRISLER.values()], satirlar)


def ekleme_tablosu(ana, ekli, farklar, ek_kare):
    sutun = lambda hucre: [hucre(ana), hucre(ekli)]
    satirlar = [
        ["5 sınıf macro-F1 [%95 GA]", *sutun(lambda o: f"{tr(o['macro_f1'])} [{ga_metni(o['macro_f1_ga'])}]")],
        ["4 sınıf macro-F1 [%95 GA]", *sutun(lambda o: f"{tr(o['macro_f1_4'])} [{ga_metni(o['macro_f1_4_ga'])}]")],
        ["Doğruluk", *sutun(lambda o: yuzde(o["dogruluk"]))],
        ["İpliklenme duyarlılığı (recall)", *sutun(lambda o: yuzde(o["sinif_duyarlilik"]["Stringing"]))],
        ["Sınıf F1: " + " / ".join(ayarlar.SINIFLAR),
         *sutun(lambda o: " / ".join(tr(o["sinif_f1"][s], 2) for s in ayarlar.SINIFLAR))],
    ]
    tablo = md_tablo(["Gün bazlı (8 gün)", "Ana model", f"+ nimbus İpliklenme ({tam_sayi(ek_kare)} kare)"], satirlar)
    parca = lambda f: f"{isaretli(f['fark'])} [{isaretli(f['alt'])}, {isaretli(f['ust'])}] ({p_metni(f['p'])})"
    return (f"{tablo}\n\nEşleştirilmiş bootstrap farkı (+ nimbus − ana model; {ayarlar.BOOTSTRAP_TEKRAR} tekrar, oturumlar "
            f"yeniden örneklenir): 5 sınıf {parca(farklar['5'])}; 4 sınıf {parca(farklar['4'])}.")


def govde(hizli, yeniden):
    ornekler, x_obje = ana_model.ozellikler(hizli)
    x_tam = ozellik.cikar(ornekler, "tam", asama.etiket(TAM_ETIKETI, hizli))
    bizim = {"obje": x_obje, "tam": x_tam}
    y = np.array([o.etiket for o in ornekler])
    test_yollari = {o.yol for o in veri.bolme("oturum")["test"]}
    test = np.array([o.yol in test_yollari for o in ornekler])

    # --- 1. SKZ ---
    skz = dis_veri.skz_ozellikleri("tam", hizli, yeniden)
    skz_egitim = SKZ_EGITIM if not hizli else len(skz["Kusursuz"]) * 2 // 3
    skz_sonuc = {giris: skz_deneyi(bizim[giris], y, test, skz, skz_egitim) for giris in GIRISLER}
    for giris, r in skz_sonuc.items():
        print(f"SKZ    {giris:5s} kamera {r['kamera_ayirt_dogrulugu']:.3f}  A: Stringing→Kusursuz "
              f"{r['A_yalniz_iyi']['skz_stringing_kusursuz']:.3f}  B: iyi {r['B_iyi_ve_stringing']['skz_iyi_kusursuz']:.3f} / "
              f"Stringing {r['B_iyi_ve_stringing']['skz_stringing_stringing']:.3f}  bizim test doğr. "
              f"{r['B_iyi_ve_stringing']['bizim_test_dogruluk']:.3f}", flush=True)

    # --- 2. nimbus ---
    nimbus = dis_veri.nimbus_ozellikleri("kirpik", hizli, yeniden)
    ozellik.bellegi_bosalt()
    nimbus_sonuc = {giris: nimbus_deneyi(bizim[giris], y, test, nimbus) for giris in GIRISLER}
    for giris, r in nimbus_sonuc.items():
        a, b, c = r["A_yalniz_iyi"], r["B_iyi_ve_stringing"], r["C_yalniz_nimbus_ikili"]
        print(f"nimbus {giris:5s} kamera {r['kamera_ayirt_dogrulugu']:.3f}  A: İplik.→Kusursuz {a['nimbus_stringing_kusursuz']:.3f}  "
              f"B: {b['nimbus_iyi_kusursuz']:.3f} / {b['nimbus_stringing_stringing']:.3f}  bizim doğr. {b['bizim_test_dogruluk']:.3f}  "
              f"C: nimbus {c['nimbus_test_dogruluk']:.3f}  bizim İplik. {c['bizim_stringing_stringing_der']:.3f}  "
              f"diğer {c['bizim_diger_kusurlar_stringing_der']:.3f}", flush=True)

    # --- 3. nimbus İpliklenme karelerini gün bazlı değerlendirmede eğitime eklemek ---
    ek_x = np.concatenate([nimbus["Stringing_egitim"], nimbus["Stringing_test"]])
    ek_y = np.full(len(ek_x), IPLIKLENME)
    ana = ana_model.katlama_disi(hizli)
    ekli = ana_model.gun_bazli(hizli, ek_egitim=(ek_x, ek_y))
    ana_ozet, ekli_ozet = degerlendirme.ozetle(ana), degerlendirme.ozetle(ekli)
    farklar = fark(ana, ekli)
    for ad, o in (("ana model", ana_ozet), ("+ nimbus İpliklenme", ekli_ozet)):
        print(f"{ad:20s} macro-F1 {o['macro_f1']:.3f} [{o['macro_f1_ga'][0]:.3f}, {o['macro_f1_ga'][1]:.3f}]  doğr. "
              f"{o['dogruluk']:.3f}  İplik. duyarlılık {o['sinif_duyarlilik']['Stringing']:.3f}  F1: "
              + " / ".join(f"{o['sinif_f1'][s]:.2f}" for s in ayarlar.SINIFLAR), flush=True)
    print(f"fark (5 sınıf) {farklar['5']['fark']:+.3f} [{farklar['5']['alt']:+.3f}, {farklar['5']['ust']:+.3f}] p={farklar['5']['p']:.3f}",
          flush=True)

    secim = dis_veri.nimbus_secimi(hizli)
    nimbus_ozet = dis_veri.nimbus_ozeti()
    ayar = {
        "dino": ayarlar.DINO_BASE, "C": ayarlar.DOGRUSAL_C, "bolme": "oturum",
        "bizim_egitim_kare": int((~test).sum()), "bizim_test_kare": int(test.sum()),
        "bizim_egitim": "ana bölmenin test kümesi dışındaki kareleri (eğitim + doğrulama); sentetik kayma yok",
        "skz": {"klasor": str(dis_veri.SKZ), "giris": "tam", "egitim_kare_bolum_basina": skz_egitim,
                "kare": {b: int(len(v)) for b, v in skz.items()}, "kamera_bizim_kare": KAMERA_BIZIM_SKZ},
        "nimbus": {"klasor": str(dis_veri.NIMBUS), "giris": "kirpik", "kare": {b: int(len(v)) for b, v in nimbus.items()},
                   "kamera_bizim_kare": KAMERA_BIZIM_NIMBUS, "kamera_nimbus_kare_bolum_basina": KAMERA_NIMBUS},
        "ekleme": {"ek_kare": int(len(ek_x)), "etiket": "Stringing", "bootstrap_tekrar": ayarlar.BOOTSTRAP_TEKRAR},
    }
    sonuc = {
        "skz": skz_sonuc,
        "nimbus": nimbus_sonuc,
        "nimbus_secim": nimbus_ozet,
        "nimbus_ekleme": {"ana": ana_ozet, "nimbus_ekli": ekli_ozet, "eslestirilmis": farklar},
    }
    obje = nimbus_sonuc["obje"]
    rapor = {
        "skz_tablosu": skz_tablosu(skz_sonuc),
        "nimbus_secim_tablosu": nimbus_secim_tablosu(nimbus_ozet, secim),
        "nimbus_tablosu": nimbus_tablosu(nimbus_sonuc),
        "nimbus_ekleme_tablosu": ekleme_tablosu(ana_ozet, ekli_ozet, farklar, len(ek_x)),
        "skz_a_stringing_kusursuz": yuzde(skz_sonuc["obje"]["A_yalniz_iyi"]["skz_stringing_kusursuz"], 0),
        "nimbus_a_stringing_kusursuz": yuzde(obje["A_yalniz_iyi"]["nimbus_stringing_kusursuz"], 0),
        "nimbus_b_kusursuz": yuzde(obje["B_iyi_ve_stringing"]["nimbus_iyi_kusursuz"]),
        "nimbus_b_ipliklenme": yuzde(obje["B_iyi_ve_stringing"]["nimbus_stringing_stringing"]),
        "nimbus_c_bizim_ipliklenme": yuzde(obje["C_yalniz_nimbus_ikili"]["bizim_stringing_stringing_der"], 0),
        "nimbus_c_bizim_diger": yuzde(obje["C_yalniz_nimbus_ikili"]["bizim_diger_kusurlar_stringing_der"]),
        "macro_f1_ana": tr(ana_ozet["macro_f1"]),
        "macro_f1_nimbus_ekli": tr(ekli_ozet["macro_f1"]),
        "ekleme_farki": isaretli(farklar["5"]["fark"]),
        "ekleme_p": p_metni(farklar["5"]["p"]),
    }
    return ayar, sonuc, rapor


if __name__ == "__main__":
    asama.calistir(ASAMA, govde, "Dış veri: SKZ ve nimbus200 ile Kusursuz sınıfı, kamera kısa yolu, İpliklenme eklemesi")
