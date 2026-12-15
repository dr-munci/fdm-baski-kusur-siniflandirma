"""A16 — Son model: arayüzün ve canlı izlemenin kullandığı modeller.

Rapor bölümü 17. İki paket üretilir (fdm.tahmin okur):
  ciktilar/agirliklar/ana_model.joblib       5 sınıf. Ana bölmenin (veri.bolme("oturum")) eğitim +
      doğrulama kareleri ve YALNIZCA onlardan üretilen sentetik katman kayması. Ana test kümesi
      eğitimde, sentetik kaynaklarda ve dedektörde yoktur: arayüzdeki "test örnekleri" modelin hiç
      görmediği baskılardır.
  ciktilar/agirliklar/kusursuz_model.joblib  6 sınıf, deneysel. Yukarıdakine ek olarak nimbus eğitim
      kayıtlarının kusursuz kareleri ("Kusursuz") ve İpliklenme kareleri (arayüz yolundan özellik).
Paket anahtarları: olcekleyici, siniflandirici, siniflar, ood, ood_esigi, kunye.

Dağılım dışı dedektörü: kosinüs kNN (k = ayarlar.OOD_K); referans = modelin eğitimindeki gerçek kareler
(sentetikler hariç; 6 sınıflı modelde + nimbus kareleri). Eşik A13'teki C / D modellerinin eşiğiyle
aynıdır: bizim TÜM karelerin gün bazlı katlama dışı uzaklıklarının 95. yüzdeliği (her kare, kendi çekim
günü dışındaki karelere sorulur). Bu hesapta test karelerinin özellikleri de yer alır (etiketleri değil);
dış verilere bakılmaz. Yalnızca eğitim + doğrulama kareleriyle aynı hesap belirgin biçimde daha gevşek bir
eşik verir (referans küçülünce tek baskılı günler çok uzak görünür); o değer karşılaştırma için künyeye
ve sonuç dosyasına yazılır ("ood_esigi_test_haric"), A15 iki eşikle de sayım verir.

Ölçüm: ana test kümesinde macro-F1, doğruluk, eşik 0,70 kapsaması ve dedektörün red oranı.
Model seçimi ya da ayar burada yapılmaz; hiperparametreler ana modelle aynıdır (fdm.ana_model).

Ara ürün: nimbus arayüz özellikleri (ciktilar/ozellikler/nimbus_arayuz_*.npz). --yeniden onları da siler.
Kullanım (çalışma klasörü fdm_v2/):  python -m asamalar.a16_son_model [--hizli] [--yeniden]
"""
from datetime import datetime

import joblib
import numpy as np

from fdm import ana_model, asama, ayarlar, degerlendirme, dis_veri, dogrusal, ood, sentetik, tahmin, veri
from fdm.degerlendirme import md_tablo, tam_sayi, tr, yuzde

ASAMA = "a16_son_model"
OOD_YUZDELIK = 0.95


def _test_olcumu(paket, x_test, y_test, esik=ana_model.ESIK):
    """Bir paketin ana test kümesindeki skoru (özellikler önbellekten; kararlar fdm.tahmin kuralıyla)."""
    olasilik = tahmin.olasiliklar(x_test, paket)
    y_tahmin, guven = olasilik.argmax(axis=1), olasilik.max(axis=1)
    uzaklik = tahmin.uzakliklar(x_test, paket)
    red = uzaklik > paket["ood_esigi"]
    emin = guven >= esik
    dogru = y_tahmin == y_test
    kesin = emin & ~red
    olcum = degerlendirme.metrikler(y_test, y_tahmin)
    oran = lambda maske: float(np.mean(maske)) if len(maske) else None
    return {
        "kare": int(len(y_test)),
        "macro_f1": olcum["macro_f1"], "dogruluk": olcum["dogruluk"],
        "sinif_f1": olcum["sinif_f1"], "sinif_duyarlilik": olcum["sinif_duyarlilik"], "karisiklik": olcum["karisiklik"],
        "macro_f1_4": degerlendirme.macro_f1(degerlendirme.dort_sinifa_esle(y_test),
                                             degerlendirme.dort_sinifa_esle(y_tahmin), len(ayarlar.DORT_SINIF)),
        "esik": esik,
        "esik_kapsama": oran(emin), "esik_dogruluk": float(dogru[emin].mean()) if emin.any() else None,
        "ood_red": oran(red),
        "ood_uzaklik_ortanca": float(np.median(uzaklik)), "ood_uzaklik_en_buyuk": float(uzaklik.max()),
        # Arayüzün göstereceği kararlar: dedektör + eşik birlikte
        "karar_kesin": oran(kesin), "karar_kesin_dogruluk": float(dogru[kesin].mean()) if kesin.any() else None,
        "karar_emin_degil": oran(~emin & ~red), "karar_benzemiyor": oran(red),
        "kusursuz_denen": oran(y_tahmin == dis_veri.KUSURSUZ),
    }


def kur(hizli=False, yeniden=False):
    """İki modeli eğitir, diske yazar ve {ad: bilgi} döndürür (bilgi: yol, kunye, test ölçümü).

    A15 model dosyası yoksa bu fonksiyonu çağırır. nimbus verisi diskte yoksa yalnızca ana model
    kurulur ("kusursuz" sonucu {"hata": …} olur).
    """
    ornekler, x = ana_model.ozellikler(hizli)
    x_s, _, kaynaklar = ana_model.sentetik(hizli)
    bolme = veri.bolme("oturum")
    test_yollari = {o.yol for o in bolme["test"]}
    test = np.array([o.yol in test_yollari for o in ornekler])
    tut_s = np.array([k.yol not in test_yollari for k in kaynaklar], dtype=bool)
    y = np.array([o.etiket for o in ornekler])
    gunler = np.array([o.gun for o in ornekler])
    x5 = np.concatenate([x[~test], x_s[tut_s]])
    y5 = np.concatenate([y[~test], np.full(int(tut_s.sum()), sentetik.KAYMA_ETIKETI)])
    ortak = {
        "tarih": datetime.now().isoformat(timespec="seconds"), "hizli": bool(hizli),
        "dino": ayarlar.DINO_BASE, "giris": "obje", "dino_boyutu": list(ayarlar.DINO_OBJE_BOYUTU),
        "C": ayarlar.DOGRUSAL_C, "test_haric": True,
        "test_oturumlari": sorted({o.oturum for o in bolme["test"]}),
        "egitim_oturumlari": sorted({o.oturum for o, t in zip(ornekler, test) if not t}),
        "gercek_kare": int((~test).sum()), "sentetik_kare": int(tut_s.sum()), "sentetik_varyant": sentetik.ANA,
        "ood": f"kosinüs kNN, k={ayarlar.OOD_K}", "ood_yuzdelik": OOD_YUZDELIK,
        "ood_esik_kaynagi": "bizim tüm karelerin gün bazlı katlama dışı uzaklıkları (A13 ile aynı; etiket kullanılmaz)",
    }
    tanimlar = {"ana": (x5, y5, None, ayarlar.SINIFLAR)}
    try:
        ek_x, ek_y = dis_veri.kusursuz_eki(hizli, yeniden)
        tanimlar["kusursuz"] = (np.concatenate([x5, ek_x]), np.concatenate([y5, ek_y]), ek_x, dis_veri.ALTI_SINIF)
    except FileNotFoundError as hata:
        print(f"nimbus verisi bulunamadı, Kusursuz modeli kurulmadı: {hata}", flush=True)
        ek_hatasi = str(hata)

    bilgiler = {}
    for ad, (x_egitim, y_egitim, ek_referans, siniflar) in tanimlar.items():
        boru = dogrusal.egit(x_egitim, y_egitim)
        referans = x[~test] if ek_referans is None else np.concatenate([x[~test], ek_referans])
        # Eşik: bizim tüm karelerin gün bazlı katlama dışı uzaklıkları — A13'ün C / D eşiğiyle aynı hesap.
        esik = ood.esik(ood.gun_bazli_uzaklik(x, gunler, ek_referans), OOD_YUZDELIK)
        # Karşılaştırma için: yalnızca eğitim + doğrulama kareleriyle aynı hesap (daha gevşek çıkar).
        ic_esik = ood.esik(ood.gun_bazli_uzaklik(x[~test], gunler[~test], ek_referans), OOD_YUZDELIK)
        kunye = {**ortak, "ad": ad, "baslik": tahmin.MODELLER[ad]["baslik"], "deneysel": tahmin.MODELLER[ad]["deneysel"],
                 "dis_kare": 0 if ek_referans is None else int(len(ek_referans)),
                 "egitim_ornegi": int(len(x_egitim)), "ood_referans_kare": int(len(referans)),
                 "ood_esigi_test_haric": ic_esik,
                 "sinif_dagilimi": {siniflar[i]: int(n) for i, n in enumerate(np.bincount(y_egitim, minlength=len(siniflar)))}}
        paket = {"olcekleyici": boru.steps[0][1], "siniflandirici": boru.steps[-1][1], "siniflar": list(siniflar),
                 "ood": ood.KnnOOD().fit(referans), "ood_esigi": esik, "kunye": kunye}
        olcum = _test_olcumu(paket, x[test], y[test])
        olcum["ood_red_test_haric_esikle"] = float(np.mean(tahmin.uzakliklar(x[test], paket) > ic_esik))
        kunye["test"] = {anahtar: olcum[anahtar] for anahtar in ("kare", "macro_f1", "dogruluk", "esik_kapsama",
                                                                 "esik_dogruluk", "ood_red")}
        yol = tahmin.model_yolu(ad, hizli)
        yol.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(paket, yol, compress=3)
        bilgiler[ad] = {"dosya": yol.name, "kunye": kunye, "ood_esigi": paket["ood_esigi"],
                        "ood_esigi_test_haric": ic_esik, "test": olcum}
        print(f"{ad:9s} {len(x_egitim)} örnek ({kunye['gercek_kare']} gerçek + {kunye['sentetik_kare']} sentetik + "
              f"{kunye['dis_kare']} dış)  OOD eşiği {esik:.4f} (yalnız eğitim + doğrulama kareleriyle {ic_esik:.4f})  "
              f"test: macro-F1 {olcum['macro_f1']:.3f}  doğruluk {olcum['dogruluk']:.3f}  kapsama {olcum['esik_kapsama']:.3f}  "
              f"OOD reddi {olcum['ood_red']:.3f}  ->  {yol}", flush=True)
    if "kusursuz" not in bilgiler:
        bilgiler["kusursuz"] = {"hata": ek_hatasi}
    return bilgiler


def ozet_metni(bilgiler):
    """Raporun 17. bölümüne giren Markdown: eğitim verisi, test skoru, dedektör eşiği."""
    ana = bilgiler["ana"]
    k, t = ana["kunye"], ana["test"]
    satirlar = [
        "Arayüz ve canlı izleme tek bir tahmin yolunu kullanır (`fdm/tahmin.py`): fotoğraf → nesne kutusu → nesne "
        "kırpması → dondurulmuş DINOv2 özelliği → ölçekleyici + lojistik regresyon; yanında \"eğitim verisine "
        "benzemiyor\" dedektörü. Modeller ana bölmenin **eğitim + doğrulama** kareleriyle eğitildi; **ana test kümesi "
        f"({len(k['test_oturumlari'])} baskı, {tam_sayi(t['kare'])} kare) eğitimde, sentetik kaynaklarda ve dedektörde "
        "yoktur**. Hiperparametreler gün bazlı değerlendirmedeki ana modelle aynıdır; burada seçim yapılmadı.",
        "",
    ]
    sutunlar = [("ana", "Ana model (5 sınıf)")]
    if "kunye" in bilgiler.get("kusursuz", {}):
        sutunlar.append(("kusursuz", "Kusursuz modeli (6 sınıf, deneysel)"))

    def hucreler(olustur):
        return [olustur(bilgiler[ad]) for ad, _ in sutunlar]

    govde = [
        ["Dosya", *hucreler(lambda b: f"`ciktilar/agirliklar/{b['dosya']}`")],
        ["Eğitim örneği", *hucreler(lambda b: tam_sayi(b["kunye"]["egitim_ornegi"]))],
        ["– gerçek kare (eğitim + doğrulama)", *hucreler(lambda b: tam_sayi(b["kunye"]["gercek_kare"]))],
        ["– sentetik katman kayması", *hucreler(lambda b: tam_sayi(b["kunye"]["sentetik_kare"]))],
        ["– dış kare (nimbus kusursuz + İpliklenme)", *hucreler(lambda b: tam_sayi(b["kunye"]["dis_kare"]) if b["kunye"]["dis_kare"] else "–")],
        ["Ana test kümesi: macro-F1 (5 sınıf)", *hucreler(lambda b: tr(b["test"]["macro_f1"]))],
        ["Ana test kümesi: doğruluk", *hucreler(lambda b: yuzde(b["test"]["dogruluk"]))],
        [f"Eşik {tr(t['esik'], 2)}: karar verilen kare / bunlarda doğruluk",
         *hucreler(lambda b: f"{yuzde(b['test']['esik_kapsama'])} / {yuzde(b['test']['esik_dogruluk'])}")],
        ["Dedektör eşiği (kosinüs uzaklığı)", *hucreler(lambda b: tr(b["ood_esigi"]))],
        ["Dedektörün test karelerinde red oranı", *hucreler(lambda b: yuzde(b["test"]["ood_red"]))],
        ["Test karelerine \"Kusursuz\" deme oranı", *hucreler(lambda b: yuzde(b["test"]["kusursuz_denen"]) if b["kunye"]["dis_kare"] else "–")],
    ]
    satirlar.append(md_tablo(["", *[baslik for _, baslik in sutunlar]], govde))
    satirlar += [
        "",
        f"Sınıf bazında F1 (ana model, test kümesi): "
        + ", ".join(f"{ayarlar.TURKCE_AD[s]} {tr(t['sinif_f1'][s], 2)}" for s in ayarlar.SINIFLAR) + ".",
        "",
        f"Dedektör: DINOv2 özellik uzayında en yakın {ayarlar.OOD_K} eğitim karesine ortalama kosinüs uzaklığı; referans "
        "kümesinde test kareleri yoktur. Eşik 14. bölümdekiyle aynı hesaptır: bizim tüm karelerin gün bazlı katlama dışı "
        f"uzaklıklarının {round(100 * OOD_YUZDELIK)}. yüzdeliği. Bu hesaba test karelerinin özellikleri de girer (etiketleri "
        "değil), dış veriler girmez; bu yüzden test karelerindeki red oranı bağımsız bir ölçüm sayılmamalıdır. Yalnızca "
        f"eğitim + doğrulama kareleriyle aynı hesap {tr(ana['ood_esigi_test_haric'])} verir (daha gevşek bir dedektör; "
        "16. bölümde iki eşikle de sayım var). Test kümesi tek bir bölmedir (az sayıda baskı); başlık metriği bu değil, "
        "gün bazlı değerlendirmedir.",
    ]
    if "hata" in bilgiler.get("kusursuz", {}):
        satirlar += ["", "*Kusursuz modeli kurulmadı: nimbus verisi bu makinede bulunamadı.*"]
    return "\n".join(satirlar)


def govde(hizli, yeniden):
    bilgiler = kur(hizli, yeniden)
    ana = bilgiler["ana"]
    ayar = {
        "dino": ayarlar.DINO_BASE, "C": ayarlar.DOGRUSAL_C, "esik": ana_model.ESIK, "ood_k": ayarlar.OOD_K,
        "ood_yuzdelik": OOD_YUZDELIK, "sentetik_varyant": sentetik.ANA, "bolme": "oturum",
        "test_oturumlari": ana["kunye"]["test_oturumlari"],
        "modeller": {ad: str(tahmin.model_yolu(ad, hizli).relative_to(ayarlar.KOK).as_posix()) for ad in bilgiler
                     if "kunye" in bilgiler[ad]},
    }
    sonuc = {"modeller": bilgiler}
    rapor = {
        "ozet": ozet_metni(bilgiler),
        "test_macro_f1": tr(ana["test"]["macro_f1"]),
        "test_dogruluk": yuzde(ana["test"]["dogruluk"]),
        "test_kapsama": yuzde(ana["test"]["esik_kapsama"]),
        "test_ood_red": yuzde(ana["test"]["ood_red"]),
        "ood_esigi": tr(ana["ood_esigi"]),
        "egitim_ornegi": tam_sayi(ana["kunye"]["egitim_ornegi"]),
    }
    return ayar, sonuc, rapor


if __name__ == "__main__":
    asama.calistir(ASAMA, govde, "Son model: arayüz modelleri (ana test kümesi hariç) + dağılım dışı dedektörü")
