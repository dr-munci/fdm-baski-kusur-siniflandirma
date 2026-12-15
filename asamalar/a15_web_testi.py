"""A15 — İnternetten toplanan görsellerle test.

Rapor bölümü 16. Tamamen farklı yazıcı, kamera ve ortamdan gelen fotoğraflarda sistem nasıl davranır?

Görseller görsel aramalarından toplandı (araclar/web_indir.py) ve arayüzde elle etiketlendi:
veri_ek/web_etiketleri.csv (sütunlar: kaynak, dosya, arama_sinifi, etiket, cekim, durum, adres, not,
inceleme). Grafik, şema, yazılı görsel, ekran görüntüsü, stok görsel ve kopyalar "elendi"; kalanlara
sınıf ve çekim tipi verildi ("yazicida": parça tabla üzerinde, yazıcının içinde; "masada": masada, elde
ya da stüdyoda). Etiketler araştırmacının görsel değerlendirmesidir, uzman etiketi değildir.
Görseller telif nedeniyle depoda yoktur (ayarlar.DIS_VERI/web_test/gorseller); adresleri CSV'dedir.

Değerlendirilen küme: durumu "kullanildi" olan ve etiketi bulunan görseller (`inceleme` sütunu yalnızca
sayılır, süzgeç değildir — önceki turla aynı kural). Tahminler CSV'deki TÜM görseller için yazılır
(arayüz elenenleri de gösterebilsin diye): ciktilar/web_testi/sonuclar.csv.

Her görsel arayüzle aynı yoldan geçer (nesne kırpma -> DINOv2; fdm.tahmin) ve A16'nın iki modeliyle
sınıflandırılır:
  m5  ana model (5 sınıf) + "eğitim verisine benzemiyor" dedektörü
  m6  Kusursuz modeli (6 sınıf, deneysel) + kendi dedektörü
Model dosyası yoksa A16'nın kurucusu (asamalar.a16_son_model.kur) çağrılır: calistir.py aşamaları
numara sırasıyla koşturduğu için A15, A16'dan önce gelir. Bu görseller hiçbir modelin eğitiminde,
eşik seçiminde ya da dedektör seçiminde kullanılmadı.

Ara ürün: ciktilar/ozellikler/web_arayuz.npz. --yeniden özellikleri ve modelleri baştan üretir.
Kullanım (çalışma klasörü fdm_v2/):  python -m asamalar.a15_web_testi [--hizli] [--yeniden]
"""
import csv
from collections import Counter

import numpy as np

from fdm import ana_model, asama, ayarlar, dis_veri, ozellik, tahmin
from fdm.degerlendirme import md_tablo, tam_sayi, tr, yuzde

ASAMA = "a15_web_testi"
GRUPLAR = {"tum": "Tümü", "yazicida": "Yazıcıda / tablada", "masada": "Masada / elde"}
HIZLI_ADIM = 8   # hızlı kipte kullanılan görsellerin her 8'incisi
SONUC_SUTUNLARI = (
    *dis_veri.WEB_SUTUNLARI,
    "m5_tahmin", "m5_olasilik", "m5_ikinci", "m5_ikinci_olasilik", "m5_karar", "ood_uzaklik", "ood_esigi", "benzemiyor",
    *[f"m5_p_{sinif}" for sinif in ayarlar.SINIFLAR],
    "m6_tahmin", "m6_olasilik", "m6_karar", "m6_ood_uzaklik", "m6_ood_esigi", "m6_benzemiyor",
)


def sonuc_dosyasi(hizli=False):
    return (ayarlar.HIZLI if hizli else ayarlar.CIKTI) / "web_testi" / "sonuclar.csv"


def modelleri_yukle(hizli, yeniden):
    """A16 paketleri; eksikse (ya da --yeniden) A16'nın kurucusu çağrılır."""
    if yeniden or not all(tahmin.model_yolu(ad, hizli).exists() for ad in tahmin.MODELLER):
        from asamalar import a16_son_model

        print("Son model dosyası yok (ya da --yeniden): A16 kurucusu çağrılıyor.", flush=True)
        a16_son_model.kur(hizli, yeniden)
    return {ad: tahmin.yukle(ad, hizli) for ad in tahmin.MODELLER if tahmin.model_yolu(ad, hizli).exists()}


def gorsel_tahminleri(satirlar, modeller, hizli, yeniden):
    """Her CSV satırı için iki modelin tahmini (SONUC_SUTUNLARI). Dosyası olmayan görseller atlanır."""
    var = [s for s in satirlar if dis_veri.web_yolu(s).exists()]
    eksik = [s["dosya"] for s in satirlar if not dis_veri.web_yolu(s).exists()]
    if eksik:
        print(f"UYARI: {len(eksik)} görsel diskte yok, atlandı (ör. {eksik[0]})", flush=True)
    # Özellik önbelleği dosya adına göre sıralı tutulur: CSV'de satır sırası değişse de geçerli kalır.
    dosyalar = sorted({s["dosya"] for s in var})
    etiket = asama.etiket("web_arayuz", hizli)
    if yeniden:
        asama.temizle(ayarlar.OZELLIK / f"{etiket}.npz")
    x = ozellik.cikar([str(dis_veri.WEB_GORSELLER / dosya) for dosya in dosyalar], "arayuz", etiket)
    ozellik.bellegi_bosalt()
    konum = {dosya: i for i, dosya in enumerate(dosyalar)}
    sonuclar = []
    for satir in var:
        kayit = {sutun: satir.get(sutun, "") for sutun in dis_veri.WEB_SUTUNLARI}
        t5 = tahmin.ozellikten(x[konum[satir["dosya"]]], modeller["ana"], ana_model.ESIK)
        kayit.update({
            "m5_tahmin": t5.sinif, "m5_olasilik": round(t5.guven, 3),
            "m5_ikinci": t5.adaylar[1][0], "m5_ikinci_olasilik": round(t5.adaylar[1][1], 3), "m5_karar": t5.karar,
            "ood_uzaklik": round(t5.ood_uzaklik, 4), "ood_esigi": round(t5.ood_esik, 4), "benzemiyor": int(t5.benzemiyor),
            **{f"m5_p_{sinif}": round(t5.olasilik[sinif], 3) for sinif in ayarlar.SINIFLAR},
        })
        if "kusursuz" in modeller:
            t6 = tahmin.ozellikten(x[konum[satir["dosya"]]], modeller["kusursuz"], ana_model.ESIK)
            kayit.update({"m6_tahmin": t6.sinif, "m6_olasilik": round(t6.guven, 3), "m6_karar": t6.karar,
                          "m6_ood_uzaklik": round(t6.ood_uzaklik, 4), "m6_ood_esigi": round(t6.ood_esik, 4),
                          "m6_benzemiyor": int(t6.benzemiyor)})
        sonuclar.append(kayit)
    return sonuclar, eksik


def _oran(pay, payda):
    return pay / payda if payda else None


def grup_ozeti(alt):
    """Bir görsel grubunun sayıları (alt: değerlendirilen sonuç satırları)."""
    kusurlu = [r for r in alt if r["etiket"] != "Kusursuz"]
    kusursuz = [r for r in alt if r["etiket"] == "Kusursuz"]
    kabul = [r for r in kusurlu if not r["benzemiyor"]]              # dedektörün kabul ettiği kusurlu görseller
    kesin = [r for r in kusurlu if r["m5_karar"] == "kesin"]         # + en yüksek olasılık >= eşik
    dogru = lambda liste, anahtar="m5_tahmin": sum(r[anahtar] == r["etiket"] for r in liste)
    m6 = [r for r in alt if r.get("m6_tahmin")]
    m6_kusurlu = [r for r in m6 if r["etiket"] != "Kusursuz"]
    m6_kusursuz = [r for r in m6 if r["etiket"] == "Kusursuz"]
    return {
        "gorsel": len(alt), "kusurlu": len(kusurlu), "kusursuz": len(kusursuz),
        "incelenen": sum(r["inceleme"] == "evet" for r in alt),
        "benzemiyor": sum(r["benzemiyor"] for r in alt), "benzemiyor_orani": _oran(sum(r["benzemiyor"] for r in alt), len(alt)),
        "m5_ham_dogru": dogru(kusurlu), "m5_ham_dogruluk": _oran(dogru(kusurlu), len(kusurlu)),
        "dedektor_kabul": len(kabul), "dedektor_kabul_dogru": dogru(kabul),
        "dedektor_kabul_dogruluk": _oran(dogru(kabul), len(kabul)),
        "m5_karar_verilen": len(kesin), "m5_karar_verilen_dogru": dogru(kesin),
        "m5_karar_verilende_dogruluk": _oran(dogru(kesin), len(kesin)),
        "m6_ham_dogruluk_kusurlu": _oran(dogru(m6_kusurlu, "m6_tahmin"), len(m6_kusurlu)),
        "m6_kusurluya_kusursuz": sum(r["m6_tahmin"] == "Kusursuz" for r in m6_kusurlu),
        "m6_kusurluya_kusursuz_orani": _oran(sum(r["m6_tahmin"] == "Kusursuz" for r in m6_kusurlu), len(m6_kusurlu)),
        "m6_kusursuza_kusursuz": sum(r["m6_tahmin"] == "Kusursuz" for r in m6_kusursuz),
        "m6_benzemiyor_orani": _oran(sum(r["m6_benzemiyor"] for r in m6), len(m6)),
    }


def sinif_ozeti(kullanilan):
    ozet = {}
    for sinif in dis_veri.ALTI_SINIF:
        alt = [r for r in kullanilan if r["etiket"] == sinif]
        if not alt:
            continue
        m6 = [r for r in alt if r.get("m6_tahmin")]
        ozet[sinif] = {
            "gorsel": len(alt), "m5_dogru": sum(r["m5_tahmin"] == sinif for r in alt),
            "m6_dogru": sum(r["m6_tahmin"] == sinif for r in m6), "m6_kusursuz": sum(r["m6_tahmin"] == "Kusursuz" for r in m6),
            "benzemiyor": sum(r["benzemiyor"] for r in alt),
            "yazicida": sum(r["cekim"] == "yazicida" for r in alt), "masada": sum(r["cekim"] == "masada" for r in alt),
            "m5_tahminleri": dict(Counter(r["m5_tahmin"] for r in alt).most_common()),
        }
    return ozet


def grup_tablosu(ozetler):
    satirlar = []
    for anahtar, ad in GRUPLAR.items():
        o = ozetler[anahtar]
        satirlar.append([
            ad, o["gorsel"], yuzde(o["benzemiyor_orani"], 0),
            f"{yuzde(o['m5_ham_dogruluk'], 0)} ({o['m5_ham_dogru']} / {o['kusurlu']})",
            f"{o['dedektor_kabul']} görsel, {o['dedektor_kabul_dogru']} doğru" if o["dedektor_kabul"] else "–",
            f"{o['m5_karar_verilen']} görsel, {o['m5_karar_verilen_dogru']} doğru" if o["m5_karar_verilen"] else "–",
        ])
    return md_tablo(["", "Görsel", "Dedektör \"benzemiyor\"", "5 sınıf ham doğruluk (kusurlu görseller)",
                     "Dedektörün kabul ettiği kusurlu görseller", f"Bunlardan kesin karar (eşik {tr(ana_model.ESIK, 2)})"], satirlar)


def sinif_tablosu(siniflar, tum):
    ad = lambda sinif: ayarlar.TURKCE_AD[sinif]
    satirlar = []
    for sinif, s in siniflar.items():
        kusurlu = sinif != "Kusursuz"
        yanlislar = [(t, n) for t, n in s["m5_tahminleri"].items() if t != sinif]
        en_cok = max((n for _, n in yanlislar), default=0)
        karisan = ", ".join(ad(t) for t, n in yanlislar if n == en_cok) + f" ({en_cok})" if yanlislar else "–"
        satirlar.append([ad(sinif), s["gorsel"], f"{s['m5_dogru']} / {s['gorsel']}" if kusurlu else "– (sınıf modelde yok)",
                         karisan, f"{s['benzemiyor']} / {s['gorsel']}", f"{s['m6_kusursuz']} / {s['gorsel']}"])
    satirlar.append(["**Kusurlu görseller toplamı**", tum["kusurlu"], f"{tum['m5_ham_dogru']} / {tum['kusurlu']} ({yuzde(tum['m5_ham_dogruluk'], 0)})",
                     "", "", f"**{tum['m6_kusurluya_kusursuz']} / {tum['kusurlu']} ({yuzde(tum['m6_kusurluya_kusursuz_orani'], 0)})**"])
    return md_tablo(["Etiket", "Görsel", "5 sınıf ham tahmin doğru", "En sık karışan (5 sınıf)", "Dedektör \"benzemiyor\"",
                     "Deneysel 6 sınıflı model \"Kusursuz\" dedi"], satirlar, ["l", "r", "r", "l", "r", "r"])


def govde(hizli, yeniden):
    tum_satirlar = dis_veri.web_etiketleri()
    degerlendirilecek = lambda s: s["durum"] == "kullanildi" and s["etiket"] in dis_veri.ALTI_SINIF
    satirlar = [s for s in tum_satirlar if degerlendirilecek(s)][::HIZLI_ADIM] if hizli else tum_satirlar
    modeller = modelleri_yukle(hizli, yeniden)
    sonuclar, eksik = gorsel_tahminleri(satirlar, modeller, hizli, yeniden)

    hedef = sonuc_dosyasi(hizli)
    hedef.parent.mkdir(parents=True, exist_ok=True)
    with open(hedef, "w", newline="", encoding="utf-8") as dosya:
        yazici = csv.DictWriter(dosya, fieldnames=SONUC_SUTUNLARI, restval="")
        yazici.writeheader()
        yazici.writerows(sonuclar)

    kullanilan = [r for r in sonuclar if degerlendirilecek(r)]
    ozetler = {"tum": grup_ozeti(kullanilan),
               "yazicida": grup_ozeti([r for r in kullanilan if r["cekim"] == "yazicida"]),
               "masada": grup_ozeti([r for r in kullanilan if r["cekim"] == "masada"])}
    siniflar = sinif_ozeti(kullanilan)
    tum = ozetler["tum"]
    # Dedektör eşiğine duyarlılık: A16'nın karşılaştırma eşiği (yalnızca eğitim + doğrulama kareleriyle hesaplanan).
    diger_esik = modeller["ana"]["kunye"].get("ood_esigi_test_haric")
    duyarlilik = None
    if diger_esik is not None:
        kabul = [r for r in kullanilan if r["etiket"] != "Kusursuz" and r["ood_uzaklik"] <= diger_esik]
        duyarlilik = {"esik": diger_esik, "aciklama": "yalnızca eğitim + doğrulama kareleriyle hesaplanan eşik",
                      "benzemiyor_orani": _oran(sum(r["ood_uzaklik"] > diger_esik for r in kullanilan), len(kullanilan)),
                      "dedektor_kabul": len(kabul), "dedektor_kabul_dogru": sum(r["m5_tahmin"] == r["etiket"] for r in kabul)}
    for anahtar, o in ozetler.items():
        print(f"{anahtar:9s} {o['gorsel']:3d} görsel  benzemiyor {o['benzemiyor_orani']}  ham doğruluk {o['m5_ham_dogruluk']}  "
              f"dedektör kabul {o['dedektor_kabul_dogru']}/{o['dedektor_kabul']}  kesin {o['m5_karar_verilen_dogru']}/{o['m5_karar_verilen']}  "
              f"m6: kusurluya Kusursuz {o['m6_kusurluya_kusursuz_orani']}  kusursuza Kusursuz {o['m6_kusursuza_kusursuz']}/{o['kusursuz']}",
              flush=True)
    for sinif, s in siniflar.items():
        print(f"  {sinif:15s} {s['gorsel']:3d}  m5 doğru {s['m5_dogru']:3d}  m6 Kusursuz {s['m6_kusursuz']:3d}  benzemiyor "
              f"{s['benzemiyor']:3d}  {s['m5_tahminleri']}", flush=True)

    ayar = {
        "etiket_dosyasi": dis_veri.WEB_ETIKETLERI.relative_to(ayarlar.KOK).as_posix(),
        "gorsel_klasoru": str(dis_veri.WEB_GORSELLER), "esik": ana_model.ESIK,
        "modeller": {ad: {"dosya": tahmin.model_yolu(ad, hizli).name, "tarih": paket["kunye"]["tarih"],
                          "ood_esigi": paket["ood_esigi"]} for ad, paket in modeller.items()},
        "kume": "durum = kullanildi ve etiketi olan görseller; inceleme sütunu süzgeç değildir",
        "sonuc_dosyasi": hedef.relative_to(ayarlar.KOK).as_posix(),
    }
    sonuc = {
        "toplanan": len(tum_satirlar),
        "elenen": sum(s["durum"] != "kullanildi" for s in tum_satirlar),
        "incelenen": sum(s["inceleme"] == "evet" for s in tum_satirlar),
        "kullanilan": len(kullanilan), "kullanilan_incelenen": tum["incelenen"],
        "tahmin_yazilan": len(sonuclar), "eksik_dosya": eksik,
        "gruplar": ozetler, "sinif_bazinda": siniflar, "esik_duyarliligi": duyarlilik,
        "sonuc_sutunlari": list(SONUC_SUTUNLARI),
    }
    esik_notu = ""
    if duyarlilik:
        esik_notu = (f"\n\nDedektör eşiği {tr(modeller['ana']['ood_esigi'])} (14. bölümdeki hesap). Eşik yalnızca eğitim + "
                     f"doğrulama kareleriyle hesaplansaydı ({tr(duyarlilik['esik'])}): \"benzemiyor\" oranı "
                     f"{yuzde(duyarlilik['benzemiyor_orani'], 0)}, dedektörün kabul ettiği kusurlu görsel "
                     f"{duyarlilik['dedektor_kabul']}, bunların {duyarlilik['dedektor_kabul_dogru']} tanesi doğru.")
    rapor = {
        "tablo": grup_tablosu(ozetler) + esik_notu,
        "sinif_tablosu": sinif_tablosu(siniflar, tum),
        "toplanan": tam_sayi(sonuc["toplanan"]), "kullanilan": tam_sayi(len(kullanilan)),
        "benzemiyor_orani": yuzde(tum["benzemiyor_orani"], 0),
        "ham_dogruluk": yuzde(tum["m5_ham_dogruluk"], 0),
        "dedektor_kabul": f"{tum['dedektor_kabul_dogru']} / {tum['dedektor_kabul']}",
        "m6_kusurluya_kusursuz": yuzde(tum["m6_kusurluya_kusursuz_orani"], 0),
        "m6_kusursuza_kusursuz": f"{tum['m6_kusursuza_kusursuz']} / {tum['kusursuz']}",
    }
    return ayar, sonuc, rapor


if __name__ == "__main__":
    asama.calistir(ASAMA, govde, "İnternetten toplanan, elle etiketlenmiş görsellerle dış veri testi")
