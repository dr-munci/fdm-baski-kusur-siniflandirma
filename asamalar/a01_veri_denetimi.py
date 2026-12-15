"""A01 — Veri denetimi: dosya sayımı, bozuk/çift dosya, oturum ve gün gruplama, bölmeler, katlamalar.

Rapor bölümü 2'nin (Veri seti) sayılarını üretir ve sonraki tüm aşamaların kullandığı kayıtları
`ciktilar/bolmeler/` altına yazar: denetim.json, bolme_oturum.json, bolme_rastgele.json,
katlamalar_oturum.json, katlamalar_gun.json.

Kullanım (çalışma klasörü fdm_v2/):  python -m asamalar.a01_veri_denetimi [--hizli] [--yeniden]
"""
from collections import Counter

import numpy as np
from PIL import Image

from fdm import asama, ayarlar, cizim, veri
from fdm.degerlendirme import md_tablo, tam_sayi, yuzde

ASAMA = "a01_veri_denetimi"
PARCA_ADI = {"egitim": "Eğitim", "dogrulama": "Doğrulama", "test": "Test"}


def gun_metni(gun):
    """"20231128" -> "2023-11-28"."""
    return f"{gun[:4]}-{gun[4:6]}-{gun[6:]}"


def sinif_tablosu(denetim, ornekler):
    dosya = {kayit["sinif"]: kayit["dosya_sayisi"] for kayit in denetim["siniflar"]}
    satirlar, ham = [], {}
    for sinif in ayarlar.SINIFLAR:
        kareler = [o for o in ornekler if o.sinif == sinif]
        ham[sinif] = {"dosya": dosya[sinif], "kullanilabilir": len(kareler),
                      "oturum": len({o.oturum for o in kareler}), "gun": len({o.gun for o in kareler})}
        satirlar.append([sinif, ayarlar.TURKCE_AD[sinif], tam_sayi(dosya[sinif]), tam_sayi(len(kareler)),
                         ham[sinif]["oturum"], ham[sinif]["gun"]])
    satirlar.append(["**Toplam**", "", f"**{tam_sayi(sum(dosya.values()))}**", f"**{tam_sayi(len(ornekler))}**",
                     f"**{len({o.oturum for o in ornekler})}**", f"**{len({o.gun for o in ornekler})}**"])
    tablo = md_tablo(["Sınıf", "Türkçe ad", "Kare", "Kullanılabilir kare", "Oturum", "Gün"], satirlar,
                     ["l", "l", "r", "r", "r", "r"])
    return tablo, ham


def gun_sinif(ornekler):
    """Gün × sınıf kare sayıları (matris), gün listesi ve gün başına oturum sayısı."""
    gunler = sorted({o.gun for o in ornekler})
    sayac = Counter((o.gun, o.sinif) for o in ornekler)
    matris = np.array([[sayac[(gun, sinif)] for sinif in ayarlar.SINIFLAR] for gun in gunler])
    oturum = [len({o.oturum for o in ornekler if o.gun == gun}) for gun in gunler]
    return gunler, matris, oturum


def gun_sinif_tablosu(gunler, matris, oturum):
    satirlar = [[gun_metni(gun), *(tam_sayi(d) if d else "–" for d in satir), tam_sayi(satir.sum()), n]
                for gun, satir, n in zip(gunler, matris, oturum)]
    satirlar.append(["**Toplam**", *(f"**{tam_sayi(d)}**" for d in matris.sum(axis=0)),
                     f"**{tam_sayi(matris.sum())}**", f"**{sum(oturum)}**"])
    return md_tablo(["Gün", *ayarlar.SINIFLAR, "Toplam", "Oturum"], satirlar)


def bolme_tablosu(ozet):
    """Sınıf bazında eğitim/doğrulama/test kare ve oturum sayıları: "kare (oturum)"."""
    hucre = lambda parca, anahtar: f"{tam_sayi(ozet[parca]['kare'][anahtar])} ({ozet[parca]['oturum'][anahtar]})"
    satirlar = [[sinif, *(hucre(parca, sinif) for parca in veri.PARCALAR)] for sinif in ayarlar.SINIFLAR]
    satirlar.append(["**Toplam**", *(f"**{hucre(parca, 'toplam')}**" for parca in veri.PARCALAR)])
    return md_tablo(["Sınıf", *(f"{PARCA_ADI[p]} kare (oturum)" for p in veri.PARCALAR)], satirlar)


def katlama_tablosu(katlamalar):
    """Katlama başına eğitim/doğrulama/test kare (oturum) sayıları ve testte bulunan sınıflar."""
    satirlar = []
    for katlama in katlamalar:
        ozet = veri.bolme_ozeti(katlama)
        ad = f"{katlama['katlama']} ({gun_metni(katlama['gun'])})" if "gun" in katlama else str(katlama["katlama"])
        testteki = [s for s in ayarlar.SINIFLAR if ozet["test"]["kare"][s]]
        satirlar.append([ad, *(f"{tam_sayi(ozet[p]['kare']['toplam'])} ({ozet[p]['oturum']['toplam']})"
                               for p in veri.PARCALAR), ", ".join(testteki)])
    return md_tablo(["Katlama", *(f"{PARCA_ADI[p]} kare (oturum)" for p in veri.PARCALAR), "Testteki sınıflar"],
                    satirlar, ["l", "r", "r", "r", "l"])


def oturum_listesi(ornekler):
    """Oturum başına sınıf, gün, kare sayısı, başlangıç ve süre (dakika)."""
    gruplar = {}
    for ornek in ornekler:
        gruplar.setdefault(ornek.oturum, []).append(ornek)
    liste = []
    for oturum in sorted(gruplar):
        kareler = gruplar[oturum]
        anlar = sorted(o.zaman for o in kareler if o.zaman is not None)
        liste.append({"oturum": oturum, "sinif": kareler[0].sinif, "gun": kareler[0].gun, "kare": len(kareler),
                      "baslangic": anlar[0].isoformat() if anlar else None,
                      "sure_dk": round((anlar[-1] - anlar[0]).total_seconds() / 60, 1) if anlar else None})
    return liste


def sekil_gun_sinif(gunler, matris, hizli):
    sekil, eksen = cizim.isi_haritasi(
        matris, [gun_metni(gun) for gun in gunler], [cizim.kisa_ad(s) for s in ayarlar.SINIFLAR],
        baslik="Çekim günü × sınıf: kare sayısı", x_etiketi="Sınıf", y_etiketi="Çekim günü")
    eksen.tick_params(axis="x", labelsize=8)
    sekil.tight_layout()
    return cizim.kaydet(sekil, "a01_gun_sinif", hizli)


def sekil_ornek_kareler(ornekler, hizli):
    """Her sınıftan bir örnek: en uzun oturumun ortasındaki kare."""
    import matplotlib.pyplot as plt

    cizim.stil()
    sekil, eksenler = plt.subplots(1, ayarlar.SINIF_SAYISI, figsize=(12.5, 2.3))
    for eksen, sinif in zip(eksenler, ayarlar.SINIFLAR):
        kareler = [o for o in ornekler if o.sinif == sinif]
        en_uzun = Counter(o.oturum for o in kareler).most_common(1)[0][0]
        oturum = sorted((o for o in kareler if o.oturum == en_uzun), key=lambda o: o.yol)
        with Image.open(oturum[len(oturum) // 2].yol) as goruntu:
            goruntu.draft("RGB", (768, 512))
            eksen.imshow(goruntu.convert("RGB").resize((480, 320), Image.Resampling.BILINEAR))
        eksen.set_title(ayarlar.GORUNEN_AD[sinif], fontsize=9)
        eksen.axis("off")
    sekil.tight_layout()
    return cizim.kaydet(sekil, "a01_ornek_kareler", hizli)


def govde(hizli, yeniden):
    # Hızlı kipte kayıtlara dokunulmaz: denetim varsa okunur, yoksa görüntüler çözülmeden yapılır.
    if hizli:
        denetim = veri.json_oku(veri.DENETIM_YOLU) if veri.DENETIM_YOLU.exists() else veri.denetle(tam=False)
        ornekler = veri.ornekleri_kur(denetim)
        oturum_bolmesi = veri.oturum_bolmesi_kur(ornekler)
        rastgele_bolme = veri.rastgele_bolme_kur(ornekler)
        oturum_katlamalari = veri.oturum_katlamalari_kur(ornekler)
        gun_katlamalari = veri.gun_katlamalari_kur(ornekler)
    else:
        ornekler = veri.ornekler(yeniden=yeniden)
        denetim = veri.denetim()
        # Bölmeler tohumla belirlidir; her çalıştırmada yeniden kurulup kaydedilir.
        oturum_bolmesi = veri.bolme("oturum", yeniden=True)
        rastgele_bolme = veri.bolme("rastgele", yeniden=True)
        oturum_katlamalari = veri.katlamalar("oturum", yeniden=True)
        gun_katlamalari = veri.katlamalar("gun", yeniden=True)

    tablo_sinif, sinif_ham = sinif_tablosu(denetim, ornekler)
    gunler, matris, gun_oturum = gun_sinif(ornekler)
    bolme_ozeti = veri.bolme_ozeti(oturum_bolmesi)
    rastgele_ozeti = veri.bolme_ozeti(rastgele_bolme)
    komsu = veri.komsu_orani(ornekler, 60)
    # Rastgele bölmede test karelerinin kaçının oturumu eğitimde de var (sızıntının boyutu)
    egitim_oturumlari = {o.oturum for o in rastgele_bolme["egitim"]}
    rastgele_ortak = float(np.mean([o.oturum in egitim_oturumlari for o in rastgele_bolme["test"]]))

    sekiller = [sekil_gun_sinif(gunler, matris, hizli), sekil_ornek_kareler(ornekler, hizli)]

    ayar = {
        "tohum": ayarlar.TOHUM,
        "oturum_bosluk_dk": ayarlar.OTURUM_BOSLUK_DK,
        "oranlar": [ayarlar.EGITIM_ORANI, ayarlar.DOGRULAMA_ORANI, ayarlar.TEST_ORANI],
        "katlama_sayisi": ayarlar.KATLAMA_SAYISI,
        "goruntuler_tam_cozuldu": denetim["tam_cozuldu"],
    }
    sonuc = {
        "denetim": {anahtar: denetim[anahtar] for anahtar in (
            "dosya_sayisi", "veri_karti_toplam", "veri_karti_sinif_toplami", "siniflar", "gorsel_olmayan_dosyalar",
            "bozuk_goruntuler", "yinelenen_grup_sayisi", "ayiklanan_dosyalar", "kullanilabilir_kare",
            "genislik", "yukseklik")},
        "siniflar": sinif_ham,
        "oturumlar": oturum_listesi(ornekler),
        "gunler": gunler,
        "gun_sinif": matris.tolist(),
        "gun_oturum": gun_oturum,
        "bolme_oturum": bolme_ozeti,
        "bolme_rastgele": rastgele_ozeti,
        "katlamalar_oturum": [{"katlama": k["katlama"], **veri.bolme_ozeti(k)} for k in oturum_katlamalari],
        "katlamalar_gun": [{"katlama": k["katlama"], "gun": k["gun"], **veri.bolme_ozeti(k)} for k in gun_katlamalari],
        "komsu_60sn_orani": komsu,
        "rastgele_test_oturumu_egitimde_orani": rastgele_ortak,
        "sekiller": [yol.name for yol in sekiller],
    }
    rapor = {
        "sinif_tablosu": tablo_sinif,
        "gun_sinif_tablosu": gun_sinif_tablosu(gunler, matris, gun_oturum),
        "bolme_tablosu": bolme_tablosu(bolme_ozeti),
        "rastgele_bolme_tablosu": bolme_tablosu(rastgele_ozeti),
        "oturum_katlama_tablosu": katlama_tablosu(oturum_katlamalari),
        "gun_katlama_tablosu": katlama_tablosu(gun_katlamalari),
        "toplam_dosya": denetim["dosya_sayisi"],
        "toplam_kare": len(ornekler),
        "toplam_oturum": len({o.oturum for o in ornekler}),
        "toplam_gun": len(gunler),
        "ayiklanan_kopya": len(denetim["ayiklanan_dosyalar"]),
        "bozuk_dosya": len(denetim["bozuk_goruntuler"]),
        "cozunurluk": f"{denetim['genislik'][1]}×{denetim['yukseklik'][1]}",
        "komsu_60sn_orani": komsu,
        "komsu_60sn_yuzde": yuzde(komsu),
        "rastgele_test_oturumu_egitimde_yuzde": yuzde(rastgele_ortak),
        "egitim_kare": bolme_ozeti["egitim"]["kare"]["toplam"],
        "dogrulama_kare": bolme_ozeti["dogrulama"]["kare"]["toplam"],
        "test_kare": bolme_ozeti["test"]["kare"]["toplam"],
    }

    print(f"Dosya {denetim['dosya_sayisi']}, kullanılabilir {len(ornekler)}, oturum {rapor['toplam_oturum']}, "
          f"gün {rapor['toplam_gun']}, ≤60 sn komşu {yuzde(komsu)}")
    print("Oturum bölmesi: " + ", ".join(f"{PARCA_ADI[p].lower()} {bolme_ozeti[p]['kare']['toplam']}"
                                         for p in veri.PARCALAR))
    return ayar, sonuc, rapor


if __name__ == "__main__":
    asama.calistir(ASAMA, govde, "Veri denetimi, oturum/gün gruplama, bölmeler ve katlamalar")
