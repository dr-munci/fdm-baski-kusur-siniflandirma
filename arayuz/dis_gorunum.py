"""Dış veri aşamalarının (A12 Kusursuz sınıfı / kamera kısa yolu, A13 dağılım dışı dedektörü) görünümleri.

Hem Deneyler gezgini hem "Dış veri ve web görselleri" sayfası bu fonksiyonları kullanır.
`on_ek` aynı sayfada iki kez çizilirse bileşen anahtarlarını ayırır.
"""
import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

import ortak
import stil
from ortak import tr, yuzde

PAYLAR = {"kusursuz": "Kusursuz", "ipliklenme": "İpliklenme", "diger_kusur": "Başka kusur", "emin_degilim": "Emin değil",
          "ood_reddi": "Benzemiyor (red)"}
PAY_RENGI = {"Kusursuz": ortak.sinif_rengi("Kusursuz"), "İpliklenme": ortak.sinif_rengi("Stringing"), "Başka kusur": stil.YANLIS,
             "Emin değil": stil.KEHRIBAR, "Benzemiyor (red)": "#3D4753"}
KUME_ADI = {"bizim": "Bizim kareler (katlama dışı)", "nimbus_kusursuz": "nimbus kusursuz", "nimbus_ipliklenme": "nimbus İpliklenme",
            "skz_kusursuz": "SKZ kusursuz", "skz_ipliklenme": "SKZ İpliklenme"}


def _giris(sozluk):
    """A12 sonuçları giriş türüne göre ayrılır ({"obje": …, "tam": …}); nesne kırpma varsa o alınır."""
    if not isinstance(sozluk, dict):
        return {}
    return sozluk.get("obje") or next(iter(sozluk.values()), {})


def a12(kayit, on_ek="a12", ayrinti=True):
    """Kamera kısa yolu: "Kusursuz" başka kameradan gelince model kusuru mu, kamerayı mı öğreniyor?"""
    s = kayit["sonuc"]
    skz, nimbus = _giris(s.get("skz")), _giris(s.get("nimbus"))
    kartlar = st.columns(4)
    a_skz = skz.get("A_yalniz_iyi", {})
    ortak.metrik_karti("SKZ İpliklenme karelerine \"Kusursuz\" denen", yuzde(a_skz.get("skz_stringing_kusursuz"), 0)
                       if a_skz else None, "Kusursuz yalnızca SKZ'den öğrenilince", vurgu=True, hedef=kartlar[0])
    a_nimbus = nimbus.get("A_yalniz_iyi", {})
    ortak.metrik_karti("nimbus İpliklenme karelerine \"Kusursuz\" denen", yuzde(a_nimbus.get("nimbus_stringing_kusursuz"), 0)
                       if a_nimbus else None, "Kusursuz yalnızca nimbus'tan öğrenilince", vurgu=True, hedef=kartlar[1])
    ortak.metrik_karti("Kamerayı ayırt etme doğruluğu (SKZ)", yuzde(skz.get("kamera_ayirt_dogrulugu"))
                       if skz else None, "tek doğrusal sınır: biz mi, SKZ mi", hedef=kartlar[2])
    ortak.metrik_karti("Kamerayı ayırt etme doğruluğu (nimbus)", yuzde(nimbus.get("kamera_ayirt_dogrulugu"))
                       if nimbus else None, "tek doğrusal sınır: biz mi, nimbus mu", hedef=kartlar[3])
    ortak.not_kutusu("Kısa yol: \"Kusursuz\" tek bir dış kameradan gelirse model kusursuzluğu değil kamerayı öğrenir; aynı "
                     "kameranın kusurlu kareleri de \"Kusursuz\" çıkar.")
    b, c = nimbus.get("B_iyi_ve_stringing", {}), nimbus.get("C_yalniz_nimbus_ikili", {})
    if b or c:
        sol, sag = st.columns(2, gap="large")
        with sol:
            st.markdown("**Aynı kameradan kusurlu kare de eklenince (nimbus, görülmemiş baskılar)**")
            ortak.ga_cubuk([
                {"ad": "nimbus kusursuz → Kusursuz", "deger": b.get("nimbus_iyi_kusursuz")},
                {"ad": "nimbus İpliklenme → İpliklenme", "deger": b.get("nimbus_stringing_stringing")},
                {"ad": "Bizim test karelerinde doğruluk", "deger": b.get("bizim_test_dogruluk")},
                {"ad": "… dış veri eklenmeden", "deger": nimbus.get("bizim_test_dogruluk_eklemesiz")},
            ], "Oran")
        with sag:
            st.markdown("**Yalnızca nimbus ile eğitilen ikili ayırıcı bizim karelerde**")
            ortak.ga_cubuk([
                {"ad": "nimbus test kayıtlarında doğruluk", "deger": c.get("nimbus_test_dogruluk")},
                {"ad": "Bizim İpliklenme → İpliklenme", "deger": c.get("bizim_stringing_stringing_der")},
                {"ad": "Bizim diğer kusurlar → İpliklenme", "deger": c.get("bizim_diger_kusurlar_stringing_der")},
            ], "Oran")
    ekleme = s.get("nimbus_ekleme", {})
    if ayrinti and ekleme.get("ana") and ekleme.get("nimbus_ekli"):
        st.markdown("**nimbus İpliklenme karelerini eğitime eklemek (gün bazlı)**")
        ortak.ozet_karsilastirma({"Ana model": ekleme["ana"], "Ana model + nimbus İpliklenme": ekleme["nimbus_ekli"]}, on_ek)
        if ekleme.get("eslestirilmis"):
            ortak.fark_grafigi([("nimbus ekli − ana model", ekleme["eslestirilmis"])])
    if ayrinti:
        ortak.rapor_tablolari(kayit["asama"][:3], ["skz_tablosu", "nimbus_secim_tablosu", "nimbus_tablosu"],
                              {"skz_tablosu": "SKZ Nozzle_Cam", "nimbus_secim_tablosu": "nimbus200: kare seçimi",
                               "nimbus_tablosu": "nimbus200"})


def a13(kayit, on_ek="a13", ayrinti=True):
    """Dağılım dışı dedektörü: dış kameralardan gelen karelerde dört modelin kararları ve uzaklık dağılımı."""
    s = kayit["sonuc"]
    modeller = s.get("modeller", {})
    kume_adi = {**KUME_ADI, **kayit.get("ayar", {}).get("dis_kumeler", {})}
    c = modeller.get("C", {})
    if c:
        kartlar = st.columns(4)
        ortak.metrik_karti("Dedektör eşiği (kosinüs uzaklığı)", tr(c.get("ood_esigi")), "bizim karelerin 95. yüzdeliği",
                           hedef=kartlar[0])
        ortak.metrik_karti("Bizim karelerde red", yuzde(c.get("bizim_ood_reddi"), 0), "yeni bir günde beklenen kayıp", hedef=kartlar[1])
        redler = [d.get("ood_reddi") for d in c.get("dis", {}).values() if d.get("ood_reddi") is not None]
        ortak.metrik_karti("Dış karelerde red", f"{yuzde(min(redler), 0)} – {yuzde(max(redler), 0)}" if redler else None,
                           "dört dış kümede en az – en çok", vurgu=True, hedef=kartlar[2])
        ortak.metrik_karti("Bizim macro-F1 (5 sınıf + dedektör)", tr(c.get("bizim_macro_f1")), "dedektör skoru değiştirmez",
                           hedef=kartlar[3])
    sol, sag = st.columns([3, 2], gap="large")
    with sol:
        st.markdown("**Dış kameradan gelen karelere ne deniyor?**")
        satirlar = []
        for model_adi, m in modeller.items():
            for kume, paylar in m.get("dis", {}).items():
                for sira, (anahtar, ad) in enumerate(PAYLAR.items()):
                    satirlar.append({"Model": m.get("ad", model_adi), "Küme": kume_adi.get(kume, kume), "Karar": ad,
                                     "Pay": paylar.get(anahtar, 0), "sira": sira, "Kare": paylar.get("kare")})
        if satirlar:
            cerceve = pd.DataFrame(satirlar)
            cizim = alt.Chart(cerceve).mark_bar(size=15).encode(
                y=alt.Y("Model:N", sort=[m.get("ad", a) for a, m in modeller.items()], title=None, axis=alt.Axis(labelLimit=230)),
                x=alt.X("Pay:Q", stack="normalize", title=None, axis=alt.Axis(format="%")),
                color=alt.Color("Karar:N", scale=stil.renk_olcegi(PAY_RENGI), title=None), order="sira:Q",
                row=alt.Row("Küme:N", title=None, sort=list(dict.fromkeys(cerceve["Küme"])),
                            header=alt.Header(labelAngle=0, labelAlign="left", labelOrient="top", labelFontWeight=600,
                                              labelColor=stil.MUREKKEP)),
                tooltip=["Küme", "Model", "Karar", alt.Tooltip("Pay:Q", format=".0%"), "Kare"],
            ).properties(height=22 * max(1, len(modeller)))
            st.altair_chart(stil.grafik_ayari(cizim), width="stretch", theme=None, key=f"{on_ek}_pay")
            st.caption("Dedektörsüz modeller (A, B) tanımadıkları kameraya kendinden emin bir kusur adı verir; dedektörlü "
                       "modeller (C, D) kareyi reddedip susar.")
    with sag:
        st.markdown("**Uzaklık dağılımı**")
        uzakliklar = s.get("uzakliklar", {})
        esik = uzakliklar.get("esik")
        kumeler = {k: v for k, v in uzakliklar.items() if isinstance(v, list) and v}
        if kumeler:
            ust = max(max(v) for v in kumeler.values())
            kenarlar = np.linspace(0, ust * 1.02, 41)
            satirlar = []
            for kume, degerler in kumeler.items():
                sayim, _ = np.histogram(degerler, bins=kenarlar)
                for sol_kenar, adet in zip(kenarlar[:-1], sayim):
                    satirlar.append({"Küme": kume_adi.get(kume, kume), "Uzaklık": float(sol_kenar), "Pay": adet / len(degerler)})
            cerceve = pd.DataFrame(satirlar)
            sira = [kume_adi.get(k, k) for k in kumeler]
            renkler = [stil.BIRINCIL, "#8a8a8a", "#7d62a8", "#c2a23a", "#3fa3a3"][: len(sira)]
            alan = alt.Chart(cerceve).mark_area(interpolate="step-after", opacity=0.55, line=True).encode(
                x=alt.X("Uzaklık:Q", title="En yakın 10 eğitim karesine ortalama kosinüs uzaklığı", axis=alt.Axis(labelExpr=stil.ONDALIK)),
                y=alt.Y("Pay:Q", stack=None, title="Karelerin payı", axis=alt.Axis(format="%")),
                color=alt.Color("Küme:N", sort=sira, scale=alt.Scale(domain=sira, range=renkler), title=None,
                                legend=alt.Legend(orient="bottom", columns=1)),
                tooltip=["Küme", alt.Tooltip("Uzaklık:Q", format=".2f"), alt.Tooltip("Pay:Q", format=".1%")])
            katmanlar = [alan]
            if esik is not None:
                katmanlar.append(alt.Chart(pd.DataFrame({"x": [esik]})).mark_rule(strokeDash=[4, 4], color=stil.MUREKKEP, strokeWidth=2)
                                 .encode(x="x:Q"))
            ortak.grafik(alt.layer(*katmanlar), 320, anahtar=f"{on_ek}_uzaklik")
            st.caption(f"Kesik çizgi eşik ({tr(esik)}). Sağında kalan kareye karar verilmez." if esik is not None else "")
        else:
            st.caption("Uzaklık dağılımı bu sonuç dosyasında yok.")
    if ayrinti:
        karsilastirma = s.get("dedektor_karsilastirma", {})
        if karsilastirma:
            st.markdown("**Dedektör türü: AUROC (bizim kareler ↔ dış küme)**")
            satirlar = [{"Dedektör": d.get("ad", a), "Küme": kume_adi.get(kume, kume), "AUROC": v.get("auroc"),
                         "metin": tr(v.get("auroc"), 3), "Red": yuzde(v.get("red"), 0)}
                        for a, d in karsilastirma.items() for kume, v in d.get("dis", {}).items()]
            cerceve = pd.DataFrame(satirlar)
            dedektorler = list(dict.fromkeys(cerceve["Dedektör"]))
            cizim = alt.Chart(cerceve).mark_bar(cornerRadiusEnd=2).encode(
                y=alt.Y("Küme:N", title=None, sort=list(dict.fromkeys(cerceve["Küme"]))), yOffset=alt.YOffset("Dedektör:N", sort=dedektorler),
                x=alt.X("AUROC:Q", scale=alt.Scale(domain=[0.5, 1], clamp=True), axis=alt.Axis(labelExpr=stil.ONDALIK2)),
                color=alt.Color("Dedektör:N", title=None, scale=alt.Scale(domain=dedektorler, range=[stil.BIRINCIL, stil.SOLUK][: len(dedektorler)])),
                tooltip=["Dedektör", "Küme", alt.Tooltip("metin:N", title="AUROC"), alt.Tooltip("Red:N", title="Eşikte red")])
            ortak.grafik(cizim, 60 + 44 * cerceve["Küme"].nunique(), anahtar=f"{on_ek}_auroc")
            ortak.not_kutusu("Dedektör türü (kNN) önceki turda dış verilere bakılarak seçilmişti; AUROC değerleri bu yüzden iyimserdir.")
        ortak.rapor_tablolari(kayit["asama"][:3], ["tablo"], {"tablo": "Dört model"})
