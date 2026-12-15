"""Veri seti: sınıflar, örnek kareler, oturum/gün yapısı ve sızıntının açıklaması (a01, a02)."""
from datetime import datetime
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

import ortak
import stil
from ortak import SINIFLAR, ham, tam_sayi, tr, yuzde

ortak.sayfa_basligi(
    "Veri seti",
    "Kaggle FDM 3D Printing Defect Dataset: yazıcının yanına sabitlenmiş kamerayla baskı sırasında çekilmiş "
    "3072×2048 fotoğraflar. Asıl yapı kare değil, baskı oturumu ve çekim günüdür.")

a01 = ortak.sonuc("a01")
if a01 is None:
    ortak.eksik_kutusu("a01")
    st.stop()
s = a01["sonuc"]
denetim = s.get("denetim", {})
oturumlar = pd.DataFrame(s.get("oturumlar", []))
gunler = s.get("gunler", [])

kartlar = st.columns(5)
ortak.metrik_karti("Kullanılabilir kare", tam_sayi(denetim.get("kullanilabilir_kare", 0)),
                   f"{denetim.get('dosya_sayisi', '?')} dosyadan; {len(denetim.get('ayiklanan_dosyalar', []))} kopya ayıklandı",
                   hedef=kartlar[0])
ortak.metrik_karti("Baskı oturumu", len(oturumlar), "aynı sınıfta 10 dk'dan uzun boşluk = yeni oturum", vurgu=True, hedef=kartlar[1])
ortak.metrik_karti("Çekim günü", len(gunler), "aynı gün: aynı kadraj, ışık, filament", vurgu=True, hedef=kartlar[2])
ortak.metrik_karti("Sınıf", len(SINIFLAR), "kusursuz baskı sınıfı yok", hedef=kartlar[3])
ortak.metrik_karti("Komşu kare oranı", yuzde(s.get("komsu_60sn_orani")), "önceki kareden en çok 60 sn sonra", hedef=kartlar[4])

sekme_sinif, sekme_yapi, sekme_sizinti, sekme_bolme = st.tabs(
    ["Sınıflar ve örnek kareler", "Oturum ve gün yapısı", "Sızıntı", "Bölmeler"])

# --- Sınıflar --------------------------------------------------------------------------------
with sekme_sinif:
    siniflar = s.get("siniflar", {})
    cerceve = pd.DataFrame([{"Sınıf": ortak.sinif_adi(ad), "Kare": siniflar.get(ad, {}).get("kullanilabilir", 0),
                             "Oturum": siniflar.get(ad, {}).get("oturum", 0), "Gün": siniflar.get(ad, {}).get("gun", 0)}
                            for ad in SINIFLAR])
    sol, sag = st.columns([2, 3], gap="large")
    with sol:
        st.markdown("#### Sınıf başına kare, oturum ve gün")
        cubuk = alt.Chart(cerceve).mark_bar(cornerRadiusEnd=2, size=22).encode(
            y=alt.Y("Sınıf:N", sort=list(cerceve["Sınıf"]), title=None, axis=alt.Axis(minExtent=100)),
            x=alt.X("Kare:Q", title="Kullanılabilir kare"),
            color=alt.Color("Sınıf:N", scale=ortak.SINIF_OLCEGI, legend=None),
            tooltip=["Sınıf", "Kare", "Oturum", "Gün"])
        yazi = alt.Chart(cerceve).mark_text(align="left", dx=6, color=stil.MUREKKEP).encode(
            y=alt.Y("Sınıf:N", sort=list(cerceve["Sınıf"])), x="Kare:Q", text="etiket:N"
        ).transform_calculate(etiket="datum.Kare + ' kare, ' + datum.Oturum + ' oturum, ' + datum['Gün'] + ' gün'")
        ortak.grafik((cubuk + yazi).encode(x=alt.X("Kare:Q", scale=alt.Scale(domain=[0, cerceve["Kare"].max() * 2.6]))), 230)
        ortak.not_kutusu("Off_platform yalnızca 3 oturum ve 2 günden, Layer_shifting 2 günden gelir: gün bazlı "
                         "değerlendirmede en kırılgan iki sınıf.")
    with sag:
        st.markdown("#### Her sınıftan kareler")
        adet = 4
        for sinif in SINIFLAR:
            kareler = ortak.sinif_kareleri(sinif)
            ortak.sinif_rozetleri([sinif], {sinif: f"{sinif} · {siniflar.get(sinif, {}).get('kullanilabilir', '?')} kare"})
            if not kareler:
                st.caption("Veri klasörü bulunamadı.")
                continue
            secilen = [kareler[round(i * (len(kareler) - 1) / (adet - 1))] for i in range(adet)]
            for sutun, yol in zip(st.columns(adet), secilen):
                an = ortak.veri.zaman_damgasi(yol)
                sutun.image(ortak.kucuk_resim(yol, 420), caption=an.strftime("%d.%m.%Y %H:%M") if an else Path(yol).name,
                            width="stretch")

# --- Oturum ve gün yapısı --------------------------------------------------------------------
with sekme_yapi:
    sol, sag = st.columns([2, 3], gap="large")
    with sol:
        st.markdown("#### Gün × sınıf (kare sayısı)")
        satirlar = [{"Gün": ortak.gun_adi(gun), "Sınıf": ortak.sinif_adi(sinif), "Kare": adet}
                    for gun, sayilar in zip(gunler, s.get("gun_sinif", [])) for sinif, adet in zip(SINIFLAR, sayilar)]
        isi = pd.DataFrame(satirlar)
        taban = alt.Chart(isi).encode(
            x=alt.X("Sınıf:N", sort=[ortak.sinif_adi(x) for x in SINIFLAR], title=None, axis=alt.Axis(labelAngle=0, orient="top")),
            y=alt.Y("Gün:N", sort=[ortak.gun_adi(g) for g in gunler], title=None), tooltip=["Gün", "Sınıf", "Kare"])
        kutular = taban.mark_rect(stroke=stil.YUZEY, strokeWidth=2).encode(
            color=alt.condition("datum.Kare > 0", alt.Color("Sınıf:N", scale=ortak.SINIF_OLCEGI, legend=None), alt.value("#F4F6F8")),
            opacity=alt.Opacity("Kare:Q", scale=alt.Scale(domain=[0, max(isi["Kare"].max(), 1)], range=[0.25, 1]), legend=None))
        sayilar = taban.transform_filter("datum.Kare > 0").mark_text(fontSize=13, fontWeight=500, color=stil.MUREKKEP).encode(text="Kare:Q")
        ortak.grafik(kutular + sayilar, 360)
        ortak.not_kutusu("Hiçbir gün beş sınıfı birden içermez; çoğu gün iki sınıflıdır. Günü tanıyan model sınıfı da "
                         "büyük ölçüde tahmin eder: kısa yolun kaynağı.")
    with sag:
        st.markdown("#### Oturum zaman çizelgesi")
        if oturumlar.empty:
            st.caption("Oturum listesi yok.")
        else:
            cizelge = oturumlar.copy()
            baslangic = [datetime.fromisoformat(b) for b in cizelge["baslangic"]]
            cizelge["Gün"] = [ortak.gun_adi(g) for g in cizelge["gun"]]
            cizelge["bas"] = [b.hour + b.minute / 60 for b in baslangic]
            cizelge["bit"] = cizelge["bas"] + cizelge["sure_dk"].clip(lower=4) / 60
            cizelge["Sınıf"] = [ortak.sinif_adi(x) for x in cizelge["sinif"]]
            cizelge["Saat"] = [b.strftime("%H:%M") for b in baslangic]
            cizelge["Süre"] = [f"{tr(d, 0)} dk" for d in cizelge["sure_dk"]]
            cubuklar = alt.Chart(cizelge).mark_bar(height=16, cornerRadius=2).encode(
                y=alt.Y("Gün:N", sort=[ortak.gun_adi(g) for g in gunler], title=None),
                x=alt.X("bas:Q", title="Günün saati", scale=alt.Scale(domain=[8, 22], clamp=True),
                        axis=alt.Axis(values=list(range(8, 23, 2)), labelExpr="datum.value + ':00'")),
                x2="bit:Q", color=alt.Color("Sınıf:N", scale=ortak.SINIF_OLCEGI, title=None),
                tooltip=[alt.Tooltip("oturum:N", title="Oturum"), "Sınıf", "Gün", "Saat", "Süre", alt.Tooltip("kare:Q", title="Kare")])
            ortak.grafik(cubuklar, 360)
            st.caption(f"{len(cizelge)} oturum; her çubuk bir baskı. Oturum içi kareler ~30 sn arayla çekilmiş, "
                       "birbirinin neredeyse aynısıdır.")
        with st.expander("Oturum listesi"):
            if not oturumlar.empty:
                liste = pd.DataFrame({"Oturum": oturumlar["oturum"], "Sınıf": [ortak.sinif_adi(x) for x in oturumlar["sinif"]],
                                      "Gün": [ortak.gun_adi(g) for g in oturumlar["gun"]], "Kare": oturumlar["kare"],
                                      "Süre (dk)": oturumlar["sure_dk"]})
                ortak.tablo(liste, yukseklik=320)

# --- Sızıntı ---------------------------------------------------------------------------------
with sekme_sizinti:
    st.html('<div class="fdm-soru">Kareler rastgele %70/%15/%15 bölünürse ne ölçmüş oluruz?</div>')
    a02 = ortak.sonuc("a02")
    rastgele_oturum = ham("a01", "bolme_rastgele", "test", "oturum", "toplam")
    oturum_test = ham("a01", "bolme_oturum", "test", "oturum", "toplam")
    kartlar = st.columns(4)
    model = ham("a02", "modeller", "mobilenet_v2", "test", varsayilan={})
    ortak.metrik_karti("Rastgele bölmede test doğruluğu", yuzde(model["dogruluk"]) if model else None,
                       "MobileNetV2, tam kare", vurgu=True, hedef=kartlar[0])
    ortak.metrik_karti("Test karesinin oturumu eğitimde", yuzde(s.get("rastgele_test_oturumu_egitimde_orani")),
                       f"testteki {rastgele_oturum} oturumun hepsi eğitimde de var", hedef=kartlar[1])
    medyan = ham("a02", "sizinti", "zaman_farki_medyan_sn")
    ortak.metrik_karti("En yakın eğitim karesine uzaklık", f"{medyan:.0f} sn" if medyan is not None else None,
                       f"medyan; {yuzde(ham('a02', 'sizinti', 'zaman_farki_60sn_orani'))} kadarı 60 sn içinde"
                       if medyan is not None else "", hedef=kartlar[2])
    ortak.metrik_karti("Oturum bazlı bölmede ortak oturum", "0", f"test: {oturum_test} oturum, hiçbiri eğitimde yok",
                       hedef=kartlar[3])
    if a02 is None:
        ortak.eksik_kutusu("a02")
    else:
        st.markdown("#### Rastgele bölmede iki kümeye düşen komşu kareler")
        ciftler = a02["sonuc"].get("secilen_ciftler", [])
        for cift in ciftler:
            test_yolu, egitim_yolu = (ortak.veri.tam_yol(cift[k]) for k in ("test", "egitim"))
            if not (Path(test_yolu).exists() and Path(egitim_yolu).exists()):
                continue
            with st.container(border=True):
                bilgi, sol, sag = st.columns([1.1, 2, 2], vertical_alignment="center")
                with bilgi:
                    ortak.sinif_rozetleri([cift["sinif"]])
                    st.markdown(f"**{cift['oturum']}**")
                    st.markdown(f"Aradaki süre: **{abs(cift['zaman_farki_sn']):.0f} sn**")
                sol.image(ortak.kucuk_resim(test_yolu, 520), caption="Test kümesi", width="stretch")
                sag.image(ortak.kucuk_resim(egitim_yolu, 520), caption="Eğitim kümesi", width="stretch")
        if not ciftler:
            ortak.sekil_goster("a02_komsu_kareler.png", "Rastgele bölmede eğitim ve test kümesine düşen komşu kareler")
        metin = ortak.rapor("a02", "sizinti_metni")
        if metin:
            ortak.not_kutusu(metin + " Model kusuru değil, o baskının karesini ezberleyerek aynı skoru alabilir.")
        ortak.yorum_goster("a02")

# --- Bölmeler --------------------------------------------------------------------------------
with sekme_bolme:
    st.markdown("#### Üç değerlendirme düzeyi")
    sol, orta, sag = st.columns(3, gap="medium")
    with sol:
        with st.container(border=True):
            st.markdown("**Rastgele kare bölmesi**")
            st.caption("Yalnızca sızıntıyı göstermek için (A02). Aynı baskının kareleri iki kümeye dağılır.")
    with orta:
        with st.container(border=True):
            st.markdown("**Oturum bazlı** %70 / %15 / %15 ve 3 katlamalı ÇD")
            st.caption("Bir oturum tek kümede kalır; ama aynı günün başka oturumu eğitimde olabilir.")
    with sag:
        with st.container(border=True):
            st.markdown("**Gün bazlı: bir günü dışarıda bırak** (başlık metriği)")
            st.caption("8 günün her biri sırayla test; tahminler birleştirilip tek skor verilir.")

    def bolme_cercevesi(anahtar):
        satirlar = []
        for parca, ad in (("egitim", "Eğitim"), ("dogrulama", "Doğrulama"), ("test", "Test")):
            ozet = s.get(anahtar, {}).get(parca, {})
            for sinif in SINIFLAR:
                satirlar.append({"Parça": ad, "Sınıf": ortak.sinif_adi(sinif), "Kare": ozet.get("kare", {}).get(sinif, 0),
                                 "Oturum": ozet.get("oturum", {}).get(sinif, 0)})
        return pd.DataFrame(satirlar)

    sol, sag = st.columns(2, gap="large")
    for sutun, anahtar, baslik in ((sol, "bolme_oturum", "Oturum bazlı bölme"), (sag, "bolme_rastgele", "Rastgele bölme")):
        with sutun:
            st.markdown(f"#### {baslik}")
            cerceve = bolme_cercevesi(anahtar)
            cizim = alt.Chart(cerceve).mark_bar(size=26).encode(
                y=alt.Y("Parça:N", sort=["Eğitim", "Doğrulama", "Test"], title=None),
                x=alt.X("Kare:Q", title="Kare", stack="zero"),
                color=alt.Color("Sınıf:N", scale=ortak.SINIF_OLCEGI, title=None),
                order=alt.Order("sira:Q"), tooltip=["Parça", "Sınıf", "Kare", alt.Tooltip("Oturum:Q", title="Bu sınıftan oturum")]
            ).transform_calculate(sira=f"indexof({[ortak.sinif_adi(x) for x in SINIFLAR]}, datum['Sınıf'])")
            ortak.grafik(cizim, 190)
    st.markdown("#### Gün bazlı katlamalar")
    katlamalar = s.get("katlamalar_gun", [])
    if katlamalar:
        liste = pd.DataFrame([{"Katlama": k["katlama"], "Test günü": ortak.gun_adi(k["gun"]),
                               "Test karesi": k["test"]["kare"]["toplam"], "Test oturumu": k["test"]["oturum"]["toplam"],
                               "Testteki sınıflar": ", ".join(ortak.sinif_adi(x) for x in SINIFLAR if k["test"]["kare"].get(x)),
                               "Eğitim karesi": k["egitim"]["kare"]["toplam"],
                               "Doğrulama karesi": k["dogrulama"]["kare"]["toplam"]} for k in katlamalar])
        ortak.tablo(liste)
    with st.expander("Rapor tabloları (A01)"):
        ortak.rapor_tablolari("a01", ["sinif_tablosu", "bolme_tablosu", "gun_katlama_tablosu"],
                              {"sinif_tablosu": "Sınıflar", "bolme_tablosu": "Oturum bazlı bölme",
                               "gun_katlama_tablosu": "Gün bazlı katlamalar"})
    ortak.yorum_goster("a01")
