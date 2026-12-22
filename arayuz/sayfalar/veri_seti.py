"""1. Veri seti (açılış): sınıflar, örnek kareler, oturum/gün yapısı (a01). Yalnızca sayarak bilinenler; deney sonucu yok."""
from datetime import datetime
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

import ortak
import stil
from ortak import SINIFLAR, tam_sayi, tr, yuzde

ortak.sayfa_basligi(
    "1. Veri seti: elimizde ne vardı?",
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

siniflar = s.get("siniflar", {})
sekme_sinif, sekme_yapi, sekme_soru = st.tabs(
    ["Sınıflar ve örnek kareler", "Oturum ve gün yapısı", "Ne biliyoruz, ne bilmiyoruz?"])

# --- Sınıflar --------------------------------------------------------------------------------
with sekme_sinif:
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
        ortak.not_kutusu("Kare sayısı yanıltıcı olabilir: Off_platform yalnızca 3 oturum ve 2 günden, "
                         "Layer_shifting 2 günden gelir.")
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
        ortak.not_kutusu("Hiçbir gün beş sınıfı birden içermez; çoğu gün iki sınıflıdır. Risk: model kusuru "
                         "değil günü (ışık, kadraj, filament rengi) öğrenebilir. Olup olmadığını testlerde sınayacağız.")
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

# --- Kesin olanlar ve açık sorular ------------------------------------------------------------
with sekme_soru:
    sol, sag = st.columns(2, gap="large")
    with sol:
        st.markdown("#### Yalnızca sayarak görülenler")
        for baslik, metin in (
                ("Kusursuz baskı yok", "Beş sınıfın hepsi kusur. Model her kareye bir kusur adı verecek."),
                ("Tek kurulum", "Tek yazıcı, tek kamera açısı. Başka koşulları bu veriyle ölçemeyiz."),
                ("Sınıflar günlere dağınık", f"Layer_shifting yalnız {siniflar.get('Layer_shifting', {}).get('gun', 2)} günde, "
                                             f"ikisinde de Cracking ile aynı parça. Elde {len(oturumlar)} baskı var.")):
            with st.container(border=True):
                st.markdown(f"**{baslik}**")
                st.markdown(metin)
    with sag:
        st.markdown("#### Testle cevaplanacak açık sorular")
        for baslik, metin in (
                ("Kusuru mu, günü mü?", "Model kusuru mu öğrenecek, yoksa ışık, kadraj, filament gibi gün izlerini mi?"),
                ("Benzer kusurlar ayrılır mı?", "Cracking ile Layer_shifting birbirine benziyor ve hep aynı günlerde. Ayrılabilecek mi?"),
                ("40 baskı yeter mi?", "Bu kadar az bağımsız örnekle hiç görülmemiş bir baskıya genellenebilir mi?")):
            with st.container(border=True):
                st.markdown(f"**{baslik}**")
                st.markdown(metin)

with st.expander("Rapor tablosu (A01): sınıflar"):
    ortak.rapor_tablolari("a01", ["sinif_tablosu"])

ortak.sonraki_bolum("sayfalar/ilk_testler.py", "2. İlk testler")
