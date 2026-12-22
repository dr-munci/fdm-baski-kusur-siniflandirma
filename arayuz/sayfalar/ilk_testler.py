"""2. İlk testler: nasıl ölçtük (bölmeler, a01) ve ilk üç deney (a02–a04)."""
import altair as alt
import pandas as pd
import streamlit as st

import gezgin
import hikaye
import ortak
from ortak import SINIFLAR

ortak.sayfa_basligi("2. İlk testler: ne bulduk?", "Önce ölçümün birimini seçtik, sonra en bilinen yöntemle başladık. On halkalı "
                    "zincirin ilk üçü burada; her halka bir öncekinin açtığı soruyu cevaplar.")

with st.expander("Nasıl ölçtük? Eğitim, doğrulama ve test kümeleri"):
    st.markdown("Ağırlıklar **eğitim** (%70) ile öğrenilir, **doğrulama** (%15) eğitimi ne zaman durduracağımızı söyler, **test** (%15) "
                "en sonda bir kez bakılır. Asıl soru bölmenin birimidir: kareleri mi dağıtmalı, baskıları (oturumları) mı?")
    st.markdown("**Macro-F1:** her sınıfın F1 skorunun eşit ağırlıklı ortalaması; kalabalık sınıf sonucu tek başına belirleyemez. "
                "Rastgele tahminin düzeyi beş sınıfta 0,20 dolayındadır.")

    def bolme_cercevesi(anahtar):
        satirlar = []
        for parca, ad in (("egitim", "Eğitim"), ("dogrulama", "Doğrulama"), ("test", "Test")):
            ozet = ortak.ham("a01", anahtar, parca, varsayilan={})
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
    st.caption("Rastgele bölmede bir baskının kareleri üç kümeye birden dağılır; oturum bazlı bölmede bir baskı tek kümede kalır.")

son_adim = gezgin.adim_sayfasi(hikaye.ILK_TESTLER, "adim_ilk")
if son_adim:
    st.html(f'<div class="fdm-soru"><b>İlk testlerden çıkan asıl soru:</b> {hikaye.SORU}</div>')
    ortak.sonraki_bolum("sayfalar/sorunlar.py", "3. Sorunları tek tek çözmek")
