"""Tüm aşamalar (başvuru): rapor bölümleriyle aynı sırada A01–A16; bir soru gelince ilgili deneye gitmek için."""
import streamlit as st

import gezgin
import ortak

ortak.sayfa_basligi("Tüm aşamalar", "Başvuru sayfası: A01–A16, rapor bölümleriyle aynı sırada, bütün tablo ve ayarlarıyla.")

kisalar = [asama.kisa for asama in ortak.ASAMALAR]
secim = st.selectbox("Aşama", kisalar, key="deney", format_func=lambda k: (
    f"A{ortak.ASAMA[k].no:02d} {ortak.ASAMA[k].baslik}" + ("" if ortak.sonuc(k) else " (bekliyor)")))
gezgin.govde(secim)
