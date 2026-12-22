"""Görsel dil: renkler, karar durumları, CSS ve Altair grafik ayarları.

Sınıf renkleri `fdm.cizim.SINIF_RENGI` ile aynıdır ve tüm sayfalarda tek kaynaktan gelir.
Karar durumları renkten çok çizgi biçimiyle ayrışır (sınıf renkleriyle yarışmasın diye):
    kesin        dolu çerçeve, sol kenarda sınıf rengi
    emin_degil   kesik çizgili çerçeve, kehribar
    benzemiyor   taralı gri zemin (karar yok)
"""
import altair as alt
import streamlit as st

MUREKKEP = "#16202B"
IKINCIL = "#5A6775"
CIZGI = "#CBD3DC"
ZEMIN = "#EEF1F4"
YUZEY = "#FFFFFF"
BIRINCIL = "#1F4E79"
SOLUK = "#A9B4C0"

DOGRU = "#2F7D4F"
KEHRIBAR = "#B7791F"
YANLIS = "#b8514e"

KARAR = {
    "kesin": {"ad": "Kesin karar", "renk": DOGRU, "ikon": ":material/check_circle:"},
    "emin_degil": {"ad": "Emin değil", "renk": KEHRIBAR, "ikon": ":material/help:"},
    "benzemiyor": {"ad": "Eğitim verisine benzemiyor", "renk": IKINCIL, "ikon": ":material/block:"},
}
SONUC_RENGI = {"Doğru": DOGRU, "Emin değil": KEHRIBAR, "Yanlış": YANLIS}
# Değerlendirme düzeyleri (yolculuk grafiği ve aşama etiketleri).
DUZEY_RENGI = {"Rastgele kare bölmesi": YANLIS, "Oturum bazlı": SOLUK, "Gün bazlı": BIRINCIL}

YAZI = "IBM Plex Sans, sans-serif"
BASLIK_YAZISI = "Barlow Semi Condensed, IBM Plex Sans, sans-serif"

CSS = f"""
<style>
[data-testid="stAppDeployButton"] {{ display: none; }}
.block-container {{ padding-top: 4.2rem; padding-bottom: 4rem; max-width: 1500px; }}
h1 {{ letter-spacing: -0.01em; }}
[data-testid="stSidebar"] [data-testid="stSidebarNav"] span {{ font-size: 0.95rem; }}

.fdm-ust {{ border-bottom: 2px solid {MUREKKEP}; padding-bottom: .55rem; margin-bottom: 1.1rem; }}
.fdm-ust h1 {{ font-family: {BASLIK_YAZISI}; font-size: 2.1rem; font-weight: 600; margin: 0; padding: 0; line-height: 1.15; }}
.fdm-ust p {{ color: {IKINCIL}; margin: .25rem 0 0 0; max-width: 78ch; }}

.fdm-kart {{ background: {YUZEY}; border: 1px solid {CIZGI}; border-radius: 4px; padding: .8rem 1rem .85rem 1rem; height: 100%; }}
.fdm-kart .etiket {{ color: {IKINCIL}; font-size: .82rem; line-height: 1.25; }}
.fdm-kart .deger {{ font-family: {BASLIK_YAZISI}; font-size: 2.15rem; font-weight: 600; line-height: 1.1; margin-top: .15rem;
                    font-variant-numeric: tabular-nums; }}
.fdm-kart .alt {{ color: {IKINCIL}; font-size: .82rem; margin-top: .2rem; font-variant-numeric: tabular-nums; }}
.fdm-kart.vurgu {{ border-top: 4px solid {BIRINCIL}; padding-top: calc(.8rem - 3px); }}
.fdm-kart.bos .deger {{ color: {SOLUK}; }}

.fdm-rozet {{ display: inline-flex; align-items: center; gap: .4rem; font-size: .85rem; font-weight: 500; white-space: nowrap;
              padding: .1rem .55rem .1rem .45rem; border: 1px solid {CIZGI}; border-radius: 3px; background: {YUZEY}; }}
.fdm-rozet i {{ width: .7rem; height: .7rem; border-radius: 2px; display: inline-block; }}
.fdm-rozet small {{ color: {IKINCIL}; font-weight: 400; }}
.fdm-rozetler {{ display: flex; flex-wrap: wrap; gap: .4rem; }}

.fdm-karar {{ background: {YUZEY}; border: 2px solid {MUREKKEP}; border-left-width: 10px; border-radius: 4px; padding: .85rem 1.1rem; }}
.fdm-karar .durum {{ font-size: .82rem; color: {IKINCIL}; }}
.fdm-karar .sinif {{ font-family: {BASLIK_YAZISI}; font-size: 1.9rem; font-weight: 600; line-height: 1.15; }}
.fdm-karar .ek {{ font-size: .9rem; margin-top: .3rem; }}
.fdm-karar.emin_degil {{ border: 2px dashed {KEHRIBAR}; border-left: 10px solid {KEHRIBAR}; }}
.fdm-karar.benzemiyor {{ border: 2px solid {SOLUK}; border-left: 10px solid {IKINCIL};
    background: repeating-linear-gradient(135deg, {YUZEY} 0 9px, #E6EAEF 9px 12px); }}
.fdm-karar.benzemiyor .sinif {{ color: {IKINCIL}; }}
.fdm-karar.kucuk .sinif {{ font-size: 1.35rem; }}

.fdm-olcek {{ position: relative; height: 34px; margin: .3rem 0 1.5rem 0; }}
.fdm-olcek .yol {{ position: absolute; left: 0; right: 0; top: 12px; height: 10px; background: #E3E8EE; border: 1px solid {CIZGI}; }}
.fdm-olcek .dolu {{ position: absolute; left: 0; top: 12px; height: 10px; }}
.fdm-olcek .esik {{ position: absolute; top: 4px; height: 26px; width: 2px; background: {MUREKKEP}; }}
.fdm-olcek .esik span {{ position: absolute; top: 28px; left: -2.2rem; width: 4.4rem; text-align: center; font-size: .75rem; color: {IKINCIL}; }}

.fdm-not {{ border-left: 3px solid {SOLUK}; padding: .1rem 0 .1rem .8rem; color: {IKINCIL}; font-size: .9rem; margin: .4rem 0; }}
.fdm-soru {{ font-size: 1.05rem; border-left: 4px solid {BIRINCIL}; padding: .15rem 0 .15rem .8rem; margin: .2rem 0 1rem 0; max-width: 85ch; }}
.fdm-adim {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(260px, 1fr)); gap: .8rem; margin: 0 0 .8rem 0; }}
.fdm-adim > div {{ background: {YUZEY}; border: 1px solid {CIZGI}; border-top: 4px solid {SOLUK}; border-radius: 4px;
                   padding: .7rem 1rem .8rem 1rem; line-height: 1.45; }}
.fdm-adim > div.bulgu {{ border-top-color: {BIRINCIL}; }}
.fdm-adim > div.sonra {{ border-top-color: {KEHRIBAR}; }}
.fdm-adim b {{ display: block; font-family: {BASLIK_YAZISI}; font-size: 1.1rem; font-weight: 600; margin-bottom: .2rem; }}
.fdm-neden {{ background: {YUZEY}; border: 1px solid {CIZGI}; border-left: 4px solid {BIRINCIL}; border-radius: 4px; padding: .6rem 1rem;
              margin-bottom: .8rem; max-width: 110ch; }}
.fdm-kenar {{ font-family: {BASLIK_YAZISI}; font-size: 1.25rem; font-weight: 600; color: #FFFFFF; line-height: 1.2; }}
.fdm-kenar small {{ display: block; font-family: {YAZI}; font-size: .78rem; font-weight: 400; color: #9AA8B7; margin-top: .2rem; }}
</style>
"""


def uygula():
    """Sayfa CSS'ini basar (her çalıştırmada bir kez, uygulama.py çağırır)."""
    st.html(CSS)


# Grafiklerde sistem yazı tipi: Vega etiketleri web yazı tipi inmeden ölçerse uzun adlar kesiliyor.
GRAFIK_YAZISI = "'Segoe UI', Roboto, 'Helvetica Neue', Arial, sans-serif"


def etiket_payi(adlar, sinir):
    """Eksen etiketlerine ayrılacak en az piksel (12 px yazı); ilk çizimdeki dar ölçüme güvenmemek için."""
    return min(sinir, round(6.6 * max((len(str(ad)) for ad in adlar), default=0)) + 8)


def grafik_ayari(grafik):
    """Altair grafiğine ortak görünümü uygular (yazı tipi, ızgara, eksen renkleri)."""
    return (
        grafik.configure(font=GRAFIK_YAZISI, background="transparent")
        .configure_view(stroke=None)
        .configure_axis(labelColor=IKINCIL, titleColor=IKINCIL, gridColor="#E3E8EE", domainColor=CIZGI, tickColor=CIZGI,
                        labelFontSize=12, titleFontSize=12, titleFontWeight="normal", labelLimit=260)
        .configure_legend(labelLimit=320, columns=3, symbolStrokeWidth=3,
                          labelColor=MUREKKEP, titleColor=IKINCIL, labelFontSize=12, titleFontSize=12,
                          titleFontWeight="normal", orient="top", symbolType="square")
        .configure_header(labelColor=IKINCIL, titleColor=IKINCIL, labelFontSize=12)
        .configure_title(font=BASLIK_YAZISI, fontSize=16, anchor="start", color=MUREKKEP)
    )


ONDALIK = "replace(format(datum.value, '.1f'), '.', ',')"
ONDALIK2 = "replace(format(datum.value, '.2f'), '.', ',')"


def renk_olcegi(sozluk):
    """{ad: renk} sözlüğünden Altair renk ölçeği."""
    return alt.Scale(domain=list(sozluk), range=list(sozluk.values()))
