"""Dış veri ve web görselleri: kamera kısa yolu (A12), dağılım dışı dedektörü (A13) ve internetten toplanan
görsellerle test (A15) — galeri, filtreler ve etiket düzenleme (`veri_ek/web_etiketleri.csv`)."""
import csv
import os

import altair as alt
import pandas as pd
import streamlit as st

import dis_gorunum
import hikaye
import ortak
import stil
from ortak import yuzde

SUTUNLAR = ["kaynak", "dosya", "arama_sinifi", "etiket", "cekim", "durum", "adres", "not", "inceleme"]
ETIKETLER = [*ortak.SINIFLAR, "Kusursuz"]
CEKIM_ADI = {"yazicida": "Yazıcıda / tablada", "masada": "Masada / elde"}
SAYFA_BOYUTU = 12
# Sonuç dosyasının sütun adları aşamaya göre değişebilir; ilk bulunan kullanılır.
ADAYLAR = {
    "tahmin": ("tahmin", "ana_tahmin", "m5_tahmin", "sinif", "tahmin_sinif"),
    "guven": ("guven", "ana_guven", "olasilik", "m5_olasilik"),
    "karar": ("karar", "ana_karar", "m5_karar"),
    "uzaklik": ("ood_uzaklik", "uzaklik"),
    "esik": ("ood_esik", "ood_esigi"),
}
SONUC_ADI = {"dogru": "Doğru", "yanlis": "Yanlış", "emin_degil": "Emin değil", "benzemiyor": "Benzemiyor"}
SONUC_RENGI = {"Doğru": stil.DOGRU, "Yanlış": stil.YANLIS, "Emin değil": stil.KEHRIBAR, "Benzemiyor": "#3D4753"}


def etiketleri_oku():
    """Etiket dosyasının satırları (sözlük listesi). Adresinde tırnaksız virgül olan satırlar onarılır."""
    with open(ortak.WEB_ETIKET, encoding="utf-8", newline="") as dosya:
        okuyucu = csv.reader(dosya)
        basliklar = next(okuyucu, None) or SUTUNLAR
        satirlar = []
        for hucreler in okuyucu:
            if not hucreler:
                continue
            fazla = len(hucreler) - len(basliklar)
            if fazla > 0 and "adres" in basliklar:   # adres sütunu virgülle bölünmüş
                i = basliklar.index("adres")
                hucreler = hucreler[:i] + [",".join(hucreler[i:i + fazla + 1])] + hucreler[i + fazla + 1:]
            hucreler = hucreler + [""] * (len(basliklar) - len(hucreler))
            satirlar.append(dict(zip(basliklar, hucreler)))
    return basliklar, satirlar


def etiketleri_yaz(basliklar, satirlar):
    """Etiket dosyasını yazar (önce geçici dosyaya, sonra yerine taşınır)."""
    gecici = ortak.WEB_ETIKET.with_suffix(".csv.gecici")
    with open(gecici, "w", encoding="utf-8", newline="") as dosya:
        yazici = csv.DictWriter(dosya, fieldnames=basliklar, extrasaction="ignore")
        yazici.writeheader()
        yazici.writerows(satirlar)
    os.replace(gecici, ortak.WEB_ETIKET)


@st.cache_data(show_spinner=False)
def _sonuclari_oku(yol, _degisim):
    return pd.read_csv(yol, dtype=str, keep_default_na=False)


def sonuclari_oku():
    """Görsel başına model sonuçları: {dosya: {"tahmin", "guven", "karar", "uzaklik", "esik"}} (dosya yoksa boş)."""
    if not ortak.WEB_SONUC.exists():
        return {}
    try:
        cerceve = _sonuclari_oku(str(ortak.WEB_SONUC), ortak.WEB_SONUC.stat().st_mtime_ns)
    except Exception:
        return {}
    if "dosya" not in cerceve:
        return {}
    sutun = {alan: next((a for a in adaylar if a in cerceve.columns), None) for alan, adaylar in ADAYLAR.items()}
    sonuclar = {}
    for satir in cerceve.to_dict("records"):
        kayit = {alan: satir.get(ad, "") if ad else "" for alan, ad in sutun.items()}
        if not kayit["karar"] and str(satir.get("benzemiyor", "")).lower() == "true":
            kayit["karar"] = "benzemiyor"
        sonuclar[satir["dosya"]] = kayit
    return sonuclar


def sayi(metin):
    try:
        return float(metin)
    except (TypeError, ValueError):
        return None


def sonuc_turu(satir, sonuc):
    """Bir görselin sonucu: "dogru" | "yanlis" | "emin_degil" | "benzemiyor" | None (değerlendirilmedi)."""
    if not sonuc or not sonuc.get("tahmin") or not satir.get("etiket"):
        return None
    karar = sonuc.get("karar", "")
    if karar == "benzemiyor":
        return "benzemiyor"
    if karar in ("emin_degil", "emin_degilim"):
        return "emin_degil"
    return "dogru" if sonuc["tahmin"] == satir["etiket"] else "yanlis"


@st.dialog("Etiketi düzenle", width="large")
def duzenle(dosya_adi):
    basliklar, satirlar = etiketleri_oku()
    satir = next((s for s in satirlar if s["dosya"] == dosya_adi), None)
    if satir is None:
        st.error("Bu görsel etiket dosyasında yok.")
        return
    sol, sag = st.columns([1.3, 1], gap="large")
    yol = ortak.WEB_GORSEL / dosya_adi
    with sol:
        if yol.exists():
            st.image(ortak.kucuk_resim(str(yol), 760, en_cok_yukseklik=560))
        st.caption(f"{dosya_adi}. Arama sınıfı: {ortak.sinif_adi(satir.get('arama_sinifi', ''))}. "
                   + (f"[Kaynak]({satir['adres']})" if satir.get("adres", "").startswith("http") else ""))
    with sag, st.form("web_etiket_formu", border=False):
        secenekler = [*ETIKETLER, ""]
        etiket = st.selectbox("Etiket", secenekler, index=secenekler.index(satir["etiket"]) if satir.get("etiket") in secenekler else len(ETIKETLER),
                              format_func=lambda e: ortak.sinif_adi(e, iki_dil=True) if e else "Elendi (kullanılmaz)")
        cekim = st.radio("Çekim", list(CEKIM_ADI), index=list(CEKIM_ADI).index(satir["cekim"]) if satir.get("cekim") in CEKIM_ADI else 0,
                         format_func=CEKIM_ADI.get, horizontal=True)
        notu = st.text_input("Not", satir.get("not", ""))
        st.caption("\"Elendi\": grafik, yazılı görsel, ekran görüntüsü, stok görsel ya da kusur seçilemiyor. Kaydedince görsel "
                   "\"incelendi\" olarak işaretlenir; sonuçlar web testi aşaması yeniden çalışınca güncellenir.")
        if st.form_submit_button("Etiketi kaydet", type="primary", icon=":material/save:"):
            satir.update({"etiket": etiket, "cekim": cekim if etiket else "", "durum": "kullanildi" if etiket else "elendi",
                          "not": notu, "inceleme": "evet"})
            etiketleri_yaz(basliklar, satirlar)
            st.session_state["web_bildirim"] = f"Etiket kaydedildi: {dosya_adi}"
            st.rerun()


# --- Sayfa -----------------------------------------------------------------------------------

ortak.sayfa_basligi("5. İndirdiğimiz verilerle test", "Sistem tek bir yazıcı ve kamerayla eğitildi. Bu sayfa sınırı gösterir: başka "
                    "kameradan gelen görüntüde ne olur, model ne zaman susar, internetteki fotoğraflarda ne kadar işe yarar?")

sekme_kamera, sekme_ood, sekme_web = st.tabs(["Kamera kısa yolu (A12)", "\"Benzemiyor\" dedektörü (A13)", "Web görselleri (A15)"])

with sekme_kamera:
    st.html(f'<div class="fdm-soru">{ortak.ASAMA["a12"].soru}</div>')
    st.html(f'<div class="fdm-neden"><b>Neden?</b> {hikaye.DIS_NEDEN["a12"]}</div>')
    a12 = ortak.sonuc("a12")
    if a12 is None:
        ortak.eksik_kutusu("a12")
    else:
        try:
            dis_gorunum.a12(a12, "dis_a12", ayrinti=False)
        except (KeyError, TypeError, ValueError, AttributeError):
            ortak.rapor_tablolari("a12", ["skz_tablosu", "nimbus_tablosu", "nimbus_ekleme_tablosu"])
        ortak.yorum_goster("a12")
        st.page_link("sayfalar/deneyler.py", label="Tüm tablolar: Tüm aşamalar, A12", icon=":material/science:")

with sekme_ood:
    st.html(f'<div class="fdm-soru">{ortak.ASAMA["a13"].soru}</div>')
    st.html(f'<div class="fdm-neden"><b>Neden?</b> {hikaye.DIS_NEDEN["a13"]}</div>')
    a13 = ortak.sonuc("a13")
    if a13 is None:
        ortak.eksik_kutusu("a13")
    else:
        try:
            dis_gorunum.a13(a13, "dis_a13", ayrinti=False)
        except (KeyError, TypeError, ValueError, AttributeError):
            ortak.rapor_tablolari("a13", ["tablo", "dedektor_karsilastirma"])
        ortak.yorum_goster("a13")
        st.page_link("sayfalar/deneyler.py", label="Dedektör karşılaştırması: Tüm aşamalar, A13", icon=":material/science:")

with sekme_web:
    st.html(f'<div class="fdm-soru">{ortak.ASAMA["a15"].soru}</div>')
    st.html(f'<div class="fdm-neden"><b>Neden?</b> {hikaye.DIS_NEDEN["a15"]}</div>')
    a15 = ortak.sonuc("a15")
    if a15 is None:
        ortak.eksik_kutusu("a15")
    else:
        ortak.rapor_tablolari("a15", ["tablo", "sinif_tablosu"])
        ortak.yorum_goster("a15")

    if not ortak.WEB_ETIKET.exists():
        st.info("**Web görselleri galerisi kapalı** — etiket dosyası (`veri_ek/web_etiketleri.csv`) henüz yok.",
                icon=":material/hourglass_empty:")
        st.stop()

    if st.session_state.get("web_bildirim"):
        st.toast(st.session_state.pop("web_bildirim"), icon=":material/check:")
    basliklar, satirlar = etiketleri_oku()
    sonuclar = sonuclari_oku()
    for satir in satirlar:
        satir["_sonuc"] = sonuc_turu(satir, sonuclar.get(satir["dosya"]))

    kullanilan = [s for s in satirlar if s.get("durum") == "kullanildi"]
    degerlendirilen = [s for s in kullanilan if s["_sonuc"]]
    kartlar = st.columns(5)
    ortak.metrik_karti("Toplanan görsel", len(satirlar), "Bing, Google ve Firecrawl görsel araması", hedef=kartlar[0])
    ortak.metrik_karti("Kullanılan", len(kullanilan), f"{len(satirlar) - len(kullanilan)} görsel elendi", hedef=kartlar[1])
    ortak.metrik_karti("Elle incelenen", sum(s.get("inceleme") == "evet" for s in satirlar), "arayüzde tek tek bakıldı", hedef=kartlar[2])
    if degerlendirilen:
        benzemiyor = sum(s["_sonuc"] == "benzemiyor" for s in degerlendirilen)
        kesin = [s for s in degerlendirilen if s["_sonuc"] in ("dogru", "yanlis")]
        ortak.metrik_karti("Dedektörün susturduğu", yuzde(benzemiyor / len(degerlendirilen), 0),
                           f"{benzemiyor} / {len(degerlendirilen)} görsel", vurgu=True, hedef=kartlar[3])
        ortak.metrik_karti("Karar verilenlerde doğruluk", yuzde(sum(s["_sonuc"] == "dogru" for s in kesin) / len(kesin), 0) if kesin else "–",
                           f"{len(kesin)} görselde karar verildi", hedef=kartlar[4])
    else:
        ortak.metrik_karti("Dedektörün susturduğu", None, hedef=kartlar[3])
        ortak.metrik_karti("Karar verilenlerde doğruluk", None, hedef=kartlar[4])

    if degerlendirilen:
        sol, sag = st.columns(2, gap="large")
        for sutun, alan, baslik, adlandir in ((sol, "cekim", "Çekim tipine göre sonuç", lambda v: CEKIM_ADI.get(v, v or "–")),
                                              (sag, "etiket", "Etikete göre sonuç", ortak.sinif_adi)):
            with sutun:
                st.markdown(f"**{baslik}**")
                sayim = pd.DataFrame([{"Grup": adlandir(s.get(alan, "")), "Sonuç": SONUC_ADI[s["_sonuc"]]} for s in degerlendirilen])
                sayim = sayim.value_counts().reset_index(name="Görsel")
                sayim["sira"] = [list(SONUC_RENGI).index(x) for x in sayim["Sonuç"]]
                cizim = alt.Chart(sayim).mark_bar(size=20).encode(
                    y=alt.Y("Grup:N", title=None), x=alt.X("Görsel:Q", stack="zero"), order="sira:Q",
                    color=alt.Color("Sonuç:N", scale=stil.renk_olcegi(SONUC_RENGI), title=None), tooltip=["Grup", "Sonuç", "Görsel"])
                ortak.grafik(cizim, 130 + 30 * sayim["Grup"].nunique())

    st.markdown("#### Galeri")
    with st.container(border=True):
        f = st.columns([1.6, 1.4, 2.6, 1.9], gap="medium")
        f = [f[0], st.container(), f[1], f[2], f[3]]
        durum = f[0].segmented_control("Durum", ["Kullanılan", "Elenen", "Tümü"], default="Kullanılan", required=True, key="web_durum")
        etiket_secimi = f[1].pills("Etiket", ETIKETLER, selection_mode="multi", format_func=ortak.sinif_adi, key="web_etiket")
        cekim_secimi = f[2].pills("Çekim", list(CEKIM_ADI), selection_mode="multi", key="web_cekim",
                                  format_func=lambda v: {"yazicida": "Yazıcıda", "masada": "Masada"}[v])
        sonuc_secimi = f[3].pills("Model sonucu", list(SONUC_ADI), selection_mode="multi", format_func=SONUC_ADI.get, key="web_sonuc",
                                  disabled=not sonuclar, help=None if sonuclar else "Web testi sonuçları henüz yok.")
        inceleme = f[4].segmented_control("İnceleme", ["Tümü", "İncelenen", "Bekleyen"], default="Tümü", required=True, key="web_inceleme")

    def uygun(s):
        if durum == "Kullanılan" and s.get("durum") != "kullanildi":
            return False
        if durum == "Elenen" and s.get("durum") != "elendi":
            return False
        if etiket_secimi and s.get("etiket") not in etiket_secimi:
            return False
        if cekim_secimi and s.get("cekim") not in cekim_secimi:
            return False
        if sonuc_secimi and s["_sonuc"] not in sonuc_secimi:
            return False
        if inceleme == "İncelenen" and s.get("inceleme") != "evet":
            return False
        if inceleme == "Bekleyen" and s.get("inceleme") == "evet":
            return False
        return True

    secilen = [s for s in satirlar if uygun(s)]
    sayfa_sayisi = max(1, -(-len(secilen) // SAYFA_BOYUTU))
    imza = (durum, tuple(etiket_secimi or ()), tuple(cekim_secimi or ()), tuple(sonuc_secimi or ()), inceleme)
    if st.session_state.get("web_filtre_imzasi") != imza:
        st.session_state["web_filtre_imzasi"] = imza
        st.session_state["web_sayfa"] = 1
    st.session_state["web_sayfa"] = max(1, min(sayfa_sayisi, st.session_state.get("web_sayfa", 1)))

    def sayfa_degistir(adim):
        st.session_state["web_sayfa"] = max(1, min(sayfa_sayisi, st.session_state["web_sayfa"] + adim))

    gezinme = st.columns([1, 1, 6, 2], vertical_alignment="center")
    gezinme[0].button("Önceki", icon=":material/chevron_left:", on_click=sayfa_degistir, args=(-1,), width="stretch",
                      disabled=st.session_state["web_sayfa"] <= 1, key="web_onceki")
    gezinme[1].button("Sonraki", icon=":material/chevron_right:", icon_position="right", on_click=sayfa_degistir, args=(1,),
                      width="stretch", disabled=st.session_state["web_sayfa"] >= sayfa_sayisi, key="web_sonraki")
    gezinme[2].markdown(f"**{len(secilen)}** görsel, sayfa **{st.session_state['web_sayfa']} / {sayfa_sayisi}**")
    if not secilen:
        st.info("Bu filtrelerle eşleşen görsel yok. Filtreleri gevşetin.", icon=":material/filter_alt_off:")
        st.stop()

    bas = (st.session_state["web_sayfa"] - 1) * SAYFA_BOYUTU
    sayfa = secilen[bas:bas + SAYFA_BOYUTU]
    for satir_bas in range(0, len(sayfa), 4):
        for sutun, s in zip(st.columns(4, gap="medium"), sayfa[satir_bas:satir_bas + 4]):
            with sutun, st.container(border=True):
                yol = ortak.WEB_GORSEL / s["dosya"]
                if yol.exists():
                    try:
                        st.image(ortak.kucuk_resim(str(yol), 420, oran=4 / 3), width="stretch")
                    except Exception:
                        st.caption("Görsel açılamadı.")
                else:
                    st.caption("Görsel dosyası bulunamadı.")
                if s.get("etiket"):
                    ek = {"yazicida": "yazıcıda", "masada": "masada"}.get(s.get("cekim"), "")
                    st.html('<div class="fdm-rozetler">' + ortak.sinif_rozeti(s["etiket"], ek or None) + "</div>")
                else:
                    st.caption("Elendi" + (f": {s['not']}" if s.get("not") else ""))
                sonuc = sonuclar.get(s["dosya"])
                if sonuc and sonuc.get("tahmin"):
                    guven = sayi(sonuc.get("guven"))
                    tur = s["_sonuc"]
                    st.markdown(f"Tahmin: **{ortak.sinif_adi(sonuc['tahmin'])}**" + (f" ({yuzde(guven, 0)})" if guven is not None else ""))
                    if tur:
                        st.badge(SONUC_ADI[tur], color={"dogru": "green", "yanlis": "red", "emin_degil": "orange", "benzemiyor": "gray"}[tur])
                    uzaklik, esik = sayi(sonuc.get("uzaklik")), sayi(sonuc.get("esik"))
                    if uzaklik is not None and esik is not None:
                        st.caption(f"Uzaklık {ortak.tr(uzaklik, 2)} (eşik {ortak.tr(esik, 2)})")
                st.caption(s["dosya"] + (", incelendi" if s.get("inceleme") == "evet" else ""))
                if st.button("Düzenle", key=f"web_duzenle_{s['dosya']}", icon=":material/edit:", width="stretch"):
                    duzenle(s["dosya"])

ortak.sonraki_bolum("sayfalar/fayda.py", "6. Ne işe yarar, neye dönüşebilir?")
