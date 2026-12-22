"""Baskı izleme: bir baskının karelerini sırayla oynatır; tek kare kararı ile pencere kararını yan yana gösterir.

Hazır test baskılarında diskteki DINOv2 özellikleri (`ciktilar/ozellikler/dinov2_obje.npz`) ve
`fdm.tahmin.ozellikten` kullanılır (SAM + DINOv2 yeniden çalışmaz); yüklenen karelerde gerçek tahmin
yolu çalışır. Pencere mantığı ve uyarı kuralı `fdm.tahmin.Izleyici`dir.
"""
import altair as alt
import pandas as pd
import streamlit as st

import model
import ortak
import stil
from ortak import tr, yuzde

KARE_ARALIGI_DK = 0.5
EN_COK_YUKLEME = 80
KARAR_YOK = "Karar yok"

ortak.sayfa_basligi("Baskı izleme", "Kamera yaklaşık 30 saniyede bir kare verir. Tek kareye güvenmek yerine son karelerin "
                                    "olasılıkları ortalanır; aynı kusur art arda kesinleşince uyarı verilir.")

if model.eksik_kutusu():
    st.stop()


def _kayit(sonuc, ad, gercek=None):
    """Izleyici.ekle çıktısını çizim için düz sözlüğe çevirir."""
    tek = sonuc["tek"]
    return {"kare": sonuc["kare"], "ad": ad, "gercek": gercek,
            "tek_sinif": tek.sinif, "tek_guven": tek.guven, "tek_karar": tek.karar, "tek_adaylar": list(tek.adaylar),
            "tek_olasilik": dict(tek.olasilik), "ood_uzaklik": tek.ood_uzaklik, "ood_esik": tek.ood_esik,
            "pencere_olasilik": dict(sonuc["pencere_olasilik"]), "pencere_sinif": sonuc["pencere_sinif"],
            "pencere_guven": sonuc["pencere_guven"], "pencere_karar": sonuc["pencere_karar"],
            "pencere_kare": sonuc.get("pencere_kare"), "uyari": sonuc["uyari"]}


@st.cache_data(show_spinner=False)
def test_baskisi(oturum, model_adi, pencere, esik, ardisik, ood):
    """Bir test baskısının tüm kareleri için izleme kayıtları (önbellekteki özelliklerden) ve kare yolları."""
    tahmin = model.modul()
    kareler = model.test_kareleri()
    kareler = kareler[kareler["oturum"] == oturum]
    konum, x = model.onbellek_ozellikleri()
    izleyici = tahmin.Izleyici(model_adi, pencere=pencere, esik=esik, ardisik=ardisik, ood=ood)
    kayitlar, yollar = [], []
    for satir in kareler.itertuples():
        if satir.goreli not in konum:
            continue
        tek = tahmin.ozellikten(x[konum[satir.goreli]], izleyici.paket, esik, ood)
        an = satir.zaman.strftime("%H:%M:%S") if pd.notna(satir.zaman) else satir.goreli
        kayitlar.append(_kayit(izleyici.ekle(tek), an, satir.sinif))
        yollar.append(satir.yol)
    return kayitlar, yollar


def yuklenen_baski(dosyalar, model_adi, pencere, esik, ardisik, ood):
    """Yüklenen kareler (ada göre sıralı) için gerçek tahmin yolu; (kayıtlar, görüntüler)."""
    tahmin = model.modul()
    izleyici = tahmin.Izleyici(model_adi, pencere=pencere, esik=esik, ardisik=ardisik, ood=ood)
    kayitlar, goruntuler = [], []
    ilerleme = st.progress(0.0, text="Kareler işleniyor (ilk kullanımda model yüklenir)…")
    for sira, dosya in enumerate(dosyalar, start=1):
        baytlar = dosya.getvalue()
        goruntu = model.goruntu_ac(baytlar)
        tek = model.tahmin_et(goruntu, model.bayt_ozeti(baytlar), izleyici.paket, esik, ood)
        kayitlar.append(_kayit(izleyici.ekle(tek), dosya.name))
        goruntuler.append((tahmin.kutu_ciz(goruntu, tek.kutu, 900), tek.kirpma))
        ilerleme.progress(sira / len(dosyalar), text=f"Kare {sira} / {len(dosyalar)}")
    ilerleme.empty()
    return kayitlar, goruntuler


def karar_serisi(kayitlar, siniflar):
    """Zaman grafiği için uzun çerçeveler: pencere olasılıkları ve iki karar şeridi."""
    olasilik, serit = [], []
    for k in kayitlar:
        dakika = (k["kare"] - 1) * KARE_ARALIGI_DK
        for sinif in siniflar:
            olasilik.append({"kare": k["kare"], "dk": dakika, "Sınıf": ortak.sinif_adi(sinif),
                             "Olasılık": k["pencere_olasilik"].get(sinif, 0.0)})
        for satir, sinif, karar, guven in (("Tek kare", k["tek_sinif"], k["tek_karar"], k["tek_guven"]),
                                           ("Pencere", k["pencere_sinif"], k["pencere_karar"], k["pencere_guven"])):
            kesin = karar == "kesin" and sinif
            serit.append({"kare": k["kare"], "Karar türü": satir, "Karar": ortak.sinif_adi(sinif) if kesin else KARAR_YOK,
                          "Durum": stil.KARAR.get(karar, stil.KARAR["emin_degil"])["ad"], "Güven": yuzde(guven, 0),
                          "En olası": ortak.sinif_adi(sinif) if sinif else "–"})
    return pd.DataFrame(olasilik), pd.DataFrame(serit)


def zaman_grafigi(kayitlar, siniflar, esik, konum):
    olasilik, serit = karar_serisi(kayitlar, siniflar)
    adlar = [ortak.sinif_adi(s) for s in siniflar]
    renkler = [ortak.sinif_rengi(s) for s in siniflar]
    n = len(kayitlar)
    x_olcegi = alt.Scale(domain=[0.5, n + 0.5], nice=False)
    x = alt.X("kare:Q", scale=x_olcegi, title=None, axis=alt.Axis(tickMinStep=1, format="d"))
    imlec = alt.Chart(pd.DataFrame({"kare": [konum]})).mark_rule(color=stil.MUREKKEP, strokeWidth=2).encode(x=alt.X("kare:Q", scale=x_olcegi))
    cizgiler = alt.Chart(olasilik).mark_line(strokeWidth=2.5).encode(
        x=x, y=alt.Y("Olasılık:Q", scale=alt.Scale(domain=[0, 1]), axis=alt.Axis(format="%", minExtent=64, maxExtent=64), title="Pencere olasılığı"),
        color=alt.Color("Sınıf:N", scale=alt.Scale(domain=adlar, range=renkler), title=None, legend=alt.Legend(symbolType="stroke", columns=6)),
        tooltip=["Sınıf", alt.Tooltip("kare:Q", title="Kare"), alt.Tooltip("Olasılık:Q", format=".0%")])
    esik_cizgisi = alt.Chart(pd.DataFrame({"y": [esik]})).mark_rule(strokeDash=[5, 4], color=stil.IKINCIL).encode(y="y:Q")
    katmanlar = [esik_cizgisi, cizgiler, imlec]
    uyarilar = pd.DataFrame([{"kare": k["kare"], "y": 1.0, "Uyarı": ortak.sinif_adi(k["uyari"])} for k in kayitlar if k["uyari"]])
    if not uyarilar.empty:
        katmanlar.append(alt.Chart(uyarilar).mark_rule(color=stil.YANLIS, strokeWidth=1.5, strokeDash=[2, 2]).encode(
            x=alt.X("kare:Q", scale=x_olcegi)))
        katmanlar.append(alt.Chart(uyarilar).mark_point(shape="triangle-down", size=220, filled=True, color=stil.YANLIS, opacity=1)
                         .encode(x=alt.X("kare:Q", scale=x_olcegi), y="y:Q", tooltip=["Uyarı", alt.Tooltip("kare:Q", title="Kare")]))
    ust = alt.layer(*katmanlar).properties(height=230)
    serit_grafigi = alt.Chart(serit).mark_rect(stroke=stil.YUZEY, strokeWidth=1).encode(
        x=alt.X("x0:Q", scale=x_olcegi, title=None, axis=None), x2="x1:Q",
        y=alt.Y("Karar türü:N", sort=["Tek kare", "Pencere"], title=None, axis=alt.Axis(minExtent=64, maxExtent=64)),
        color=alt.Color("Karar:N", scale=alt.Scale(domain=[*adlar, KARAR_YOK], range=[*renkler, "#DDE2E8"]), title=None, legend=None),
        tooltip=["Karar türü", alt.Tooltip("kare:Q", title="Kare"), "Durum", "En olası", "Güven"],
    ).transform_calculate(x0="datum.kare - 0.5", x1="datum.kare + 0.5").properties(height=58)
    serit_imleci = alt.Chart(pd.DataFrame({"kare": [konum]})).mark_rule(color=stil.MUREKKEP, strokeWidth=2).encode(
        x=alt.X("kare:Q", scale=x_olcegi))
    st.altair_chart(stil.grafik_ayari(ust), width="stretch", theme=None)
    st.altair_chart(stil.grafik_ayari(serit_grafigi + serit_imleci), width="stretch", theme=None)
    st.caption("Üstte pencere olasılıkları ve eşik (kesik çizgi); kırmızı üçgen uyarının verildiği kare. Altta kare kare "
               "kararlar: renk sınıf, gri \"karar yok\" (emin değil ya da eğitim verisine benzemiyor).")


# --- Kaynak ve ayarlar -----------------------------------------------------------------------
kareler = model.test_kareleri()
konum_tablosu, _ = model.onbellek_ozellikleri()
kaynaklar = (["Test baskıları"] if len(kareler) and konum_tablosu else []) + ["Kare dizisi yükle"]

with st.container(border=True):
    ust = st.columns([2, 3, 1.6], gap="large", vertical_alignment="bottom")
    alt_satir = st.columns(3, gap="large")
    ust = [ust[0], ust[1], *alt_satir, ust[2]]
    kaynak = ust[0].segmented_control("Kaynak", kaynaklar, default=kaynaklar[0], required=True, key="izleme_kaynak")
    with ust[1]:
        model_adi = model.model_secimi("izleme_model")
    pencere = ust[2].slider("Pencere (kare)", 1, 20, 10, key="izleme_pencere", help="Son kaç karenin olasılıkları ortalanır (10 kare ≈ 5 dk).")
    esik = ust[3].slider("\"Emin değilim\" eşiği", 0.40, 0.95, 0.70, 0.05, key="izleme_esik")
    ardisik = ust[4].slider("Uyarı için ardışık kare", 1, 10, 3, key="izleme_ardisik",
                            help="Aynı kusur art arda bu kadar karede kesinleşince uyarı verilir.")
    ood = ust[5].toggle("Benzerlik dedektörü", value=True, key="izleme_ood",
                        help="Eğitim verisine benzemeyen kare pencereye alınmaz.")

goruntuler = None
if kaynak == "Test baskıları":
    ozet = kareler.groupby("oturum").agg(sinif=("sinif", "first"), gun=("gun", "first"), kare=("yol", "size"))
    secim = st.selectbox("Baskı", list(ozet.index), key="izleme_oturum",
                         format_func=lambda o: f"{o}: {ortak.sinif_adi(ozet.loc[o, 'sinif'])}, {ortak.gun_adi(ozet.loc[o, 'gun'])}, "
                                               f"{ozet.loc[o, 'kare']} kare",
                         help="Ana test kümesi: bu baskılar modelin eğitiminde, sentetik kaynaklarda ve dedektörde yoktur.")
    kayitlar, yollar = test_baskisi(secim, model_adi, pencere, esik, ardisik, ood)
    kimlik = ("test", secim)
else:
    dosyalar = st.file_uploader("Bir baskının kareleri (dosya adına göre sıralanır)", type=["jpg", "jpeg", "png", "webp", "bmp"],
                                accept_multiple_files=True, key="izleme_yukleme")
    if not dosyalar:
        st.info("Aynı baskının art arda çekilmiş karelerini yükleyin. Her kare gerçek tahmin yolundan geçer "
                "(nesne bulma + DINOv2); kare başına birkaç saniye sürer.", icon=":material/upload:")
        st.stop()
    dosyalar = sorted(dosyalar, key=lambda d: d.name)
    if len(dosyalar) > EN_COK_YUKLEME:
        st.warning(f"İlk {EN_COK_YUKLEME} kare işlenecek ({len(dosyalar)} kare yüklendi).")
        dosyalar = dosyalar[:EN_COK_YUKLEME]
    try:
        kayitlar, goruntuler = yuklenen_baski(dosyalar, model_adi, pencere, esik, ardisik, ood)
    except Exception as hata:
        st.error(f"Kareler işlenemedi: {type(hata).__name__}: {hata}", icon=":material/error:")
        st.stop()
    yollar = None
    kimlik = ("yukleme", tuple(d.name for d in dosyalar))

if not kayitlar:
    st.warning("Bu baskının kareleri için önbellekte özellik bulunamadı (`python calistir.py --asama 8`).")
    st.stop()

# Baskı değişince başa dön.
if st.session_state.get("izleme_kimlik") != kimlik:
    st.session_state["izleme_kimlik"] = kimlik
    st.session_state["izleme_kare"] = 1
    st.session_state["izleme_oynat"] = False
toplam = len(kayitlar)
siniflar = model.model_siniflari(model_adi)


def git(adim=None, hedef=None):
    simdiki = st.session_state.get("izleme_kare", 1)
    st.session_state["izleme_kare"] = max(1, min(toplam, hedef if hedef is not None else simdiki + adim))


def oynat_degistir():
    st.session_state["izleme_oynat"] = not st.session_state.get("izleme_oynat", False)
    if st.session_state["izleme_oynat"] and st.session_state.get("izleme_kare", 1) >= toplam:
        st.session_state["izleme_kare"] = 1


oynuyor = bool(st.session_state.get("izleme_oynat", False))
hiz = st.session_state.get("izleme_hiz", 0.6)


@st.fragment(run_every=hiz if oynuyor else None)
def oynatici():
    if st.session_state.get("izleme_oynat") and st.session_state.get("_izleme_tik"):
        if st.session_state.get("izleme_kare", 1) >= toplam:
            st.session_state["izleme_oynat"] = False
            st.session_state["_izleme_tik"] = False
            st.rerun()
        git(adim=1)
    st.session_state["_izleme_tik"] = bool(st.session_state.get("izleme_oynat"))
    st.session_state["izleme_kare"] = max(1, min(toplam, st.session_state.get("izleme_kare", 1)))

    dugmeler = st.columns([0.6, 0.6, 1.1, 0.6, 0.6, 5, 1.4], vertical_alignment="center")
    dugmeler[0].button("", icon=":material/first_page:", on_click=git, kwargs={"hedef": 1}, help="Başa dön", width="stretch", key="iz_bas")
    dugmeler[1].button("", icon=":material/chevron_left:", on_click=git, kwargs={"adim": -1}, help="Önceki kare", width="stretch", key="iz_geri")
    if dugmeler[2].button("Duraklat" if st.session_state.get("izleme_oynat") else "Oynat", type="primary", width="stretch", key="iz_oynat",
                          icon=":material/pause:" if st.session_state.get("izleme_oynat") else ":material/play_arrow:"):
        oynat_degistir()
        st.session_state["_izleme_tik"] = False
        st.rerun()
    dugmeler[3].button("", icon=":material/chevron_right:", on_click=git, kwargs={"adim": 1}, help="Sonraki kare", width="stretch", key="iz_ileri")
    dugmeler[4].button("", icon=":material/last_page:", on_click=git, kwargs={"hedef": toplam}, help="Sona git", width="stretch", key="iz_son")
    if toplam > 1:
        dugmeler[5].slider("Kare", 1, toplam, key="izleme_kare", label_visibility="collapsed")
    dugmeler[6].selectbox("Hız", [1.2, 0.6, 0.3], index=1, key="izleme_hiz", label_visibility="collapsed",
                          format_func=lambda s: {1.2: "Yavaş", 0.6: "Normal", 0.3: "Hızlı"}[s])
    if st.session_state.get("izleme_oynat") and st.session_state["izleme_hiz"] != hiz:
        st.rerun()  # yeni hız, parçanın yenilenme aralığına ancak tam çizimde yansır

    konum = st.session_state["izleme_kare"]
    k = kayitlar[konum - 1]
    verilen = [(x["kare"], x["uyari"]) for x in kayitlar[:konum] if x["uyari"]]

    sol, sag = st.columns([1.25, 2], gap="large")
    with sol:
        if yollar is not None:
            foto, kirpma = st.columns([1.5, 1])
            foto.image(ortak.kucuk_resim(yollar[konum - 1], 640), width="stretch", caption="Kameradan gelen kare")
            kirpma_yolu = model.kirpma_onbellegi(yollar[konum - 1])
            if kirpma_yolu:
                kirpma.image(str(kirpma_yolu), width="stretch", caption="Modele giren kırpma")
        else:
            foto, kirpma = st.columns([1.5, 1])
            foto.image(goruntuler[konum - 1][0], width="stretch", caption="Yüklenen kare ve bulunan nesne")
            if goruntuler[konum - 1][1] is not None:
                kirpma.image(goruntuler[konum - 1][1], width="stretch", caption="Modele giren kırpma")
        dakika = (konum - 1) * KARE_ARALIGI_DK
        bilgi = f"Kare **{konum} / {toplam}** ({tr(dakika, 1)}. dakika, {k['ad']})"
        if k["gercek"]:
            bilgi += f". Gerçek sınıf: **{ortak.sinif_adi(k['gercek'], iki_dil=True)}**"
        st.markdown(bilgi)
        if verilen:
            kare_no, sinif = verilen[-1]
            st.error(f"**Uyarı: {ortak.sinif_adi(sinif)}** — {kare_no}. karede verildi "
                     f"({tr((kare_no - 1) * KARE_ARALIGI_DK, 1)}. dakika).", icon=":material/notifications_active:")
        else:
            st.success("Bu ana kadar uyarı verilmedi.", icon=":material/notifications_off:")
    with sag:
        tek, pen = st.columns(2, gap="medium")
        ortak.karar_karti(k["tek_karar"], k["tek_sinif"], k["tek_guven"], k["tek_adaylar"], baslik="Yalnızca bu kare", kucuk=True, hedef=tek)
        adaylar = sorted(k["pencere_olasilik"].items(), key=lambda cift: -cift[1])[:2]
        ortak.karar_karti(k["pencere_karar"], k["pencere_sinif"], k["pencere_guven"], adaylar,
                          baslik=f"Son {k['pencere_kare'] or min(konum, pencere)} karenin ortalaması", kucuk=True, hedef=pen)
        zaman_grafigi(kayitlar, siniflar, esik, konum)


oynatici()

# --- Baskı özeti -----------------------------------------------------------------------------
with st.expander("Bu baskının özeti"):
    gercek = kayitlar[0]["gercek"]
    kesin = [k for k in kayitlar if k["pencere_karar"] == "kesin"]
    tek_kesin = [k for k in kayitlar if k["tek_karar"] == "kesin"]
    degisim = lambda alan_s, alan_k: sum(1 for a, b in zip(kayitlar, kayitlar[1:])
                                         if (a[alan_s] if a[alan_k] == "kesin" else None) != (b[alan_s] if b[alan_k] == "kesin" else None))
    kartlar = st.columns(4)
    ortak.metrik_karti("Pencere kararı kesin olan kare", yuzde(len(kesin) / toplam, 0),
                       (f"bunların {yuzde(sum(k['pencere_sinif'] == gercek for k in kesin) / len(kesin), 0)} kadarı doğru"
                        if gercek and kesin else ""), hedef=kartlar[0])
    ortak.metrik_karti("Tek kare kararı kesin olan kare", yuzde(len(tek_kesin) / toplam, 0),
                       (f"bunların {yuzde(sum(k['tek_sinif'] == gercek for k in tek_kesin) / len(tek_kesin), 0)} kadarı doğru"
                        if gercek and tek_kesin else ""), hedef=kartlar[1])
    ortak.metrik_karti("Karar değişimi (tek kare → pencere)", f"{degisim('tek_sinif', 'tek_karar')} → {degisim('pencere_sinif', 'pencere_karar')}",
                       "ardışık karelerde karar kaç kez değişti", hedef=kartlar[2])
    uyarilar = [(k["kare"], k["uyari"]) for k in kayitlar if k["uyari"]]
    ortak.metrik_karti("Uyarı", ", ".join(f"{ortak.sinif_adi(s)} ({n}. kare)" for n, s in uyarilar) if uyarilar else "yok",
                       hedef=kartlar[3])
    if kaynak == "Test baskıları":
        ortak.not_kutusu("Bu sayfadaki model ana test kümesini görmeden eğitildi; raporun başlık metriği ise daha zor olan gün "
                         "bazlı değerlendirmedir (Tüm aşamalar, A14).")
