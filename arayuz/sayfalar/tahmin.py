"""Tahmin: tek görüntü. Fotoğraf -> nesne kutusu -> kırpma -> DINOv2 -> karar (kesin / emin değil / benzemiyor)."""
from pathlib import Path

import streamlit as st

import model
import ortak
import stil
from ortak import tr, yuzde

SINIF_BASINA = 3

ortak.sayfa_basligi("Tahmin", "Tek bir fotoğrafta sistemin gördüğü her şey: bulduğu nesne, modele giren kırpma, olasılıklar "
                              "ve kararı. Model emin değilse ya da görüntü eğitim verisine benzemiyorsa karar vermez.")

if model.eksik_kutusu():
    st.stop()


@st.cache_data(show_spinner=False)
def test_ornekleri():
    """Ana test kümesinden sınıf başına birkaç kare: {sınıf: [yol, …]} (farklı baskılardan, zamana yayılmış)."""
    kareler = model.test_kareleri()
    secim = {}
    for sinif in ortak.SINIFLAR:
        alt_kume = kareler[kareler["sinif"] == sinif]
        if alt_kume.empty:
            continue
        konumlar = [round(i * (len(alt_kume) - 1) / max(1, SINIF_BASINA - 1)) for i in range(SINIF_BASINA)]
        secim[sinif] = list(dict.fromkeys(alt_kume.iloc[konumlar]["yol"]))
    return secim


@st.cache_data(show_spinner=False)
def dis_ornekler():
    """Depo kökündeki ornek_gorseller/ klasöründen açılabilen görseller."""
    from PIL import Image

    yollar = []
    if ortak.ORNEK_GORSEL.is_dir():
        for yol in sorted(ortak.ORNEK_GORSEL.iterdir()):
            try:
                with Image.open(yol) as goruntu:
                    goruntu.verify()
                yollar.append(str(yol))
            except Exception:  # PIL'in açamadığı biçim (ör. AVIF eklentisi yoksa)
                continue
    return yollar


def sec(tur, deger, ad, gercek=None):
    st.session_state["tahmin_secim"] = {"tur": tur, "deger": deger, "ad": ad, "gercek": gercek}


def kucuk_resim_izgarasi(yollar, sutun_sayisi, gercek=None, on_ek=""):
    for sutun, yol in zip(st.columns(sutun_sayisi), yollar):
        sutun.image(ortak.kucuk_resim(yol, 300), width="stretch")
        sutun.button("Dene", key=f"sec_{on_ek}_{Path(yol).name}", width="stretch",
                     on_click=sec, args=("dosya", yol, Path(yol).name, gercek))


# --- Ayarlar ---------------------------------------------------------------------------------
with st.container(border=True):
    sol, orta, sag = st.columns([3, 1.7, 1.2], gap="medium", vertical_alignment="center")
    with sol:
        model_adi = model.model_secimi("tahmin_model")
    esik = orta.slider("\"Emin değilim\" eşiği", 0.40, 0.95, 0.70, 0.05, key="tahmin_esik",
                       help="En yüksek olasılık bu değerin altındaysa karar verilmez. Deneylerde 0,70 olarak sabitlendi.")
    ood = sag.toggle("Dedektör", value=True, key="tahmin_ood",
                     help="Görüntü eğitim karelerine benzemiyorsa (kosinüs kNN uzaklığı eşiğin üstünde) karar verilmez.")

sol, sag = st.columns([1.05, 2], gap="large")

# --- Görüntü seçimi --------------------------------------------------------------------------
with sol:
    st.markdown("#### Görüntü")
    sekme_test, sekme_dis, sekme_yukle = st.tabs(["Test baskılarından", "Başka yazıcılardan", "Fotoğraf yükle"])
    with sekme_test:
        ornekler = test_ornekleri()
        if not ornekler:
            st.caption("Ana veri klasörü ya da bölme dosyası bulunamadı.")
        else:
            st.caption("Eğitimde olmayan baskılardan kareler. Çekim günleri eğitimde de var; yeni bir günde başarı daha düşüktür.")
            for sinif, yollar in ornekler.items():
                ortak.sinif_rozetleri([sinif])
                kucuk_resim_izgarasi(yollar, SINIF_BASINA, gercek=sinif, on_ek=sinif)
    with sekme_dis:
        yollar = dis_ornekler()
        if not yollar:
            st.caption("`ornek_gorseller/` klasöründe açılabilen görsel yok.")
        else:
            st.caption("İnternetten alınmış, farklı yazıcı ve kameradan fotoğraflar: dedektörün sınandığı durum.")
            kucuk_resim_izgarasi(yollar, max(2, min(3, len(yollar))), on_ek="dis")
    with sekme_yukle:
        yuklenen = st.file_uploader("Fotoğraf", type=["jpg", "jpeg", "png", "webp", "bmp"], key="tahmin_yukleme",
                                    label_visibility="collapsed")
        if yuklenen is not None:
            baytlar = yuklenen.getvalue()
            if st.session_state.get("tahmin_yuklenen_ozet") != model.bayt_ozeti(baytlar):
                st.session_state["tahmin_yuklenen_ozet"] = model.bayt_ozeti(baytlar)
                sec("yukleme", baytlar, yuklenen.name)
        st.caption("Sistem yandan, sabit kamerayla çekilmiş baskı fotoğraflarıyla eğitildi; en iyi sonucu benzer kadrajda verir.")

# --- Sonuç -----------------------------------------------------------------------------------
with sag:
    secim = st.session_state.get("tahmin_secim")
    if secim is None:
        st.markdown("#### Sonuç")
        st.info("Soldan bir kare seçin ya da fotoğraf yükleyin. Model ilk tahminde yüklenir (yaklaşık yarım dakika); "
                "sonraki tahminler birkaç saniye sürer.", icon=":material/arrow_back:")
        st.stop()
    try:
        goruntu = model.goruntu_ac(secim["deger"])
    except Exception as hata:
        st.error(f"Görüntü açılamadı: {hata}", icon=":material/broken_image:")
        st.stop()
    ozet = model.bayt_ozeti(secim["deger"] if secim["tur"] == "yukleme" else str(secim["deger"]).encode())
    try:
        with st.spinner("Nesne bulunuyor ve özellik çıkarılıyor (ilk kullanımda model yüklenir)…"):
            sonuc = model.tahmin_et(goruntu, ozet, model_adi, esik, ood)
    except Exception as hata:
        st.error(f"Tahmin yapılamadı: {type(hata).__name__}: {hata}", icon=":material/error:")
        st.stop()

    ust_sol, ust_sag = st.columns([1.9, 1], gap="medium")
    with ust_sol:
        st.markdown("#### Fotoğraf ve bulunan nesne")
        st.image(model.modul().kutu_ciz(goruntu, sonuc.kutu, 1200), width="stretch",
                 caption=f"{secim['ad']} ({goruntu.width}×{goruntu.height}). Kırmızı kutu: nesne maskesinin sınırı.")
    with ust_sag:
        st.markdown("#### Modele giren kırpma")
        if sonuc.kirpma is not None:
            st.image(sonuc.kirpma, width="stretch", caption="Kutu tam çözünürlükte kesilir, 336×336 olarak DINOv2'ye girer.")

    st.markdown("#### Karar")
    ortak.karar_karti(sonuc.karar, sonuc.sinif, sonuc.guven, sonuc.adaylar)
    if secim.get("gercek"):
        dogru = sonuc.sinif == secim["gercek"]
        durum = "en olası sınıf doğru" if dogru else f"en olası sınıf yanlış ({ortak.sinif_adi(sonuc.sinif)})"
        st.caption(f"Gerçek sınıf: **{ortak.sinif_adi(secim['gercek'], iki_dil=True)}**; {durum}.")

    alt_sol, alt_sag = st.columns([1.5, 1], gap="large")
    with alt_sol:
        st.markdown("**Olasılıklar**")
        model.olasilik_grafigi(sonuc.olasilik, esik)
        st.caption(f"Kesik çizgi \"emin değilim\" eşiği ({tr(esik, 2)}).")
    with alt_sag:
        st.markdown("**Eğitim verisine benzerlik**")
        if sonuc.ood_uzaklik == sonuc.ood_uzaklik:  # nan değil
            ortak.olcek_gostergesi(sonuc.ood_uzaklik, sonuc.ood_esik, max(0.8, sonuc.ood_uzaklik * 1.15))
            fazla = sonuc.ood_uzaklik > sonuc.ood_esik
            st.markdown(f"Uzaklık **{tr(sonuc.ood_uzaklik)}**, eşik {tr(sonuc.ood_esik)}: "
                        + ("eğitim karelerine **benzemiyor**." if fazla else "eğitim karelerine benziyor."))
            if fazla and not ood:
                st.caption("Dedektör kapalı olduğu için karar yine de gösteriliyor.")
            st.caption("En yakın 10 eğitim karesine ortalama kosinüs uzaklığı (DINOv2 özellik uzayı).")
        else:
            st.caption("Bu modelde dedektör yok.")
    if model_adi != "ana":
        ortak.not_kutusu("Deneysel model: \"Kusursuz\" kareleri başka bir kameradan geldiği için bu sınıf kamerayı da "
                         "öğrenmiş olabilir (bkz. 5. İndirdiğimiz verilerle test).")
