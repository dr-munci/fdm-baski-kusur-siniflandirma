"""Tahmin modeli için arayüz sarmalayıcıları (fdm.tahmin).

Ağır işler ilk kullanımda yapılır ve önbelleklenir:
    hazirla()  SAM + DINOv2 (kare başına pahalı kısım) görüntü özetine göre saklanır; eşik, model ve
               dedektör anahtarı değişince yalnızca `tahmin.ozellikten` yeniden çalışır.
    test_kareleri() / onbellek_ozellikleri()  ana test kümesinin kareleri ve diskteki DINOv2 özellikleri
               (ciktilar/ozellikler/dinov2_obje.npz); hiçbir şey yeniden hesaplanmaz.
"""
import hashlib
import io
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

import ortak
from fdm import ayarlar, veri


def modul():
    """fdm.tahmin modülü; henüz yoksa None."""
    try:
        from fdm import tahmin
    except ImportError:
        return None
    return tahmin


def modeller():
    """[{"ad", "baslik", "deneysel", "hazir"}] (modül yoksa boş liste)."""
    tahmin = modul()
    return tahmin.modeller() if tahmin else []


def hazir_modeller():
    return [m for m in modeller() if m["hazir"]]


def eksik_kutusu():
    """Model yoksa bilgi kutusu basar ve True döner."""
    if hazir_modeller():
        return False
    st.info("**Tahmin modeli henüz hazır değil** — son model aşaması çalıştırılınca bu sayfa açılır "
            "(`python calistir.py --asama 16`).", icon=":material/hourglass_empty:")
    return True


def model_secimi(anahtar):
    """Model seçimi (ana / deneysel Kusursuz); seçilen modelin adını döndürür."""
    secenekler = hazir_modeller()
    adlar = [m["ad"] for m in secenekler]
    etiket = {"ana": "Ana model (5 sınıf)", "kusursuz": "Kusursuz dahil (6, deneysel)"}
    return st.segmented_control("Model", adlar, default=adlar[0], required=True, key=anahtar,
                                format_func=lambda ad: etiket.get(ad, ad),
                                help="Deneysel model, başka bir kameradan (nimbus200) alınan kusursuz karelerle eğitildi.")


def model_siniflari(ad):
    """Modelin sınıf adları (sütun sırasıyla)."""
    return list(modul().yukle(ad)["siniflar"])


def bayt_ozeti(veri_baytlari):
    return hashlib.md5(veri_baytlari).hexdigest()


def goruntu_ac(kaynak):
    """Dosya yolu ya da bayt dizisinden RGB PIL görüntü (EXIF yönü düzeltilmiş)."""
    from PIL import Image, ImageOps

    goruntu = Image.open(io.BytesIO(kaynak) if isinstance(kaynak, (bytes, bytearray)) else kaynak)
    return ImageOps.exif_transpose(goruntu).convert("RGB")


@st.cache_resource(show_spinner=False, max_entries=128)
def _hazirla(ozet, _goruntu):
    return modul().hazirla(_goruntu)


def hazirla(goruntu, ozet):
    """(kutu, kırpma, özellik): nesne kutusu, modele giren kırpma ve DINOv2 özelliği. `ozet` önbellek anahtarıdır."""
    return _hazirla(ozet, goruntu)


def tahmin_et(goruntu, ozet, model="ana", esik=0.70, ood=True):
    """fdm.tahmin.tahmin ile aynı sonuç; pahalı kısım (hazirla) önbellekten gelir."""
    kutu, kirpma, ozellik = hazirla(goruntu, ozet)
    return modul().ozellikten(ozellik, model, esik, ood, kutu=kutu, kirpma=kirpma)


# --- Ana test kümesi (modelin hiç görmediği baskılar) ----------------------------------------

@st.cache_data(show_spinner=False)
def test_kareleri():
    """Ana test kümesinin kareleri, oturum ve zaman sırasıyla (`_aug` kopyaları hariç).

    DataFrame: yol, goreli, sinif, oturum, gun, zaman. Bölme, denetim dosyası ya da veri seti yoksa boş çerçeve."""
    bolme_yolu = ayarlar.BOLME / "bolme_oturum.json"
    sutunlar = ["yol", "goreli", "sinif", "oturum", "gun", "zaman"]
    if not (bolme_yolu.exists() and veri.DENETIM_YOLU.exists() and ayarlar.VERI_KLASORU.is_dir()):
        return pd.DataFrame(columns=sutunlar)
    test_oturumlari = set(veri.json_oku(bolme_yolu)["parcalar"]["test"])
    satirlar = [{"yol": o.yol, "goreli": veri.goreli(o.yol), "sinif": o.sinif, "oturum": o.oturum, "gun": o.gun, "zaman": o.zaman}
                for o in veri.ornekler() if o.oturum in test_oturumlari and "_aug" not in Path(o.yol).name]
    cerceve = pd.DataFrame(satirlar, columns=sutunlar)
    return cerceve.sort_values(["oturum", "zaman", "goreli"], na_position="last").reset_index(drop=True)


@st.cache_resource(show_spinner=False)
def onbellek_ozellikleri():
    """Diskteki nesne kırpma özellikleri: ({göreli yol: satır}, X). Dosya yoksa ({}, None)."""
    from fdm import ana_model

    dosya = ayarlar.OZELLIK / f"{ana_model.OZELLIK_ETIKETI}.npz"
    if not dosya.exists():
        return {}, None
    kayit = np.load(dosya, allow_pickle=True)
    konum = {f"{Path(str(yol)).parent.name}/{Path(str(yol)).name}": sira for sira, yol in enumerate(kayit["yollar"])}
    return konum, kayit["ozellikler"]


def kirpma_onbellegi(yol):
    """Bir veri seti karesinin diskteki nesne kırpması (yol) ya da None."""
    from fdm import nesne

    hedef = nesne.kirpma_yolu(yol)
    return hedef if hedef.exists() else None


def olasilik_grafigi(olasilik, esik, yukseklik=None):
    """Sınıf olasılıkları: yatay çubuk, sınıf renkleri, eşik çizgisi."""
    import altair as alt

    import stil

    cerceve = pd.DataFrame([{"Sınıf": ortak.sinif_adi(s), "Olasılık": p, "metin": ortak.yuzde(p, 1), "sinif": s}
                            for s, p in olasilik.items()])
    adlar = list(cerceve["Sınıf"])
    renk = alt.Color("Sınıf:N", scale=alt.Scale(domain=adlar, range=[ortak.sinif_rengi(s) for s in olasilik]), legend=None)
    y = alt.Y("Sınıf:N", sort=adlar, title=None)
    cubuk = alt.Chart(cerceve).mark_bar(size=20, cornerRadiusEnd=2).encode(
        y=y, x=alt.X("Olasılık:Q", scale=alt.Scale(domain=[0, 1]), axis=alt.Axis(format="%"), title=None), color=renk,
        tooltip=["Sınıf", alt.Tooltip("metin:N", title="Olasılık")])
    yazi = alt.Chart(cerceve).mark_text(align="left", dx=6, color=stil.MUREKKEP).encode(y=y, x="Olasılık:Q", text="metin:N")
    kural = alt.Chart(pd.DataFrame({"x": [esik]})).mark_rule(strokeDash=[4, 4], color=stil.MUREKKEP).encode(x="x:Q")
    ortak.grafik(cubuk + yazi + kural, yukseklik or 40 + 32 * len(cerceve))
