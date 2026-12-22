"""Aşama görünümleri ve adım adım gezgin ("İlk testler", "Sorunları çözmek", "Tüm aşamalar" sayfaları).

Her aşama için gerekçe (`hikaye.py`), ham sayılardan (`sonuc`) üretilen etkileşimli tablo/grafikler, şekiller ve varsa
yorum. Ham sayıların biçimi bilinmeyen aşamalarda (ya da beklenen anahtar yoksa) aşamanın hazır
Markdown tablolarına (`rapor`) düşülür.
"""
import html
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

import dis_gorunum
import hikaye
import ortak
import stil
from ortak import SINIFLAR, fark_grafigi, ozet_karsilastirma, tr, yuzde

SEKIL_ADI = {
    "a01_ornek_kareler.png": "Her sınıftan bir örnek kare",
    "a01_gun_sinif.png": "Gün × sınıf dağılımı",
    "a02_komsu_kareler.png": "Rastgele bölmede iki kümeye düşen komşu kareler",
    "a03_karisiklik.png": "Oturum bölmesi test kümesinde karışıklık matrisleri",
    "a03_egitim_egrileri.png": "Eğitim ve doğrulama eğrileri",
    "a05_gradcam.png": "Tam kare EfficientNet-B0: Grad-CAM örnekleri",
    "a06_onisleme_ornekleri.png": "Aynı karenin dört ön işlemesi",
    "a06_gradcam.png": "Ön işlemeye göre Grad-CAM",
    "a09_sentetik_ornek.png": "Kaynak nesne kırpması ve sentetik katman kayması",
    "a09_karisiklik.png": "Ana ayarın gün bazlı karışıklık matrisi",
    "a11_kapsama.png": "Kapsama – doğruluk eğrisi",
    "a14_ornek_baski.png": "Bir baskının olasılık eğrisi: tek kare ve 10 kare penceresi",
}
MODEL_ADI = {"basit_cnn": "Basit CNN", "mobilenet_v2": "MobileNetV2", "efficientnet_b0": "EfficientNet-B0",
             "resnet50": "ResNet50", "convnext_tiny": "ConvNeXt-Tiny"}
ONISLEME_ADI = {"tam_224": "Tam kare (224×224)", "tam_384": "Tam kare (384×384)", "bant_224x560": "Parça bandı (224×560)",
                "bant_kafa_224x560": "Parça bandı + kafa maskesi", "bant_nesne_224x560": "Parça bandı + nesne maskesi"}
DUZEY_ROZETI = {"Rastgele kare bölmesi": "red", "Oturum bazlı": "gray", "Gün bazlı": "blue"}
RASTGELE, OTURUM_TEST, OTURUM_CD = "Rastgele bölme, test", "Oturum bölmesi, test", "Oturum bazlı ÇD (ort ± std)"
BOLME_RENGI = {RASTGELE: stil.YANLIS, OTURUM_TEST: stil.SOLUK, OTURUM_CD: stil.BIRINCIL}


def model_adi(anahtar):
    return MODEL_ADI.get(anahtar, anahtar)


def _gosterilen_sekiller():
    return st.session_state.setdefault("_deney_sekilleri", set())


def sekil(dosya):
    """Şekli başlığıyla basar ve "gösterildi" olarak işaretler (aşama sonunda yinelenmesin)."""
    if ortak.sekil_goster(dosya, SEKIL_ADI.get(dosya)):
        _gosterilen_sekiller().add(dosya)


def rapor_dokumu(kayit, atla=()):
    """Aşamanın `rapor` sözlüğündeki tüm Markdown tabloları ve metinleri (bilinmeyen biçimler için genel yol)."""
    parcalar = [(anahtar, deger) for anahtar, deger in kayit.get("rapor", {}).items()
                if isinstance(deger, str) and anahtar not in atla and ("|" in deger or len(deger) > 80)]
    for anahtar, deger in parcalar:
        st.markdown(deger)
    return bool(parcalar)


# --- Aşama işleyicileri ----------------------------------------------------------------------

def a01(kayit):
    st.page_link("sayfalar/veri_seti.py", label="Bu aşamanın etkileşimli hâli: Veri seti sayfası", icon=":material/photo_library:")
    rapor_dokumu(kayit, atla=("rastgele_bolme_tablosu", "oturum_katlama_tablosu"))


def _komsu_ciftler(kayit):
    """Rastgele bölmede iki kümeye düşen neredeyse aynı kareler, yan yana (veri klasörü yoksa hazır şekil)."""
    cizilen = 0
    for cift in kayit["sonuc"].get("secilen_ciftler", []):
        test_yolu, egitim_yolu = (ortak.veri.tam_yol(cift[k]) for k in ("test", "egitim"))
        if not (Path(test_yolu).exists() and Path(egitim_yolu).exists()):
            continue
        if not cizilen:
            st.markdown("**Rastgele bölmede iki kümeye düşen komşu kareler**")
        cizilen += 1
        with st.container(border=True):
            bilgi, sol, sag = st.columns([1.1, 2, 2], vertical_alignment="center")
            with bilgi:
                ortak.sinif_rozetleri([cift["sinif"]])
                st.markdown(f"**{cift['oturum']}**")
                st.markdown(f"Aradaki süre: **{abs(cift['zaman_farki_sn']):.0f} sn**")
            sol.image(ortak.kucuk_resim(test_yolu, 520), caption="Test kümesi", width="stretch")
            sag.image(ortak.kucuk_resim(egitim_yolu, 520), caption="Eğitim kümesi", width="stretch")
    if cizilen:
        _gosterilen_sekiller().add("a02_komsu_kareler.png")
    else:
        sekil("a02_komsu_kareler.png")


def a02(kayit):
    modeller = kayit["sonuc"].get("modeller", {})
    sol, sag = st.columns([3, 2], gap="large")
    with sol:
        st.markdown("**Rastgele bölmede test skoru**")
        ortak.ga_cubuk([{"ad": model_adi(m), "deger": d["test"]["macro_f1"]} for m, d in modeller.items()], "Macro-F1 (rastgele bölme)",
                       ortak.SANS[5])
        sizinti = kayit["sonuc"].get("sizinti", {})
        kartlar = st.columns(3)
        rastgele_oturum = ortak.ham("a01", "bolme_rastgele", "test", "oturum", "toplam")
        ortak.metrik_karti("Test oturumu eğitimde", yuzde(sizinti.get("test_oturumu_egitimde_orani")),
                           f"testteki {rastgele_oturum} oturum" if rastgele_oturum else "", hedef=kartlar[0])
        ortak.metrik_karti("En yakın eğitim karesi", f"{sizinti.get('zaman_farki_medyan_sn', 0):.0f} sn", "medyan", hedef=kartlar[1])
        ortak.metrik_karti("60 sn içinde komşusu olan", yuzde(sizinti.get("zaman_farki_60sn_orani")), hedef=kartlar[2])
        ortak.not_kutusu("Bu skor genelleme ölçmez: test karesinin yarım dakika önceki ya da sonraki hâli eğitimdedir.")
    with sag:
        st.markdown("**Karışıklık matrisi**")
        secim = st.selectbox("Model", list(modeller), format_func=model_adi, index=len(modeller) - 1, key="a02_model",
                             label_visibility="collapsed")
        ortak.karisiklik(modeller[secim]["test"]["karisiklik"], yukseklik=310)
    _komsu_ciftler(kayit)


def a03(kayit):
    modeller = kayit["sonuc"].get("modeller", {})
    satirlar = []
    for anahtar, d in modeller.items():
        if d.get("rastgele_test"):
            satirlar.append({"ad": f"{model_adi(anahtar)}: rastgele", "deger": d["rastgele_test"]["macro_f1"], "renk": RASTGELE})
        if d.get("test"):
            satirlar.append({"ad": f"{model_adi(anahtar)}: oturum testi", "deger": d["test"]["macro_f1"], "renk": OTURUM_TEST})
        cd = d.get("cd") or {}
        if cd.get("macro_f1_ort") is not None:
            ort, std = cd["macro_f1_ort"], cd.get("macro_f1_std", 0)
            satirlar.append({"ad": f"{model_adi(anahtar)}: oturum ÇD", "deger": ort, "alt": ort - std, "ust": ort + std,
                             "renk": OTURUM_CD})
    ortak.ga_cubuk(satirlar, "Macro-F1", ortak.SANS[5], renk_alani="renk", renk_olcegi=stil.renk_olcegi(BOLME_RENGI))
    st.caption("Tek test kümesi az oturum içerdiği için 3 katlamalı oturum bazlı çapraz doğrulama da verilir; kıl ort ± std.")
    sol, sag = st.columns([3, 2], gap="large")
    with sol:
        st.markdown("**Sınıf bazında F1 (oturum bölmesi, test)**")
        ortak.sinif_f1_grafigi({model_adi(m): d["test"].get("sinif_f1") for m, d in modeller.items() if d.get("test")}, 290)
    with sag:
        st.markdown("**Karışıklık matrisi (oturum bölmesi, test)**")
        adlar = [m for m, d in modeller.items() if d.get("test", {}).get("karisiklik")]
        if adlar:
            secim = st.selectbox("Model", adlar, format_func=model_adi, index=len(adlar) - 1, key="a03_model",
                                 label_visibility="collapsed")
            ortak.karisiklik(modeller[secim]["test"]["karisiklik"], yukseklik=310)
    sekil("a03_egitim_egrileri.png")


def a04(kayit):
    satirlar = []
    for anahtar, d in kayit["sonuc"].get("modeller", {}).items():
        for giris, ad in (("tam_224", "224 px"), ("tam_384", "384 px")):
            cd = d.get(giris)
            if cd:
                ort, std = cd["macro_f1_ort"], cd.get("macro_f1_std", 0)
                satirlar.append({"ad": f"{model_adi(anahtar)}, {ad} ({tr(d.get('parametre_milyon'), 1)} M parametre)",
                                 "deger": ort, "alt": ort - std, "ust": ort + std, "renk": ad})
    ortak.ga_cubuk(satirlar, "Oturum bazlı ÇD macro-F1 (ort ± std)", ortak.SANS[5], renk_alani="renk",
                   renk_olcegi=alt.Scale(domain=["224 px", "384 px"], range=[stil.SOLUK, stil.BIRINCIL]))
    st.caption("Modeller parametre sayısına göre sıralıdır. Kıl: 3 katlamanın standart sapması.")
    ortak.rapor_tablolari("a04", ["tablo"])


def _gun_etkisi_grafigi(etkiler):
    """etkiler: {ad: {"gorulmus": {dogru, toplam, dogruluk}, "yeni": {...}}}"""
    satirlar = []
    for ad, etki in etkiler.items():
        for anahtar, etiket in (("gorulmus", "Görülmüş gün"), ("yeni", "Yeni gün")):
            parca = (etki or {}).get(anahtar)
            if parca and parca.get("toplam"):
                satirlar.append({"Yapılandırma": ad, "Gün": etiket, "Doğruluk": parca["dogruluk"],
                                 "metin": f"{yuzde(parca['dogruluk'])} ({parca['dogru']}/{parca['toplam']})"})
    if not satirlar:
        return
    cerceve = pd.DataFrame(satirlar)
    cizim = alt.Chart(cerceve).mark_bar(cornerRadiusEnd=2).encode(
        y=alt.Y("Yapılandırma:N", sort=list(etkiler), title=None, axis=alt.Axis(labelLimit=260, minExtent=stil.etiket_payi(etkiler, 260))),
        yOffset=alt.YOffset("Gün:N", sort=["Görülmüş gün", "Yeni gün"]),
        x=alt.X("Doğruluk:Q", scale=alt.Scale(domain=[0, 1]), axis=alt.Axis(format="%"), title="Doğruluk"),
        color=alt.Color("Gün:N", scale=alt.Scale(domain=["Görülmüş gün", "Yeni gün"], range=[stil.SOLUK, stil.BIRINCIL]), title=None),
        tooltip=["Yapılandırma", "Gün", alt.Tooltip("metin:N", title="Doğruluk")])
    ortak.grafik(cizim, 70 + 52 * len(etkiler))
    st.caption("Görülmüş gün: test karesiyle aynı sınıftan, aynı gün çekilmiş bir oturum eğitimde var. Yeni gün: yok.")


def a05(kayit):
    s = kayit["sonuc"]
    sol, sag = st.columns(2, gap="large")
    with sol:
        st.markdown("**Gün etkisi (oturum bazlı ÇD)**")
        _gun_etkisi_grafigi({model_adi(m): etki for m, etki in s.get("gun_etkisi", {}).items()})
    with sag:
        st.markdown("**Renk testi: test görüntüleri gri tonlamaya çevrilince**")
        satirlar = []
        for m, d in s.get("gri_ton", {}).items():
            for anahtar, ad in (("renkli", "Renkli"), ("gri", "Gri ton")):
                if d.get(anahtar):
                    satirlar.append({"ad": f"{model_adi(m)}: {ad.lower()}", "deger": d[anahtar]["macro_f1"], "renk": ad})
        ortak.ga_cubuk(satirlar, "Macro-F1 (oturum bölmesi, test)", ortak.SANS[5], renk_alani="renk",
                       renk_olcegi=alt.Scale(domain=["Renkli", "Gri ton"], range=[stil.BIRINCIL, stil.SOLUK]))
        dikkat = s.get("ust_bant_dikkat", {})
        if dikkat:
            st.markdown("**Grad-CAM enerjisinin üst banttaki payı** (baskı kafası bölgesi)")
            kartlar = st.columns(len(dikkat))
            for sutun, (m, d) in zip(kartlar, dikkat.items()):
                ortak.metrik_karti(model_adi(m), yuzde(d.get("ortalama")), f"bant karenin {yuzde(d.get('alan_payi'), 0)} kadarı",
                                   hedef=sutun)
    metin = kayit.get("rapor", {}).get("ust_bant_dikkat_metni")
    if metin:
        ortak.not_kutusu(metin)
    sekil("a05_gradcam.png")


def a06(kayit):
    s = kayit["sonuc"]
    onislemeler = s.get("onislemeler", {})
    sekil("a06_onisleme_ornekleri.png")
    sol, sag = st.columns(2, gap="large")
    with sol:
        st.markdown("**Oturum bazlı ÇD macro-F1**")
        satirlar = []
        for anahtar, d in onislemeler.items():
            cd = d.get("cd") or {}
            if cd.get("macro_f1_ort") is not None:
                ort, std = cd["macro_f1_ort"], cd.get("macro_f1_std", 0)
                satirlar.append({"ad": ONISLEME_ADI.get(anahtar, anahtar), "deger": ort, "alt": ort - std, "ust": ort + std})
        ortak.ga_cubuk(satirlar, "ÇD macro-F1 (ort ± std)", ortak.SANS[5])
    with sag:
        st.markdown("**Görülmüş gün ve yeni gün**")
        _gun_etkisi_grafigi({ONISLEME_ADI.get(a, a): d.get("gun_etkisi") for a, d in onislemeler.items()})
    yontem = s.get("nesne_maskesi_yontemi")
    if yontem:
        kartlar = st.columns(4)
        ortak.metrik_karti("Nesne maskesi denenen kare", ortak.tam_sayi(yontem.get("kare", 0)), hedef=kartlar[0])
        ortak.metrik_karti("Renk eşiğiyle ayrılan", ortak.tam_sayi(yontem.get("renk", 0)), "renkli filament", hedef=kartlar[1])
        ortak.metrik_karti("SAM ile ayrılan", ortak.tam_sayi(yontem.get("sam", 0)), "gri filament", hedef=kartlar[2])
        ortak.metrik_karti("Maske bulunamayan", ortak.tam_sayi(yontem.get("basarisiz", 0)), hedef=kartlar[3])
    ortak.rapor_tablolari("a06", ["yeni_gun_sinif_tablosu"], {"yeni_gun_sinif_tablosu": "Yeni günde sınıf bazında doğru tahmin"})
    sekil("a06_gradcam.png")


def a07(kayit):
    s = kayit["sonuc"]
    adlar = {anahtar: yap.get("ad", anahtar) for anahtar, yap in kayit.get("ayar", {}).get("yapilandirmalar", {}).items()}
    ozetler = {adlar.get(anahtar, anahtar): ozet for anahtar, ozet in s.get("ozet", {}).items()}
    ozet_karsilastirma(ozetler, "a07")
    kisa_ad = {a: ad.split("EfficientNet-B0, ")[-1] for a, ad in adlar.items()}
    farklar = [(f"{kisa_ad.get(anahtar, anahtar)} − {kisa_ad.get(d.get('temel'), d.get('temel'))}",
                {"5": d.get("bes_sinif"), "4": d.get("dort_sinif")}) for anahtar, d in s.get("eslestirilmis", {}).items()]
    if farklar:
        st.markdown("**Tam kareye göre eşleştirilmiş farklar**")
        fark_grafigi(farklar)
    katlamalar = ortak.ham("a01", "katlamalar_gun", varsayilan=[])
    if katlamalar:
        with st.expander("Gün bazlı katlamalar: hangi gün teste ayrıldı?"):
            ortak.tablo(pd.DataFrame([{
                "Katlama": k["katlama"], "Test günü": ortak.gun_adi(k["gun"]), "Test karesi": k["test"]["kare"]["toplam"],
                "Test oturumu": k["test"]["oturum"]["toplam"],
                "Testteki sınıflar": ", ".join(ortak.sinif_adi(x) for x in SINIFLAR if k["test"]["kare"].get(x)),
                "Eğitim karesi": k["egitim"]["kare"]["toplam"],
                "Doğrulama karesi": k["dogrulama"]["kare"]["toplam"]} for k in katlamalar]))
    tohumlar = s.get("tohum_ozetleri", {})
    if tohumlar:
        with st.expander("Tohum başına skorlar"):
            ortak.tablo(pd.DataFrame([{"Yapılandırma": adlar.get(a, a), "Tohum": tohum, "Macro-F1 (5)": tr(o.get("macro_f1")),
                                       "Macro-F1 (4)": tr(o.get("macro_f1_4")), "Doğruluk": yuzde(o.get("dogruluk"))}
                                      for a, d in tohumlar.items() for tohum, o in d.items()]))


def a08(kayit):
    s = kayit["sonuc"]
    adlar = {"tam": "DINOv2, tam kare (224×336)", "obje": "DINOv2, nesne kırpma (336×336)"}
    ozet_karsilastirma({adlar.get(a, a): o for a, o in s.get("ozet", {}).items()}, "a08")
    cift_adi = {"obje_tam": "Nesne kırpma − tam kare", "obje_esa": "Nesne kırpma − EfficientNet-B0",
                "tam_esa": "DINOv2 tam kare − EfficientNet-B0"}
    farklar = [(ad, s["eslestirilmis"][a]) for a, ad in cift_adi.items() if s.get("eslestirilmis", {}).get(a)]
    if farklar:
        st.markdown("**Eşleştirilmiş farklar**")
        fark_grafigi(farklar)
    if s.get("esa_notu"):
        ortak.not_kutusu(s["esa_notu"])


def a09(kayit):
    s = kayit["sonuc"]
    sekil("a09_sentetik_ornek.png")
    varyantlar = s.get("varyantlar", {})
    ozetler = {(v.get("ad") or anahtar).split(" (")[0]: v for anahtar, v in varyantlar.items()}
    ana_adi = (varyantlar.get("ana", {}).get("ad") or "ana").split(" (")[0]
    st.markdown("**Varyantlar (gün bazlı, 8 katlama)**")
    ozet_karsilastirma(ozetler, "a09", vurgulanan=ana_adi)
    cift_adi = {"ana_sentetiksiz": "Ana ayar − sentetiksiz nesne kırpma", "ana_large": "DINOv2-large − DINOv2-base (ana ayar)",
                "ana_esa": "Ana ayar − EfficientNet-B0, tam kare"}
    farklar = [(cift_adi.get(a, a), d) for a, d in s.get("eslestirilmis", {}).items()]
    if farklar:
        st.markdown("**Eşleştirilmiş farklar**")
        fark_grafigi(farklar)
    duzen = s.get("gun_duzeni")
    if duzen:
        st.markdown("**Cracking ve Layer_shifting karelerinin günlere dağılımı**")
        satirlar = [{"Gün": ortak.gun_adi(g["gun"]), "Sınıf": ortak.sinif_adi(sinif), "Kare": g.get(sinif, 0)}
                    for g in duzen for sinif in ("Cracking", "Layer_shifting") if g.get(sinif)]
        if satirlar:
            cizim = alt.Chart(pd.DataFrame(satirlar)).mark_bar(size=18).encode(
                y=alt.Y("Gün:N", sort=[ortak.gun_adi(g["gun"]) for g in duzen], title=None,
                        axis=alt.Axis(minExtent=75, labelOverlap=False)),
                x=alt.X("Kare:Q", stack="zero"), color=alt.Color("Sınıf:N", scale=ortak.SINIF_OLCEGI, title=None),
                tooltip=["Gün", "Sınıf", "Kare"])
            ortak.grafik(cizim, 110 + 30 * len({x["Gün"] for x in satirlar}))
            st.caption("İki sınıf yalnızca birkaç günü paylaşır; biri dışarıda kalınca model diğerini aynı günün "
                       "görünümüyle öğrenmiş olur.")
    _gosterilen_sekiller().add("a09_karisiklik.png")  # etkileşimli matris yukarıda


def a10(kayit):
    modeller = pd.DataFrame(kayit["sonuc"].get("modeller", []))
    if modeller.empty:
        return rapor_dokumu(kayit)
    girdiler = kayit.get("ayar", {}).get("girdiler", {})
    sol, sag = st.columns([2, 3])
    girdi = sol.segmented_control("Girdi", list(modeller["girdi"].unique()), default=modeller["girdi"].iloc[0], required=True,
                                  format_func=lambda g: {"ozellik": "DINOv2 özelliği", "piksel": "Ham piksel"}.get(g, g), key="a10_girdi")
    metrikler = {"macro_f1": "Macro-F1, 5 sınıf", "oy10_macro_f1": "10 kare oylamayla macro-F1", "macro_f1_4": "Macro-F1, 4 sınıf",
                 "dogruluk": "Doğruluk"}
    metrik = sag.segmented_control("Metrik", list(metrikler), default="macro_f1", required=True, format_func=metrikler.get,
                                   key="a10_metrik")
    st.caption(girdiler.get(girdi, ""))
    secili = modeller[modeller["girdi"] == girdi].copy()
    if "iraksayan_katlama" in secili:
        secili["model"] = [f"{m} (ıraksadı)" if pd.notna(i) and i else m for m, i in zip(secili["model"], secili["iraksayan_katlama"])]
    gruplar = list(secili["grup"].unique())
    palet = {"Klasik YSA": stil.BIRINCIL, "YSA dışı": stil.SOLUK}
    ortak.ga_cubuk([{"ad": satir["model"], "deger": satir[metrik], "renk": satir["grup"]} for _, satir in secili.iterrows()],
                   metrikler[metrik], ortak.SANS[4 if metrik == "macro_f1_4" else 5], renk_alani="renk", sirala=True,
                   renk_olcegi=alt.Scale(domain=gruplar, range=[palet.get(g, stil.KEHRIBAR) for g in gruplar]))
    st.caption("Tüm modeller aynı gün bazlı katlamalarda, aynı girdiyle değerlendirildi. Bu tabloda güven aralığı hesaplanmadı; "
               "ana modelin aralığı (A09) ±0,12 düzeyindedir, yakın skorlar arasındaki sıra anlamlı sayılmamalıdır.")
    with st.expander("Sınıf bazında F1 ve süreler"):
        tablo = pd.DataFrame({"Model": secili["model"], "Grup": secili["grup"], "Macro-F1": secili["macro_f1"],
                              "10 kare oy": secili["oy10_macro_f1"],
                              **{ortak.sinif_adi(x): [d.get(x) for d in secili["sinif_f1"]] for x in SINIFLAR},
                              "Süre (sn)": secili["sure_sn"]}).sort_values("Macro-F1", ascending=False)
        ortak.tablo(tablo, oran_sutunlari=["Macro-F1", "10 kare oy"])
    notu = kayit.get("rapor", {}).get("adaline_notu")
    if notu:
        ortak.not_kutusu(notu.replace("\\*", "*").replace("**", ""))


def a11(kayit):
    s = kayit["sonuc"]
    sabit = kayit.get("ayar", {}).get("esik", 0.7)
    sol, sag = st.columns(2, gap="large")
    with sol:
        st.markdown("**\"Emin değilim\" eşiği: kapsama ve doğruluk**")
        egri = pd.DataFrame(s.get("esik_egrisi", []))
        egri10 = pd.DataFrame(s.get("pencere_esik_egrisi", {}).get("10", []))
        parcalar = []
        for cerceve, ad in ((egri, "Tek kare"), (egri10, "10 kare penceresi")):
            if not cerceve.empty:
                for sutun, olcu in (("kapsama", "Karar verilen kare oranı"), ("dogruluk", "Karar verilenlerde doğruluk")):
                    parcalar.append(pd.DataFrame({"Eşik": cerceve["esik"], "Değer": cerceve[sutun], "Ölçü": olcu, "Karar": ad}))
        if parcalar:
            uzun = pd.concat(parcalar)
            uzun["metin"] = [yuzde(d) for d in uzun["Değer"]]
            cizgi = alt.Chart(uzun).mark_line(point=True, strokeWidth=2.5).encode(
                x=alt.X("Eşik:Q", title="Güven eşiği", axis=alt.Axis(labelExpr=stil.ONDALIK2)),
                y=alt.Y("Değer:Q", title=None, scale=alt.Scale(domain=[min(0.4, int(uzun["Değer"].min() * 10) / 10), 1]), axis=alt.Axis(format="%")),
                color=alt.Color("Ölçü:N", title=None, scale=alt.Scale(range=[stil.BIRINCIL, stil.KEHRIBAR]), legend=alt.Legend(columns=1)),
                strokeDash=alt.StrokeDash("Karar:N", title=None, scale=alt.Scale(domain=["Tek kare", "10 kare penceresi"],
                                                                                 range=[[1, 0], [5, 4]]),
                                       legend=alt.Legend(columns=2, symbolType="stroke", symbolStrokeColor=stil.MUREKKEP)),
                tooltip=["Karar", "Ölçü", alt.Tooltip("Eşik:Q", format=".2f"), alt.Tooltip("metin:N", title="Değer")])
            kural = alt.Chart(pd.DataFrame({"x": [sabit]})).mark_rule(strokeDash=[4, 4], color=stil.MUREKKEP).encode(x="x:Q")
            ortak.grafik(cizgi + kural, 330)
            st.caption(f"Dikey çizgi önceden sabitlenen eşik ({tr(sabit, 2)}). Eşik yükseldikçe model daha az karede konuşur, "
                       "konuştuğunda daha sık haklıdır.")
        tablo = pd.DataFrame(s.get("esik_tablosu", []))
        if not tablo.empty:
            ortak.tablo(pd.DataFrame({
                "Eşik": ["yok" if pd.isna(e) else tr(e, 2) for e in tablo["esik"]],
                "Karar verilen kare": [f"{k} ({yuzde(o)})" for k, o in zip(tablo["karar_verilen_kare"], tablo["kapsama"])],
                "Bunlarda doğruluk": [yuzde(d) for d in tablo["dogruluk"]],
                "Reddedilenlerde doğruluk": [yuzde(d, 0) if pd.notna(d) else "–" for d in tablo["reddedilen_dogruluk"]]}))
    with sag:
        st.markdown("**Ardışık kare oylaması: pencere boyutu**")
        pencere = pd.DataFrame(s.get("pencere_tablosu", []))
        if not pencere.empty:
            satirlar = [{"Pencere": p["pencere"], "Seri": "Macro-F1", "F1": p["macro_f1"]} for _, p in pencere.iterrows()]
            satirlar += [{"Pencere": p["pencere"], "Seri": ortak.sinif_adi(x), "F1": p["sinif_f1"][x]}
                         for _, p in pencere.iterrows() for x in SINIFLAR]
            uzun = pd.DataFrame(satirlar)
            uzun["metin"] = [tr(v) for v in uzun["F1"]]
            x = alt.X("Pencere:O", title="Pencere (kare; kare aralığı ~30 sn)", axis=alt.Axis(labelAngle=0))
            y = alt.Y("F1:Q", title="F1", scale=alt.Scale(domain=[0.4, 1]), axis=alt.Axis(labelExpr=stil.ONDALIK))
            ipucu = ["Seri", "Pencere", alt.Tooltip("metin:N", title="F1")]
            siniflar = alt.Chart(uzun[uzun["Seri"] != "Macro-F1"]).mark_line(point=True, strokeWidth=1.5, opacity=0.9).encode(
                x=x, y=y, color=alt.Color("Seri:N", scale=ortak.SINIF_OLCEGI, title=None), tooltip=ipucu)
            genel = alt.Chart(uzun[uzun["Seri"] == "Macro-F1"]).mark_line(
                point=alt.OverlayMarkDef(size=90, color=stil.MUREKKEP), strokeWidth=4, color=stil.MUREKKEP).encode(x=x, y=y, tooltip=ipucu)
            ortak.grafik(siniflar + genel, 330)
            st.caption("Kalın siyah çizgi macro-F1. Yalnızca geçmiş kareler kullanılır; gerçek zamanlı kullanıma uygundur.")
            ortak.tablo(pd.DataFrame({
                "Pencere": pencere["pencere"], "Süre": [f"{tr(d, 1)} dk" for d in pencere["sure_dk"]],
                "Macro-F1": [tr(v) for v in pencere["macro_f1"]], "Doğruluk": [yuzde(v) for v in pencere["dogruluk"]],
                f"Eşik {tr(sabit, 2)}: karar verilen": [yuzde(v) for v in pencere["esik_kapsama"]],
                "Bunlarda doğruluk": [yuzde(v) for v in pencere["esik_dogruluk"]]}))
    egriler = s.get("kapsama_egrileri", {})
    if egriler:
        st.markdown("**Kapsama – doğruluk eğrisi**")
        adlar = {"tek_kare": "Tek kare", "pencere_10": "10 kare penceresi"}
        uzun = pd.concat([pd.DataFrame({"Kapsama": e["kapsama"], "Doğruluk": e["dogruluk"], "Güven": e["guven"],
                                        "Karar": adlar.get(a, a)}) for a, e in egriler.items()])
        cizim = alt.Chart(uzun).mark_line(strokeWidth=2.5).encode(
            x=alt.X("Kapsama:Q", title="Karar verilen kare oranı (en emin olunandan başlayarak)", axis=alt.Axis(format="%")),
            y=alt.Y("Doğruluk:Q", title="Bu karelerde doğruluk", scale=alt.Scale(domain=[0.6, 1]), axis=alt.Axis(format="%")),
            color=alt.Color("Karar:N", title=None, scale=alt.Scale(domain=list(adlar.values()), range=[stil.SOLUK, stil.BIRINCIL])),
            tooltip=["Karar", alt.Tooltip("Kapsama:Q", format=".0%"), alt.Tooltip("Doğruluk:Q", format=".1%"),
                     alt.Tooltip("Güven:Q", format=".2f", title="Güven eşiği")])
        ortak.grafik(cizim, 300)
    _gosterilen_sekiller().add("a11_kapsama.png")


def a14(kayit):
    s = kayit["sonuc"]
    pencereler = s.get("pencereler", {})
    if not pencereler:
        return rapor_dokumu(kayit)
    sol, sag = st.columns([2, 3], gap="large")
    with sol:
        st.markdown(f"**Baskının son kararı** ({s.get('baski_sayisi', '?')} test baskısı)")
        satirlar = []
        for k, d in pencereler.items():
            ozet = d["ozet"]
            for anahtar, ad in (("son_karari_dogru", "Doğru"), ("son_karari_emin_degilim", "Emin değil"), ("son_karari_yanlis", "Yanlış")):
                satirlar.append({"Pencere": f"{k} kare", "Sonuç": ad, "Baskı": ozet[anahtar], "sira": list(stil.SONUC_RENGI).index(ad)})
        cerceve = pd.DataFrame(satirlar)
        sirali = [f"{k} kare" for k in pencereler]
        cubuk = alt.Chart(cerceve).mark_bar(size=30).encode(
            y=alt.Y("Pencere:N", sort=sirali, title=None), x=alt.X("Baskı:Q", stack="zero", title="Baskı"),
            color=alt.Color("Sonuç:N", scale=stil.renk_olcegi(stil.SONUC_RENGI), title=None), order="sira:Q",
            tooltip=["Pencere", "Sonuç", "Baskı"])
        yazi = alt.Chart(cerceve).transform_filter("datum['Baskı'] > 0").mark_text(color="#FFFFFF", fontWeight=600, fontSize=13).encode(
            y=alt.Y("Pencere:N", sort=sirali), x=alt.X("Baskı:Q", stack="zero", bandPosition=0.5), order="sira:Q", text="Baskı:Q",
            detail="Sonuç:N")
        ortak.grafik(cubuk + yazi, 190)
        ozet_tablo = pd.DataFrame([{
            "Pencere": f"{k} kare", "Kesin ama yanlış kare": yuzde(d["ozet"]["yanlis_karar_orani_ort"], 0),
            "Emin değilim kare": yuzde(d["ozet"]["emin_degilim_orani_ort"], 0),
            "Ort. karar değişimi": tr(d["ozet"]["degisim_ort"], 2),
            "Hiç doğru karar yok": d["ozet"]["hic_dogru_karar_yok"]} for k, d in pencereler.items()])
        ortak.tablo(ozet_tablo)
        st.caption("Pencere büyüdükçe karar daha az değişir ve daha az yanlış konuşur; karşılığında daha sık susar.")
    with sag:
        secim = st.segmented_control("Pencere", list(pencereler), default=list(pencereler)[-1], required=True,
                                     format_func=lambda k: f"{k} kare", key="a14_pencere")
        baskilar = pencereler[secim]["baskilar"]
        st.markdown("**Baskı baskı: karelerin kaçında doğru, emin değil, yanlış**")
        satirlar = []
        for ad, b in baskilar.items():
            dogru, yanlis, emin = b["dogru_kare_orani"], b["yanlis_karar_orani"], b["emin_degilim_orani"]
            for sonuc, oran in (("Doğru", dogru), ("Emin değil", emin), ("Yanlış", yanlis)):
                satirlar.append({"Baskı": ad, "Sonuç": sonuc, "Oran": oran, "Sınıf": ortak.sinif_adi(b["sinif"]),
                                 "Gün": ortak.gun_adi(b["gun"]), "Kare": b["kare"], "sira": list(stil.SONUC_RENGI).index(sonuc),
                                 "Son karar": {"dogru": "doğru", "yanlis": f"yanlış ({ortak.sinif_adi(b.get('son_karar_sinif'))})",
                                               "emin_degilim": "emin değil"}.get(b["son_karar"], b["son_karar"])})
        cerceve = pd.DataFrame(satirlar)
        cizim = alt.Chart(cerceve).mark_bar().encode(
            y=alt.Y("Baskı:N", sort=list(baskilar), title=None, axis=alt.Axis(labelFontSize=11)),
            x=alt.X("Oran:Q", stack="normalize", title="Karelerin payı", axis=alt.Axis(format="%")),
            color=alt.Color("Sonuç:N", scale=stil.renk_olcegi(stil.SONUC_RENGI), title=None), order="sira:Q",
            tooltip=["Baskı", "Sınıf", "Gün", "Kare", "Son karar", "Sonuç", alt.Tooltip("Oran:Q", format=".0%")])
        ortak.grafik(cizim, 40 + 17 * len(baskilar))
    st.page_link("sayfalar/izleme.py", label="Bir baskıyı kare kare oynat: Baskı izleme sayfası", icon=":material/monitoring:")
    ortak.rapor_tablolari("a14", ["sinif_tablosu"], {"sinif_tablosu": "Sınıf bazında son karar (10 kare penceresi)"})
    sekil("a14_ornek_baski.png")


ISLEYICI = {"a01": a01, "a02": a02, "a03": a03, "a04": a04, "a05": a05, "a06": a06, "a07": a07, "a08": a08, "a09": a09,
            "a10": a10, "a11": a11, "a12": lambda kayit: dis_gorunum.a12(kayit, "dn_a12"),
            "a13": lambda kayit: dis_gorunum.a13(kayit, "dn_a13"), "a14": a14}


def govde(secim):
    """Bir aşamanın başlığı, sorusu, grafikleri, yorumu ve çalıştırma bilgisi."""
    asama, kayit = ortak.ASAMA[secim], ortak.sonuc(secim)
    ust = st.container(horizontal=True, vertical_alignment="center")
    ust.markdown(f"### A{asama.no:02d} · {asama.baslik}")
    if hikaye.halka(secim):
        ust.badge(f"Halka {hikaye.halka(secim)}/{len(hikaye.ADIMLAR)}", color="blue", icon=":material/link:")
    if asama.duzey:
        ust.badge(asama.duzey, color=DUZEY_ROZETI.get(asama.duzey, "gray"))
    ust.badge(f"Rapor bölüm {asama.bolum}", color="gray", icon=":material/article:")
    st.html(f'<div class="fdm-soru">{html.escape(asama.soru)}</div>')
    if secim in hikaye.ADIM:
        _neden_bulgu_sonra(hikaye.ADIM[secim])
    if kayit is None:
        ortak.eksik_kutusu(secim)
        return
    if secim == "a08":
        _yol_ayrimi()
    st.session_state["_deney_sekilleri"] = set()
    isleyici = ISLEYICI.get(secim)
    try:
        cizildi = isleyici(kayit) if isleyici else rapor_dokumu(kayit)
    except (KeyError, TypeError, IndexError, ValueError, AttributeError) as hata:
        # Sonuç dosyasının biçimi beklenenden farklı: hazır Markdown tablolarına düş.
        st.warning(f"Bu aşamanın ham sayıları beklenen biçimde değil ({type(hata).__name__}: {hata}); rapor tabloları gösteriliyor.",
                   icon=":material/table:")
        cizildi = rapor_dokumu(kayit)
    if cizildi is False:
        st.caption("Bu aşama için gösterilecek tablo yok.")
    for dosya in kayit["sonuc"].get("sekiller", []) if isinstance(kayit.get("sonuc"), dict) else []:
        if dosya not in _gosterilen_sekiller():
            sekil(dosya)
    ortak.yorum_goster(secim)
    if isleyici and isleyici is not a01:
        with st.expander("Rapor tabloları (hazır Markdown)"):
            if not rapor_dokumu(kayit):
                st.caption("Bu aşamanın hazır tablosu yok.")
    with st.expander("Çalıştırma bilgisi ve ayarlar"):
        st.caption(f"`{kayit.get('asama', secim)}` · {ortak.tarih_metni(kayit.get('tarih'))} · süre {ortak.sure_metni(kayit.get('sure_sn'))}")
        st.json(kayit.get("ayar", {}), expanded=1)


def _neden_bulgu_sonra(adim):
    bulgu = hikaye.bulgu(adim.kisa) or "Bu aşamanın sonucu henüz yok."
    kartlar = "".join(f'<div class="{sinif}"><b>{baslik}</b>{html.escape(metin)}</div>' for sinif, baslik, metin in (
        ("neden", "Neden yaptık?", adim.neden), ("bulgu", "Ne bulduk?", bulgu), ("sonra", "Sonra ne sorduk?", adim.sonra)))
    st.html(f'<div class="fdm-adim">{kartlar}</div>')
    if adim.yontem:
        ortak.not_kutusu(html.escape(adim.yontem))


def _yol_ayrimi():
    with st.container(border=True):
        st.markdown("**Yol ayrımı: uçtan uca ESA'dan hibrit hatta**")
        sol, sag = st.columns(2, gap="large")
        sol.markdown("*A03–A07, uçtan uca ESA.* Görüntü girer, kusur çıkar; 2–28 milyon ağırlık 40 baskıyla ayarlanır. "
                     "Büyük model, yüksek çözünürlük, maskeler ve DANN ölçülebilir kazanç vermedi.")
        sag.markdown("*A08 ve sonrası, hibrit hat.* Klasik görüntü işleme (renk eşiği ya da SAM) parçayı bulup keser, donuk "
                     "DINOv2 özellik çıkarır, lojistik regresyon karar verir; bizim veriden yalnızca **7.685 ağırlık** öğrenilir.")


def _buraya_kadar(secim):
    """Seçilen adıma kadarki bulgular; sonraki adımların sonucu gösterilmez."""
    kisalar = [adim.kisa for adim in hikaye.ADIMLAR]
    satirlar = []
    for kisa in kisalar[: kisalar.index(secim) + 1]:
        asama, skor = ortak.ASAMA[kisa], hikaye.skor(kisa)
        satirlar.append({"Halka": str(hikaye.halka(kisa)), "Aşama": f"A{asama.no:02d}", "Adım": hikaye.ADIM[kisa].ad, "Ne bulduk?": hikaye.bulgu(kisa) or "–",
                         "Ölçüm": asama.duzey, "Macro-F1": tr(skor) if skor is not None else "–"})
    st.markdown("#### Buraya kadar ne öğrendik?")
    st.table(pd.DataFrame(satirlar).set_index("Halka"))
    st.caption("Macro-F1, adımın öne çıkan yapılandırmasınındır. Ölçüm türü değişince (rastgele → oturum → gün) skorlar "
               "birbiriyle doğrudan karşılaştırılamaz.")


def adim_sayfasi(kisalar, anahtar):
    """Adım seçici + aşama + önceki/sonraki. Seçim, sayfa değişince de korunur."""
    sakla = f"_{anahtar}_son"
    if st.session_state.get(anahtar) not in kisalar:
        st.session_state[anahtar] = st.session_state.get(sakla, kisalar[0])

    def git(kisa):
        st.session_state[anahtar] = kisa
        st.session_state[f"_{anahtar}_basa_don"] = True

    secim = st.segmented_control("Adım", kisalar, key=anahtar, required=True, label_visibility="collapsed",
                                 format_func=lambda k: f"{hikaye.halka(k)}. {hikaye.ADIM[k].ad}")
    st.session_state[sakla] = secim
    govde(secim)
    _buraya_kadar(secim)
    konum = kisalar.index(secim)
    with st.container(horizontal=True, horizontal_alignment="distribute"):
        if konum:
            st.button(f"Önceki: {hikaye.ADIM[kisalar[konum - 1]].ad}", icon=":material/arrow_back:", key=f"{anahtar}_geri",
                      on_click=git, args=(kisalar[konum - 1],))
        if konum + 1 < len(kisalar):
            st.button(f"Sonraki: {hikaye.ADIM[kisalar[konum + 1]].ad}", icon=":material/arrow_forward:", key=f"{anahtar}_ileri",
                      type="primary", on_click=git, args=(kisalar[konum + 1],))
    if st.session_state.pop(f"_{anahtar}_basa_don", False):   # düğme sayfa sonunda; yeni adım baştan okunsun
        st.html(f"<script>/* {secim} */ document.querySelector('[data-testid=\"stMain\"]')?.scrollTo(0, 0);</script>",
                unsafe_allow_javascript=True)
    return konum + 1 == len(kisalar)
