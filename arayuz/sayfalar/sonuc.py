"""4. Ne elde ettik: asıl sorunun cevabı, son hattın parçaları ve "yolculuk" grafiği.

Her sayı ilgili aşamanın sonuç dosyasından okunur; sonucu gelmemiş basamak grafikte "bekleniyor"
olarak görünür.
"""
import altair as alt
import pandas as pd
import streamlit as st

import hikaye
import ortak
import stil
from ortak import ham, tr, yuzde

RASTGELE, OTURUM, GUN = "Rastgele kare bölmesi", "Oturum bazlı", "Gün bazlı"


def basamaklar():
    """Yolculuğun basamakları: her biri bir aşamanın tek skoru (macro-F1, 5 sınıf)."""
    liste = []

    def ekle(kisa, ad, duzey, deger, aralik=None, aralik_turu="%95 GA", aciklama=""):
        alt_, ust = (aralik if aralik and None not in aralik else (None, None))
        liste.append({"asama": kisa.upper(), "ad": ad, "duzey": duzey, "deger": deger, "alt": alt_, "ust": ust,
                      "aralik_turu": aralik_turu if alt_ is not None else "", "aciklama": aciklama})

    ekle("a02", "Rastgele bölme|MobileNetV2", RASTGELE, ham("a02", "modeller", "mobilenet_v2", "test", "macro_f1"),
         aciklama="Aynı baskının komşu kareleri hem eğitimde hem testte: sızıntı.")
    cd = ham("a03", "modeller", "efficientnet_b0", "cd", varsayilan={})
    ort, std = cd.get("macro_f1_ort"), cd.get("macro_f1_std")
    ekle("a03", "Oturum bazlı ÇD|EfficientNet-B0", OTURUM, ort,
         (ort - std, ort + std) if ort is not None and std is not None else None, "ort ± std (3 katlama)",
         "Bir baskının tüm kareleri tek kümede; ama aynı günün başka baskıları eğitimde.")
    esa = ham("a07", "ozet", "tam", varsayilan={})
    ekle("a07", "Gün bazlı|EfficientNet-B0", GUN, esa.get("macro_f1"), esa.get("macro_f1_ga"),
         aciklama="Çekim günü tamamen dışarıda: ESA'nın gerçek genelleme düzeyi.")
    for anahtar, ad, aciklama in (("tam", "DINOv2|tam kare", "Dondurulmuş DINOv2 + lojistik regresyon."),
                                  ("obje", "DINOv2|nesne kırpma", "Nesneye tam çözünürlükte yakınlaşma.")):
        ozet = ham("a08", "ozet", anahtar, varsayilan={})
        ekle("a08", ad, GUN, ozet.get("macro_f1"), ozet.get("macro_f1_ga"), aciklama=aciklama)
    ana = ham("a09", "ana", varsayilan={})
    ekle("a09", "+ sentetik|katman kayması", GUN, ana.get("macro_f1"), ana.get("macro_f1_ga"),
         aciklama="Ana model: eğitime yapay Layer_shifting kareleri eklendi.")
    pencere = hikaye.pencere(10)
    ekle("a11", "+ 10 kare|oylama", GUN, pencere.get("macro_f1"),
         aciklama="Aynı baskının son 10 karesinin (5 dk) olasılık ortalaması.")
    return pd.DataFrame(liste)


def yolculuk_grafigi(cerceve):
    cerceve = cerceve.copy()
    cerceve["sira"] = range(len(cerceve))
    cerceve["metin"] = [tr(d) if pd.notna(d) else "bekleniyor" for d in cerceve["deger"]]
    cerceve["aralik"] = [f"{tr(a)}–{tr(u)} ({tur})" if pd.notna(a) else "–"
                         for a, u, tur in zip(cerceve["alt"], cerceve["ust"], cerceve["aralik_turu"])]
    cerceve["y_metin"] = [(u if pd.notna(u) else d) if pd.notna(d) else 0.5 for d, u in zip(cerceve["deger"], cerceve["ust"])]
    x = alt.X("ad:N", sort=list(cerceve["ad"]), title=None,
              axis=alt.Axis(labelAngle=0, labelExpr="split(datum.label, '|')", labelFontSize=13, labelColor=stil.MUREKKEP,
                            labelPadding=8, ticks=False, domain=False))
    y_ekseni = alt.Axis(labelExpr=stil.ONDALIK, values=[0, 0.2, 0.4, 0.6, 0.8, 1.0])
    y = alt.Y("deger:Q", title="Macro-F1 (5 sınıf)", scale=alt.Scale(domain=[0, 1.08]), axis=y_ekseni)
    renk = alt.Color("duzey:N", scale=stil.renk_olcegi(stil.DUZEY_RENGI), title="Değerlendirme")
    ipucu = [alt.Tooltip("asama:N", title="Aşama"), alt.Tooltip("duzey:N", title="Değerlendirme"),
             alt.Tooltip("metin:N", title="Macro-F1"), alt.Tooltip("aralik:N", title="Aralık"),
             alt.Tooltip("aciklama:N", title="Ne değişti")]
    taban = alt.Chart(cerceve)
    dolu = taban.transform_filter("isValid(datum.deger)")
    katmanlar = [
        alt.Chart(pd.DataFrame({"y": [ortak.SANS[5]], "m": ["şans düzeyi 0,20"]})).mark_rule(strokeDash=[4, 4], color=stil.IKINCIL)
        .encode(y=alt.Y("y:Q", scale=alt.Scale(domain=[0, 1.08]), axis=y_ekseni)),
        dolu.mark_line(color=stil.SOLUK, strokeWidth=2, interpolate="monotone").encode(x=x, y=y, order="sira:Q"),
        dolu.transform_filter("isValid(datum.alt)").mark_errorbar(thickness=2.5, ticks={"size": 12, "thickness": 2.5})
        .encode(x=x, y=alt.Y("alt:Q", title="Macro-F1 (5 sınıf)"), y2="ust:Q", color=renk),
        dolu.mark_point(size=260, filled=True, opacity=1, stroke=stil.YUZEY, strokeWidth=2).encode(x=x, y=y, color=renk, tooltip=ipucu),
        dolu.mark_text(dy=-16, fontSize=15, fontWeight=600, color=stil.MUREKKEP, font=stil.BASLIK_YAZISI)
        .encode(x=x, y=alt.Y("y_metin:Q"), text="metin:N"),
        taban.transform_filter("!isValid(datum.deger)").mark_point(size=260, shape="circle", filled=False, strokeDash=[3, 3],
                                                                  color=stil.SOLUK).encode(x=x, y=alt.Y("y_metin:Q"), tooltip=ipucu),
        taban.transform_filter("!isValid(datum.deger)").mark_text(dy=-18, fontSize=12, color=stil.IKINCIL)
        .encode(x=x, y=alt.Y("y_metin:Q"), text="metin:N"),
    ]
    ortak.grafik(alt.layer(*katmanlar), 400)


ortak.sayfa_basligi("4. Ne elde ettik?", "Asıl soru: " + hikaye.SORU)

st.html('<div class="fdm-neden"><b>Büyük ölçüde evet; Cracking ve Layer_shifting dışında.</b> Bu iki kusur aynı günlerde ve aynı '
        'parçada çekildiği için türleri güvenle ayrılamıyor; ikisi "katman kusuru" olarak birleşince skor belirgin biçimde yükseliyor.</div>')

ana = ham("a09", "ana", varsayilan={})
pencere10, esik_satiri = hikaye.pencere(10), hikaye.esik(0.7)
canli = ham("a14", "pencereler", "10", "ozet", varsayilan={})

kartlar = st.columns(5)
ga = ana.get("macro_f1_ga")
ortak.metrik_karti("Gün bazlı macro-F1, 5 sınıf", tr(ana["macro_f1"]) if ana else None,
                   f"%95 GA {ortak.ga_metni(ga)}" if ga else "", vurgu=True, hedef=kartlar[0])
ga4 = ana.get("macro_f1_4_ga")
ortak.metrik_karti("4 sınıf (çatlama + kayma birleşik)", tr(ana["macro_f1_4"]) if ana else None,
                   f"%95 GA {ortak.ga_metni(ga4)}" if ga4 else "", hedef=kartlar[1])
ortak.metrik_karti("10 kare oylamayla", tr(pencere10["macro_f1"]) if pencere10 else None,
                   f"5 dk pencere, doğruluk {yuzde(pencere10['dogruluk'])}" if pencere10 else "", hedef=kartlar[2])
ortak.metrik_karti("Eşik 0,70 ile karar verilen kare", yuzde(esik_satiri["kapsama"]) if esik_satiri else None,
                   f"bunlarda doğruluk {yuzde(esik_satiri['dogruluk'])}" if esik_satiri else "", hedef=kartlar[3])
ortak.metrik_karti("Baskı sonunda doğru karar", f"{canli['son_karari_dogru']} / {canli['baski_sayisi']}" if canli else None,
                   f"{canli['son_karari_emin_degilim']} emin değil, {canli['son_karari_yanlis']} yanlış" if canli else "",
                   hedef=kartlar[4])

st.subheader("On halkalı zincir: her deney bir öncekinin sorusunu cevapladı")
for perde, satirlar in hikaye.zincir():
    st.markdown(f"**{perde}**")
    st.table(pd.DataFrame(satirlar).set_index("Halka"))
st.caption("Ölçüt yolda sertleşiyor: 1. halka rastgele, 2–5 oturum bazlı, 6–10 gün bazlı. Bu yüzden skorlar ölçüt "
           "değişirken doğrudan karşılaştırılamaz.")

st.subheader("Son hattın her parçası bir bulgudan doğdu")
st.table(pd.DataFrame(hikaye.HAT, columns=["Parça", "Hangi bulgudan?", "Aşama"]).set_index("Parça"))

st.subheader("Yolculuk: %100'den dürüst rakama, oradan yukarı")
cerceve = basamaklar()
yolculuk_grafigi(cerceve)
eksik = sorted({satir.asama for satir in cerceve.itertuples() if pd.isna(satir.deger)})
if eksik:
    ortak.not_kutusu("Sonucu bekleyen basamaklar: " + ", ".join(eksik) + ". Aşamalar çalıştıkça grafik kendiliğinden dolar.")
st.caption("Dikey çizgiler %95 bootstrap güven aralığıdır (oturumlar yeniden örneklenir); oturum bazlı basamakta 3 katlamanın "
           "ort ± std değeridir. Rastgele bölme ve oylama basamaklarında aralık hesaplanmadı.")

sol, orta, sag = st.columns(3, gap="medium")
with sol:
    st.markdown("#### Tuzak")
    rastgele = ham("a02", "modeller", "mobilenet_v2", "test", "macro_f1")
    medyan = ham("a02", "sizinti", "zaman_farki_medyan_sn")
    komsu = ham("a01", "komsu_60sn_orani")
    maddeler = []
    if rastgele is not None and medyan is not None:
        maddeler.append(f"Rastgele bölmede macro-F1 **{tr(rastgele)}**; her test karesinin en yakın eğitim karesi medyan "
                        f"**{medyan:.0f} sn** uzakta.")
    if komsu is not None:
        maddeler.append(f"Karelerin **{yuzde(komsu)}** kadarı bir öncekinden en çok 60 sn sonra çekildi: veri az sayıda "
                        "baskının kare dizileri.")
    gun_farki = ortak.rapor("a05", "gun_farki_puan")
    if gun_farki:
        maddeler.append(f"Kısa yol: görülmüş gün ile yeni gün arasında doğruluk farkı **{gun_farki} puan**.")
    st.markdown("\n".join(f"- {m}" for m in maddeler) if maddeler else "- Sızıntı aşamaları henüz çalıştırılmadı.")
with orta:
    st.markdown("#### Ne işe yaradı")
    maddeler = []
    nesne = ham("a08", "eslestirilmis", "obje_tam", "5")
    if nesne:
        maddeler.append(f"Nesneye yakınlaşmak: **{ortak.isaretli(nesne['fark'])}** macro-F1 (p = {tr(nesne['p'])}).")
    sentetik = ham("a09", "eslestirilmis", "ana_sentetiksiz", "5")
    ls = (ortak.rapor("a09", "ls_f1_sentetiksiz"), ortak.rapor("a09", "ls_f1_ana"))
    if sentetik:
        maddeler.append(f"Sentetik katman kayması: **{ortak.isaretli(sentetik['fark'])}**; Layer_shifting F1 {ls[0]} → {ls[1]}.")
    if pencere10 and ana:
        maddeler.append(f"10 kare oylama: {tr(ana['macro_f1'])} → **{tr(pencere10['macro_f1'])}**.")
    st.markdown("\n".join(f"- {m}" for m in maddeler) if maddeler else "- Bu aşamalar henüz çalıştırılmadı.")
with sag:
    st.markdown("#### Nerede susuyor, nerede yanılıyor")
    maddeler = []
    if esik_satiri:
        maddeler.append(f"Güven 0,70'in altındaysa karar yok: karelerin **{yuzde(1 - esik_satiri['kapsama'])}** kadarı "
                        f"insana bırakılır (bunlarda model {yuzde(esik_satiri['reddedilen_dogruluk'], 0)} doğruydu).")
    if ana:
        maddeler.append(f"Çatlama ↔ katman kayması hâlâ karışıyor: {ana.get('cracking_ls', '?')} Cracking karesi "
                        "Layer_shifting dendi. 4 sınıfta sorun kaybolur.")
    maddeler.append("Başka kamera ya da yazıcıdan gelen görüntüde \"eğitim verisine benzemiyor\" dedektörü kararı keser.")
    st.markdown("\n".join(f"- {m}" for m in maddeler))

st.divider()
sol, sag = st.columns([1, 1], gap="large")
with sol:
    st.subheader("Sınıf bazında F1 (gün bazlı)")
    seriler = {}
    if ana.get("sinif_f1"):
        seriler["Tek kare"] = ana["sinif_f1"]
    if pencere10.get("sinif_f1"):
        seriler["10 kare oylama"] = pencere10["sinif_f1"]
    if seriler:
        ortak.sinif_f1_grafigi(seriler, 280)
        st.caption("Soluk çubuk tek kare, dolu çubuk 10 kare oylama.")
    else:
        ortak.eksik_kutusu("a09")
with sag:
    st.subheader("Başlık tablosu")
    satirlar = []
    for kisa in ("a09", "a08", "a07"):
        satirlar += ortak.rapor(kisa, "baslik_satirlari", []) or []
    if satirlar:
        basliklar = ["Yapılandırma", "Tohum", "5 sınıf [%95 GA]", "4 sınıf [%95 GA]", "Kayma F1", "Oturum doğr. (5 / 4)"]
        tablo = pd.DataFrame([[str(h).replace("**", "") for h in satir][: len(basliklar)] for satir in satirlar])
        tablo.columns = basliklar[: tablo.shape[1]]
        if "Tohum" in tablo and set(tablo["Tohum"]) <= {"–", "-", ""}:
            tablo = tablo.drop(columns="Tohum")
        st.table(tablo.set_index("Yapılandırma"))
        st.caption("Şans düzeyi: 5 sınıfta %20, 4 sınıfta %25.")
    else:
        ortak.eksik_kutusu("a09")

st.divider()
st.markdown("#### Neye dönüştü?")
sol, orta, sag = st.columns(3)
sol.page_link("sayfalar/tahmin.py", label="Tahmin: tek fotoğrafta karar", icon=":material/center_focus_strong:")
orta.page_link("sayfalar/izleme.py", label="Baskı izleme: kare kare karar ve uyarı", icon=":material/monitoring:")
sag.page_link("sayfalar/hakkinda.py", label="Arayüzdeki model ve komutlar", icon=":material/build:")
ortak.sonraki_bolum("sayfalar/dis_veri.py", "5. İndirdiğimiz verilerle test")
