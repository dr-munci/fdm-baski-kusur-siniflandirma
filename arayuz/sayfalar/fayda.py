"""6. Ne işe yarar, neye dönüşebilir: ölçülmüş kullanım, denenmemiş öneriler ve sınırlamalar."""
import streamlit as st

import ortak
from ortak import ham, tr, yuzde

ortak.sayfa_basligi("6. Ne işe yarar, neye dönüşebilir?", "Solda bugün ölçtüğümüz kadarıyla çalışan kullanım, sağda henüz denenmemiş öneriler.")

siniflar = ham("a14", "pencereler", "10", "ozet", "sinif_bazinda", varsayilan={})
ana = ham("a09", "ana", varsayilan={})
web = ham("a15", "gruplar", "tum", varsayilan={})


def baski(sinif):
    d = siniflar.get(sinif)
    return f"{d['son_karari_dogru']}/{d['baski']}" if d else "–"


sol, sag = st.columns(2, gap="large")
with sol:
    st.subheader("Bugün")
    for baslik, metin in (
            ("Aynı kurulumda baskı izleme", f"İpliklenme {baski('Stringing')}, Platform dışı {baski('Off_platform')} baskıda doğru son karar; "
                                            "10 karelik pencere kararı sakinleştiriyor."),
            ("\"Katman kusuru var\" uyarısı", f"4 sınıfta macro-F1 {tr(ana.get('macro_f1_4'))}. Türünü (Cracking ya da Layer_shifting) "
                                               "güvenle söyleyemez."),
            ("Yabancı görüntüde susmak", f"İnternet görsellerinin {yuzde(web.get('benzemiyor_orani'), 0)} kadarında \"benzemiyor\" diyor."),
            ("Bir yöntem örneği", "Az veriyle gün bazlı değerlendirme, güven aralığı ve kısa yol analizi.")):
        with st.container(border=True):
            st.markdown(f"**{baslik}**")
            st.markdown(metin)
with sag:
    st.subheader("Neye dönüşebilir (denenmedi)")
    for baslik, metin in (
            ("Canlı uyarı sistemi", "`araclar/canli_izleme.py` bir kamera klasörünü izliyor; ileride kusurda baskıyı duraklatabilir."),
            ("Yeni veriyle güçlenen model", "Farklı günlerde Cracking ve Layer_shifting, aynı kameradan kusursuz baskılar."),
            ("Başka yazıcılar", "Dedektör yabancı kurulumu zaten tanıyor; her yeni kurulum için az sayıda etiketli kare eklemek.")):
        with st.container(border=True):
            st.markdown(f"**{baslik}**")
            st.markdown(metin)

st.divider()
st.subheader("Kendimiz söyleyelim: ne öğrendik, sınırlar neler?")
tartisma = ortak.yorum("tartisma")
if tartisma:
    st.markdown(tartisma)
else:
    ana = ortak.ham("a09", "ana", varsayilan={})
    ga = ana.get("macro_f1_ga")
    st.markdown(
        "- **Tek yazıcı, tek kamera, 8 çekim günü, 40 baskı.** Güven aralıkları geniştir"
        + (f" (başlık skoru {tr(ana['macro_f1'])}, %95 GA {ortak.ga_metni(ga)})" if ga else "") + ".\n"
        "- **Kusursuz baskı sınıfı yok.** Deneysel \"Kusursuz\" sınıfı başka bir kameradan gelir ve kamerayı da öğrenir.\n"
        "- **Çatlama ile katman kayması** gün bazlı değerlendirmede karışır; iki sınıf yalnızca birkaç günü paylaşır.\n"
        "- **Platform dışı** sınıfı 3 baskı ve 2 günden ibarettir.\n"
        "- **Sentetik katman kayması** gerçek kusurun kaba bir taklididir; kazancı bu veri setinde ölçülmüştür.\n"
        "- **Başka yazıcı ya da kadrajda** sistem çoğunlukla \"eğitim verisine benzemiyor\" der; bu bir güvenlik "
        "önlemidir, genelleme değildir.")
