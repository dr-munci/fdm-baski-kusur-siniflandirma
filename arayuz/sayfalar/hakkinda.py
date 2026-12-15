"""Hakkında ve yeniden üretim: aşama durumu (calistir.py --durum mantığı), son model, komutlar, sınırlamalar."""
import pandas as pd
import streamlit as st

import model
import ortak
from ortak import tr, yuzde

ortak.sayfa_basligi("Hakkında ve yeniden üretim", "Rapordaki her sayı bir aşama betiğinin çıktısıdır; arayüz yalnızca "
                    "ciktilar/sonuclar/ altındaki dosyaları okur. Hızlı kip (duman testi) çıktıları hiçbir yerde gösterilmez.")

# --- Aşama durumu ----------------------------------------------------------------------------
betikler = {yol.stem[:3]: yol.stem for yol in sorted((ortak.KOK / "asamalar").glob("a[0-9][0-9]_*.py"))}
satirlar, toplam_sure, hazir = [], 0.0, 0
for asama in ortak.ASAMALAR:
    kayit = ortak.sonuc(asama.kisa)
    if kayit:
        hazir += 1
        toplam_sure += kayit.get("sure_sn") or 0
    satirlar.append({
        "Aşama": f"A{asama.no:02d}", "Başlık": asama.baslik, "Bölüm": asama.bolum,
        "Durum": "hazır" if kayit else ("bekliyor" if asama.kisa in betikler else "betik yok"),
        "Çalıştırma": ortak.tarih_metni(kayit.get("tarih")) if kayit else "–",
        "Süre": ortak.sure_metni(kayit.get("sure_sn")) if kayit else "–",
    })

kartlar = st.columns(4)
ortak.metrik_karti("Sonucu hazır aşama", f"{hazir} / {len(ortak.ASAMALAR)}", vurgu=True, hedef=kartlar[0])
ortak.metrik_karti("Hazır aşamaların toplam süresi", ortak.sure_metni(toplam_sure) if hazir else None, hedef=kartlar[1])
modeller = model.modeller()
ortak.metrik_karti("Arayüz modeli", "hazır" if any(m["hazir"] and m["ad"] == "ana" for m in modeller) else None,
                   "ciktilar/agirliklar/ana_model.joblib", hedef=kartlar[2])
ortak.metrik_karti("Rapor yorumları", len(list(ortak.YORUM.glob("*.md"))) if ortak.YORUM.is_dir() else 0,
                   "rapor/yorumlar/ altındaki bölüm yorumu", hedef=kartlar[3])

sol, sag = st.columns([3, 2], gap="large")
with sol:
    st.subheader("Aşama durumu")
    durum = pd.DataFrame(satirlar)
    st.dataframe(durum.style.map(lambda d: "color: #2F7D4F; font-weight: 600" if d == "hazır" else "color: #8A96A3", subset=["Durum"]),
                 hide_index=True, width="stretch", height="content",
                 column_config={"Aşama": st.column_config.Column(width=60), "Bölüm": st.column_config.Column(width=60),
                                "Başlık": st.column_config.Column(width=300)})
    st.caption("`python calistir.py --durum` ile aynı bilgi. Bir aşama yeniden çalışınca sayfa kendiliğinden güncellenir.")
with sag:
    st.subheader("Komutlar")
    st.code("""# kurulum
pip install -r requirements.txt

# aşamalar (fdm_v2/ klasöründen)
python calistir.py --hepsi           # tümü
python calistir.py --hepsi --devam   # olanı atla
python calistir.py --asama 8         # tek aşama
python calistir.py --asama 8-11      # aralık
python calistir.py --durum           # durum

python -m rapor.uret                 # RAPOR.md
streamlit run arayuz/uygulama.py""", language="bash")
    st.subheader("Önceden sabitlenen kurallar")
    st.markdown(
        "- Örnek birimi **baskı oturumudur**; bir oturum iki kümeye bölünmez.\n"
        "- Başlık metriği **gün bazlı** 5 sınıf macro-F1; yanında 4 sınıf, sınıf bazlı F1, oturum doğruluğu.\n"
        "- Belirsizlik: oturumlar yeniden örneklenerek **%95 bootstrap güven aralığı** (2000 tekrar).\n"
        "- Hiperparametreler deneylerden önce sabitlendi; test verisine bakılarak ayar seçilmedi.\n"
        "- Dış veri yalnızca eğitime eklenir ya da ayrı test edilir; test günlerine karışmaz.")

st.divider()
sol, sag = st.columns([3, 2], gap="large")
with sol:
    st.subheader("Arayüzdeki model")
    a16 = ortak.sonuc("a16")
    if a16 is None:
        ortak.eksik_kutusu("a16")
    else:
        test = ortak.ham("a16", "modeller", "ana", "test", varsayilan={})
        kunye = ortak.ham("a16", "modeller", "ana", "kunye", varsayilan={})
        kartlar = st.columns(4)
        ortak.metrik_karti("Ana test kümesinde macro-F1", tr(test.get("macro_f1")) if test else None,
                           f"{test.get('kare', '?')} kare, {len(kunye.get('test_oturumlari', []))} baskı", hedef=kartlar[0])
        ortak.metrik_karti("Karar verilen kare (eşik 0,70)", yuzde(test.get("esik_kapsama")) if test else None,
                           f"bunlarda doğruluk {yuzde(test.get('esik_dogruluk'))}" if test else "", hedef=kartlar[1])
        ortak.metrik_karti("Dedektör eşiği", tr(ortak.ham("a16", "modeller", "ana", "ood_esigi")), "kosinüs kNN, k = 10", hedef=kartlar[2])
        ortak.metrik_karti("Eğitim örneği", ortak.tam_sayi(kunye["egitim_ornegi"]) if kunye.get("egitim_ornegi") else None,
                           f"{kunye.get('gercek_kare', '?')} gerçek + {kunye.get('sentetik_kare', '?')} sentetik", hedef=kartlar[3])
        ortak.not_kutusu("Bu skor tek bir oturum bölmesinin test kümesidir (az sayıda baskı, aynı günlerin başka baskıları "
                         "eğitimde). Projenin başlık metriği bu değil, gün bazlı değerlendirmedir.")
        if test.get("karisiklik"):
            with st.expander("Ana test kümesinde karışıklık matrisi"):
                ortak.karisiklik(test["karisiklik"], yukseklik=300)
        with st.expander("Model özeti (A16)"):
            st.markdown(str(ortak.rapor("a16", "ozet", "")))
with sag:
    st.subheader("Sınırlamalar")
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
    st.subheader("Dosya düzeni")
    st.code("""fdm_v2/
  fdm/       çekirdek: veri, eğitim, tahmin
  asamalar/  aNN_*.py, her biri bir soru
  ciktilar/  sonuclar/, agirliklar/
  rapor/     sablon.md, sekiller/, uret.py
  arayuz/    uygulama.py, sayfalar/""", language=None)
