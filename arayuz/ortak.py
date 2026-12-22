"""Sayfaların ortak altyapısı: sonuç okuma (önbellekli), eksik-sonuç kutusu, ortak bileşenler ve grafikler.

Sonuçlar yalnızca `ciktilar/sonuclar/` altından okunur; hızlı kip çıktıları (`ciktilar/hizli/`)
hiçbir zaman gösterilmez. Sonucu olmayan aşama için `sonuc()` None döner; sayfalar
`eksik_kutusu()` ile sade bir bilgi kutusu basar ve çökmeden devam eder.
"""
import html
import re
import sys
from dataclasses import dataclass
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

KOK = Path(__file__).resolve().parents[1]  # fdm_v2/
if str(KOK) not in sys.path:
    sys.path.insert(0, str(KOK))

from fdm import ayarlar, veri  # noqa: E402
from fdm.cizim import SINIF_RENGI  # noqa: E402
from fdm.degerlendirme import ga_metni, tam_sayi, tr, yuzde  # noqa: E402,F401

import stil  # noqa: E402

SINIFLAR = list(ayarlar.SINIFLAR)
TURKCE = ayarlar.TURKCE_AD
YORUM = KOK / "rapor" / "yorumlar"
SEKIL = ayarlar.SEKIL
WEB_SONUC = ayarlar.CIKTI / "web_testi" / "sonuclar.csv"
WEB_ETIKET = KOK / "veri_ek" / "web_etiketleri.csv"
WEB_GORSEL = ayarlar.DIS_VERI / "web_test" / "gorseller"
ORNEK_GORSEL = ayarlar.DEPO_KOK / "ornek_gorseller"
SANS = {5: 0.20, 4: 0.25}


@dataclass(frozen=True)
class Asama:
    """Bir aşamanın arayüzdeki künyesi. `kisa` sonuç dosyasının ön ekidir ("a03")."""

    kisa: str
    baslik: str
    soru: str
    bolum: int        # RAPOR.md bölüm numarası
    duzey: str = ""   # değerlendirme düzeyi (rozet olarak gösterilir)

    @property
    def no(self):
        return int(self.kisa[1:])


ASAMALAR = [
    Asama("a01", "Veri denetimi ve bölmeler", "Veri setinde ne var; kareler hangi baskılardan ve günlerden geliyor?", 2),
    Asama("a02", "Veri sızıntısı", "Kareler rastgele %70/%15/%15 bölünürse ne ölçmüş oluruz?", 3, "Rastgele kare bölmesi"),
    Asama("a03", "Temel ESA modelleri",
          "Sıfırdan eğitilen basit bir CNN ile ImageNet ağırlıklı transfer modelleri, görmediği baskılarda ne kadar başarılı?",
          4, "Oturum bazlı"),
    Asama("a04", "Daha büyük model, daha yüksek çözünürlük", "Darboğaz model kapasitesi ya da giriş çözünürlüğü mü?",
          5, "Oturum bazlı"),
    Asama("a05", "Kısa yol analizi", "Başarının ne kadarı kusurun kendisinden, ne kadarı çekim düzeninden (gün, ışık, kadraj, "
          "filament rengi) geliyor?", 6, "Oturum bazlı"),
    Asama("a06", "Girişi daraltmak", "Modelin bakabileceği alanı kusurun bulunduğu bölgeye daraltmak kısa yolu keser mi?",
          7, "Oturum bazlı"),
    Asama("a07", "Gün bazlı değerlendirme (ESA)", "Model bir çekim gününü hiç görmediğinde ne olur; nesne maskesi ya da "
          "gün-çekişmeli eğitim (DANN) sonucu değiştirir mi?", 8, "Gün bazlı"),
    Asama("a08", "Dondurulmuş DINOv2 + doğrusal sınıflandırıcı", "Bir ağı ince ayarlamak yerine genel bir temsili dondurup "
          "üstüne doğrusal sınıflandırıcı eğitmek daha iyi genelleşir mi; nesneye yakınlaşmak yardımcı olur mu?", 9, "Gün bazlı"),
    Asama("a09", "Sentetik katman kayması", "Layer_shifting neden bulunamıyor; yapay kayma örnekleri yardımcı olur mu?",
          10, "Gün bazlı"),
    Asama("a10", "Klasik YSA modelleri ve YSA dışı yöntemler", "Derste işlenen klasik ağlar bu görevde ne verir; belirleyici "
          "olan sınıflandırıcı mı, girdi mi?", 11, "Gün bazlı"),
    Asama("a11", "Karar güvenilirliği", "Model ne zaman susmalı; aynı baskının ardışık kareleri birlikte kullanılırsa ne "
          "kazanılır?", 12, "Gün bazlı"),
    Asama("a12", "Dış veri ve Kusursuz sınıfı", "Veri setinde kusursuz baskı yok. Başka kameralardan alınan kusursuz "
          "karelerle bir \"Kusursuz\" sınıfı kurulabilir mi?", 13),
    Asama("a13", "\"Eğitim verisine benzemiyor\" dedektörü", "Model tanımadığı bir kameradan gelen görüntüde yanlış ama "
          "kendinden emin bir karar vermek yerine susabilir mi?", 14),
    Asama("a14", "Baskı sırasında kullanım", "Kareler ~30 saniyede bir gelirken karar ne zaman, ne kadar kararlı ve ne "
          "kadar doğru?", 15, "Gün bazlı"),
    Asama("a15", "İnternetten toplanan görsellerle test", "Tamamen farklı yazıcı, kamera ve ortamdan gelen fotoğraflarda "
          "sistem nasıl davranır?", 16),
    Asama("a16", "Son model ve arayüz", "Arayüzde çalışan model hangi veriyle, nasıl eğitildi?", 17),
]
ASAMA = {asama.kisa: asama for asama in ASAMALAR}


# --- Sonuç dosyaları -------------------------------------------------------------------------

def sonuc_yolu(kisa):
    """`ciktilar/sonuclar/aNN_*.json` (yoksa None). Hızlı kip klasörüne hiç bakılmaz."""
    adaylar = sorted(ayarlar.SONUC.glob(f"{kisa}_*.json"))
    return adaylar[0] if adaylar else None


@st.cache_data(show_spinner=False)
def _json_oku(yol, _degisim):
    return veri.json_oku(yol)


def sonuc(kisa):
    """Bir aşamanın sonuç sözlüğü ({"tarih", "sure_sn", "ayar", "sonuc", "rapor", …}) ya da None.

    Dosya değişince (aşama yeniden çalışınca) önbellek kendiliğinden yenilenir."""
    yol = sonuc_yolu(kisa)
    if yol is None:
        return None
    try:
        kayit = _json_oku(str(yol), yol.stat().st_mtime_ns)
    except (OSError, ValueError):
        return None  # dosya o an yazılıyor olabilir
    return None if kayit.get("hizli") else kayit


def ham(kisa, *anahtarlar, varsayilan=None):
    """sonuc(kisa)["sonuc"] içinde iç içe anahtar yolu; herhangi bir adım yoksa `varsayilan`."""
    kayit = sonuc(kisa)
    deger = kayit.get("sonuc") if kayit else None
    for anahtar in anahtarlar:
        if isinstance(deger, dict) and anahtar in deger:
            deger = deger[anahtar]
        elif isinstance(deger, list) and isinstance(anahtar, int) and anahtar < len(deger):
            deger = deger[anahtar]
        else:
            return varsayilan
    return varsayilan if deger is None else deger


def rapor(kisa, anahtar, varsayilan=None):
    """Aşamanın hazır rapor parçası (Markdown tablosu ya da biçimlenmiş sayı)."""
    kayit = sonuc(kisa)
    return (kayit or {}).get("rapor", {}).get(anahtar, varsayilan)


def eksik_kutusu(kisa, ne=None):
    """Sonucu olmayan aşama için sade bilgi kutusu."""
    asama = ASAMA.get(kisa)
    ad = ne or (f"A{asama.no:02d} · {asama.baslik}" if asama else kisa)
    no = asama.no if asama else kisa
    st.info(f"**{ad}** — bu aşama henüz çalıştırılmadı (`python calistir.py --asama {no}`).", icon=":material/hourglass_empty:")


def yorum(ad):
    """rapor/yorumlar/<ad>.md metni (yoksa None)."""
    yol = YORUM / f"{ad}.md"
    return yol.read_text(encoding="utf-8").strip() if yol.exists() else None


def yorum_goster(ad):
    metin = yorum(ad)
    if metin:
        govde = re.sub(r"^\s*\*\*Yorum\.?\*\*\.?\s*", "", metin)   # başlık kutunun etiketinde zaten var
        with st.container(border=True):
            st.caption("Yorum")
            st.markdown(govde)


def sekil_goster(dosya, alt=None, genislik="stretch"):
    """rapor/sekiller/<dosya> varsa basar; True/False döner."""
    yol = SEKIL / dosya
    if not yol.exists():
        return False
    st.image(str(yol), caption=alt, width=genislik)
    return True


def rapor_tablolari(kisa, anahtarlar, basliklar=None):
    """Aşamanın hazır Markdown parçalarını sırayla basar (ham sayı yoksa düşülen yol)."""
    basliklar = basliklar or {}
    for anahtar in anahtarlar:
        metin = rapor(kisa, anahtar)
        if metin is None:
            continue
        if anahtar in basliklar:
            st.markdown(f"**{basliklar[anahtar]}**")
        st.markdown(str(metin))


# --- Biçimleyiciler --------------------------------------------------------------------------

def gun_adi(gun):
    """"20231128" -> "28.11.2023"."""
    gun = str(gun)
    return f"{gun[6:8]}.{gun[4:6]}.{gun[:4]}" if len(gun) == 8 and gun.isdigit() else gun


def sinif_adi(sinif, iki_dil=False):
    """Türkçe sınıf adı; iki_dil=True "Çatlama (Cracking)"."""
    turkce = TURKCE.get(sinif, sinif)
    return f"{turkce} ({sinif})" if iki_dil and turkce != sinif else turkce


def sinif_rengi(sinif):
    return SINIF_RENGI.get(sinif, stil.SOLUK)


SINIF_OLCEGI = alt.Scale(domain=[TURKCE[s] for s in SINIFLAR], range=[SINIF_RENGI[s] for s in SINIFLAR])


def tarih_metni(iso):
    """"2026-12-14T21:47:02" -> "14.12.2026 21:47"."""
    try:
        gun, saat = str(iso).split("T")
        yil, ay, g = gun.split("-")
        return f"{g}.{ay}.{yil} {saat[:5]}"
    except ValueError:
        return str(iso or "–")


def sure_metni(saniye):
    if saniye is None:
        return "–"
    if saniye < 90:
        return f"{saniye:.0f} sn"
    if saniye < 5400:
        return f"{tr(saniye / 60, 1)} dk"
    return f"{tr(saniye / 3600, 1)} sa"


def isaretli(deger, basamak=3):
    """İşaretli Türkçe ondalık: isaretli(0.088) -> "+0,088"."""
    return "–" if deger is None else f"{deger:+.{basamak}f}".replace(".", ",").replace("-", "−")


@st.cache_data(show_spinner=False, max_entries=600)
def kucuk_resim(yol, genislik=480, oran=None, en_cok_yukseklik=None):
    """Diskteki görüntünün küçültülmüş kopyası (PIL). Büyük JPEG'ler taslak kipinde hızlı çözülür.

    oran verilirse (genişlik / yükseklik) görüntü ortadan o orana kırpılır (galeri ızgarası için).
    """
    from PIL import Image, ImageOps

    with Image.open(yol) as goruntu:
        goruntu.draft("RGB", (genislik * 2, genislik * 2))
        goruntu = ImageOps.exif_transpose(goruntu).convert("RGB")
        if oran:
            return ImageOps.fit(goruntu, (genislik, round(genislik / oran)))
        goruntu.thumbnail((genislik, en_cok_yukseklik or genislik * 2))
        return goruntu.copy()


@st.cache_data(show_spinner=False)
def sinif_kareleri(sinif):
    """Bir sınıfın ana veri klasöründeki kareleri (zaman sıralı, `_aug` kopyaları hariç)."""
    klasor = ayarlar.VERI_KLASORU / sinif
    if not klasor.is_dir():
        return []
    return [str(yol) for yol in sorted(klasor.iterdir())
            if yol.suffix.lower() in veri.UZANTILAR and "_aug" not in yol.name]


# --- Bileşenler ------------------------------------------------------------------------------

def sayfa_basligi(baslik, alt_metin=None):
    govde = f"<h1>{html.escape(baslik)}</h1>" + (f"<p>{html.escape(alt_metin)}</p>" if alt_metin else "")
    st.html(f'<div class="fdm-ust">{govde}</div>')


def sonraki_bolum(sayfa, ad):
    """Anlatının bir sonraki bölümüne bağlantı (sayfa sonu)."""
    st.divider()
    st.page_link(sayfa, label=f"Sonraki bölüm: {ad}", icon=":material/arrow_forward:")


def metrik_karti(etiket, deger, alt_metin="", vurgu=False, hedef=None):
    """Büyük sayılı ölçüm kartı. deger None ise "–" (sonuç bekleniyor) gösterilir."""
    bos = deger is None
    siniflar = "fdm-kart" + (" vurgu" if vurgu else "") + (" bos" if bos else "")
    govde = (f'<div class="{siniflar}"><div class="etiket">{html.escape(etiket)}</div>'
             f'<div class="deger">{html.escape("–" if bos else str(deger))}</div>'
             f'<div class="alt">{html.escape(alt_metin or ("sonuç bekleniyor" if bos else ""))}</div></div>')
    (hedef or st).html(govde)


def sinif_rozeti(sinif, ek=None):
    """Renk kareli sınıf rozeti (HTML metni)."""
    ek_metni = f" <small>{html.escape(str(ek))}</small>" if ek is not None else ""
    return (f'<span class="fdm-rozet"><i style="background:{sinif_rengi(sinif)}"></i>'
            f'{html.escape(sinif_adi(sinif))}{ek_metni}</span>')


def sinif_rozetleri(siniflar=None, ekler=None):
    siniflar = siniflar or SINIFLAR
    ekler = ekler or {}
    st.html('<div class="fdm-rozetler">' + "".join(sinif_rozeti(s, ekler.get(s)) for s in siniflar) + "</div>")


def karar_karti(karar, sinif=None, guven=None, adaylar=None, baslik=None, kucuk=False, hedef=None):
    """Karar durumunun sabit görsel dili.

    karar: "kesin" | "emin_degil" | "benzemiyor" (bilinmeyen değer "emin_degil" gibi çizilir).
    adaylar: [(sınıf, olasılık), …] — "emin değil" durumunda iki aday gösterilir.
    """
    karar = karar if karar in stil.KARAR else "emin_degil"
    durum = stil.KARAR[karar]["ad"]
    kenar = ""
    if karar == "kesin":
        ana = html.escape(sinif_adi(sinif, iki_dil=True))
        ek = f"Güven {yuzde(guven, 0)}" if guven is not None else ""
        kenar = f' style="border-left-color:{sinif_rengi(sinif)}"'
    elif karar == "emin_degil":
        ana = "Karar yok"
        aday_metni = " ya da ".join(f"{html.escape(sinif_adi(s))} ({yuzde(p, 0)})" for s, p in (adaylar or [])[:2])
        ek = (f"Olası: {aday_metni}. " if aday_metni else "") + "İnsan kontrolü önerilir."
    else:
        ana = "Karar yok"
        ek = "Görüntü eğitim verisine benzemiyor; model susuyor."
    ust = f"{html.escape(baslik)} · {durum}" if baslik else durum
    govde = (f'<div class="fdm-karar {karar}{" kucuk" if kucuk else ""}"{kenar}><div class="durum">{ust}</div>'
             f'<div class="sinif">{ana}</div><div class="ek">{ek}</div></div>')
    (hedef or st).html(govde)


def olcek_gostergesi(deger, esik, ust_sinir=None, etiket="eşik"):
    """Yatay ölçek: dolu kısım değer, dikey çizgi eşik (OOD uzaklığı gibi)."""
    ust_sinir = ust_sinir or max(deger, esik) * 1.6 or 1.0
    oran = lambda x: max(0.0, min(100.0, 100 * x / ust_sinir))
    renk = stil.IKINCIL if deger > esik else stil.DOGRU
    st.html(f'<div class="fdm-olcek"><div class="yol"></div><div class="dolu" style="width:{oran(deger):.1f}%;background:{renk}"></div>'
            f'<div class="esik" style="left:{oran(esik):.1f}%"><span>{html.escape(etiket)} {tr(esik, 2)}</span></div></div>')


def not_kutusu(metin):
    st.html(f'<div class="fdm-not">{metin}</div>')


def grafik(cizim, yukseklik=None, anahtar=None):
    """Altair grafiğini ortak görünümle basar."""
    if yukseklik:
        cizim = cizim.properties(height=yukseklik)
    st.altair_chart(stil.grafik_ayari(cizim), width="stretch", theme=None, key=anahtar)


def tablo(veri_cercevesi, yuzde_sutunlari=(), oran_sutunlari=(), yukseklik="auto", **ek):
    """Etkileşimli tablo. oran_sutunlari 0–1 arası değerleri ilerleme çubuğu olarak gösterir."""
    ayar = {}
    for sutun in oran_sutunlari:
        ayar[sutun] = st.column_config.ProgressColumn(sutun, min_value=0.0, max_value=1.0, format="%.3f")
    for sutun in yuzde_sutunlari:
        ayar[sutun] = st.column_config.NumberColumn(sutun, format="percent")
    st.dataframe(veri_cercevesi, hide_index=True, width="stretch", height=yukseklik, column_config=ayar, **ek)


# --- Ortak grafikler -------------------------------------------------------------------------

def ga_cubuk(satirlar, x_basligi="Macro-F1", sans=None, renk_alani=None, renk_olcegi=None, yukseklik=None, sirala=False):
    """Yatay çubuk + %95 güven aralığı.

    satirlar: [{"ad", "deger", "alt", "ust", ["renk"]}]; alt/ust None ise aralık çizilmez.
    sans: şans düzeyi (dikey kesik çizgi).
    """
    cerceve = pd.DataFrame(satirlar)
    if cerceve.empty:
        return
    for sutun in ("alt", "ust"):
        if sutun not in cerceve:
            cerceve[sutun] = None
    cerceve["metin"] = [tr(d) for d in cerceve["deger"]]
    cerceve["ga"] = [f"{tr(a)}–{tr(u)}" if pd.notna(a) and pd.notna(u) else "–" for a, u in zip(cerceve["alt"], cerceve["ust"])]
    sira = alt.EncodingSortField("deger", order="descending") if sirala else list(cerceve["ad"])
    y = alt.Y("ad:N", sort=sira, title=None, axis=alt.Axis(labelLimit=330, minExtent=stil.etiket_payi(cerceve["ad"], 330)))
    x = alt.X("deger:Q", title=x_basligi, scale=alt.Scale(domain=[0, 1]),
              axis=alt.Axis(labelExpr=stil.ONDALIK, values=[0, 0.2, 0.4, 0.6, 0.8, 1.0]))
    renk = (alt.Color(f"{renk_alani}:N", scale=renk_olcegi, title=None) if renk_alani else alt.value(stil.BIRINCIL))
    ipucu = [alt.Tooltip("ad:N", title="Yapılandırma"), alt.Tooltip("metin:N", title=x_basligi),
             alt.Tooltip("ga:N", title="%95 GA")]
    taban = alt.Chart(cerceve)
    katmanlar = [taban.mark_bar(size=16, cornerRadiusEnd=2).encode(y=y, x=x, color=renk, tooltip=ipucu)]
    if cerceve["alt"].notna().any():
        katmanlar.append(taban.transform_filter("isValid(datum.alt)").mark_errorbar(color=stil.MUREKKEP, thickness=1.6, ticks=True)
                         .encode(y=y, x=alt.X("alt:Q", title=x_basligi), x2="ust:Q"))
    katmanlar.append(taban.mark_text(align="left", dx=6, color=stil.MUREKKEP, fontSize=12)
                     .encode(y=y, x=alt.X("ust_ya_da_deger:Q"), text="metin:N")
                     .transform_calculate(ust_ya_da_deger="isValid(datum.ust) ? datum.ust : datum.deger"))
    if sans:
        katmanlar.append(alt.Chart(pd.DataFrame({"x": [sans]})).mark_rule(strokeDash=[4, 4], color=stil.IKINCIL).encode(x="x:Q"))
    grafik(alt.layer(*katmanlar), yukseklik or 46 + 30 * len(cerceve))


def karisiklik(matris, siniflar=None, yukseklik=330, anahtar=None):
    """Karışıklık matrisi: hücrede kare sayısı, renk satır yüzdesi (gerçek sınıfın ne kadarı nereye gitti)."""
    siniflar = list(siniflar or SINIFLAR)
    satirlar = []
    for i, gercek in enumerate(siniflar):
        toplam = sum(matris[i]) or 1
        for j, tahmin in enumerate(siniflar[: len(matris[i])]):
            satirlar.append({"Gerçek": sinif_adi(gercek), "Tahmin": sinif_adi(tahmin), "kare": matris[i][j],
                             "oran": matris[i][j] / toplam, "yuzde": yuzde(matris[i][j] / toplam, 0)})
    cerceve = pd.DataFrame(satirlar)
    adlar = [sinif_adi(s) for s in siniflar]
    taban = alt.Chart(cerceve).encode(
        x=alt.X("Tahmin:N", sort=adlar, title="Tahmin", axis=alt.Axis(labelAngle=-90, labelAlign="left", labelBaseline="middle", orient="top", labelLimit=110,
                                                                          minExtent=stil.etiket_payi(adlar, 110))),
        y=alt.Y("Gerçek:N", sort=adlar, title="Gerçek", axis=alt.Axis(minExtent=stil.etiket_payi(adlar, 110))),
        tooltip=["Gerçek:N", "Tahmin:N", alt.Tooltip("kare:Q", title="Kare"), alt.Tooltip("yuzde:N", title="Satır payı")])
    isi = taban.mark_rect(stroke=stil.YUZEY, strokeWidth=2).encode(
        color=alt.Color("oran:Q", scale=alt.Scale(domain=[0, 1], range=["#F4F6F8", stil.BIRINCIL]), legend=None))
    yazi = taban.mark_text(fontSize=14, fontWeight=500).encode(
        text="kare:Q", color=alt.condition("datum.oran > 0.55", alt.value("#FFFFFF"), alt.value(stil.MUREKKEP)))
    grafik(isi + yazi, yukseklik, anahtar)


def sinif_f1_grafigi(seriler, yukseklik=300, baslik="F1"):
    """Sınıf bazlı F1: gruplanmış çubuk. seriler: {seri adı: {sınıf: F1}}."""
    satirlar = [{"Seri": seri, "Sınıf": sinif_adi(s), "F1": degerler.get(s), "metin": tr(degerler.get(s), 2)}
                for seri, degerler in seriler.items() for s in SINIFLAR if degerler and degerler.get(s) is not None]
    if not satirlar:
        return
    cerceve = pd.DataFrame(satirlar)
    cizim = alt.Chart(cerceve).mark_bar(cornerRadiusEnd=2).encode(
        x=alt.X("Sınıf:N", sort=[sinif_adi(s) for s in SINIFLAR], title=None, axis=alt.Axis(labelAngle=0)),
        xOffset=alt.XOffset("Seri:N", sort=list(seriler)),
        y=alt.Y("F1:Q", title=baslik, scale=alt.Scale(domain=[0, 1]), axis=alt.Axis(labelExpr=stil.ONDALIK)),
        color=alt.Color("Sınıf:N", scale=SINIF_OLCEGI, legend=None),
        opacity=alt.Opacity("Seri:N", sort=list(seriler), title=None, legend=alt.Legend(columns=1 if max(map(len, seriler)) > 22 else 3),
                            scale=alt.Scale(domain=list(seriler), range=_opaklik(len(seriler)))),
        tooltip=["Seri:N", "Sınıf:N", alt.Tooltip("metin:N", title="F1")])
    grafik(cizim, yukseklik)


def _opaklik(adet):
    if adet <= 1:
        return [1.0]
    return [round(0.35 + 0.65 * sira / (adet - 1), 2) for sira in range(adet)]


# --- Yapılandırma karşılaştırmaları (gün bazlı özetler) ---------------------------------------

def sinif_secimi(anahtar):
    """5 / 4 sınıf seçimi: (metrik anahtarı, GA anahtarı, şans düzeyi, eksen başlığı)."""
    secim = st.segmented_control("Sınıf sayısı", ["5 sınıf", "4 sınıf"], default="5 sınıf", key=f"sinif_{anahtar}",
                                 label_visibility="collapsed", required=True,
                                 help="4 sınıf: Cracking ve Layer_shifting \"katman kusuru\" olarak birleştirilir.")
    if secim == "4 sınıf":
        return "macro_f1_4", "macro_f1_4_ga", SANS[4], "Macro-F1, 4 sınıf"
    return "macro_f1", "macro_f1_ga", SANS[5], "Macro-F1, 5 sınıf"


def ozet_karsilastirma(ozetler, anahtar, vurgulanan=None):
    """Gün bazlı özet sözlüklerini ({ad: degerlendirme.ozetle çıktısı}) karşılaştırır:
    GA'lı çubuklar, sınıf bazlı F1 ve seçilen yapılandırmanın karışıklık matrisi."""
    ozetler = {ad: ozet for ad, ozet in ozetler.items() if ozet}
    if not ozetler:
        return False
    metrik, ga, sans, eksen = sinif_secimi(anahtar)
    satirlar = []
    for ad, ozet in ozetler.items():
        aralik = ozet.get(ga) or (None, None)
        satirlar.append({"ad": ad, "deger": ozet.get(metrik), "alt": aralik[0], "ust": aralik[1],
                         "renk": "Ana model" if ad == vurgulanan else "Diğer"})
    renkli = vurgulanan in ozetler
    ga_cubuk(satirlar, eksen, sans, renk_alani="renk" if renkli else None,
                   renk_olcegi=alt.Scale(domain=["Ana model", "Diğer"], range=[stil.BIRINCIL, stil.SOLUK]) if renkli else None)
    st.caption("Çubuk: gün bazlı macro-F1 (8 günün katlama dışı tahminleri birleşik). Kıl: %95 bootstrap güven aralığı, "
               "oturumlar yeniden örneklenir. Kesik çizgi: şans düzeyi.")
    sol, sag = st.columns([3, 2], gap="large")
    with sol:
        st.markdown("**Sınıf bazında F1**")
        secilen = list(ozetler)[:4] if len(ozetler) > 4 else list(ozetler)
        if len(ozetler) > 4:
            secilen = st.multiselect("Yapılandırmalar", list(ozetler), default=secilen, key=f"f1_{anahtar}",
                                     label_visibility="collapsed")
        sinif_f1_grafigi({ad: ozetler[ad].get("sinif_f1") for ad in secilen}, 290)
        if len(secilen) > 1:
            st.caption("Çubuk koyuluğu sırayı gösterir: " + " → ".join(secilen) + ".")
    with sag:
        st.markdown("**Karışıklık matrisi**")
        adlar = [ad for ad, ozet in ozetler.items() if ozet.get("karisiklik")]
        if adlar:
            varsayilan = adlar.index(vurgulanan) if vurgulanan in adlar else len(adlar) - 1
            ad = st.selectbox("Yapılandırma", adlar, index=varsayilan, key=f"km_{anahtar}", label_visibility="collapsed")
            karisiklik(ozetler[ad]["karisiklik"], yukseklik=310, anahtar=f"kmg_{anahtar}")
    return True


def fark_grafigi(farklar):
    """Eşleştirilmiş bootstrap farkları. farklar: [(ad, {"5": {...}, "4": {...}})]; her biri fark, alt, ust, p."""
    satirlar = []
    for ad, cift in farklar:
        for sinif_sayisi, kayit in cift.items():
            if kayit:
                satirlar.append({"Karşılaştırma": ad, "Metrik": f"{sinif_sayisi} sınıf", "fark": kayit["fark"],
                                 "alt": kayit["alt"], "ust": kayit["ust"],
                                 "Fark": isaretli(kayit["fark"]), "%95 GA": f"{isaretli(kayit['alt'])} … {isaretli(kayit['ust'])}",
                                 "p": tr(kayit.get("p"))})
    if not satirlar:
        return
    cerceve = pd.DataFrame(satirlar)
    cerceve["etiket"] = cerceve["Karşılaştırma"] + " (" + cerceve["Metrik"] + ")"
    y = alt.Y("etiket:N", sort=list(cerceve["etiket"]), title=None, axis=alt.Axis(labelLimit=420, minExtent=stil.etiket_payi(cerceve["etiket"], 420)))
    ipucu = ["Karşılaştırma", "Metrik", "Fark", "%95 GA", "p"]
    taban = alt.Chart(cerceve)
    renk = alt.condition("datum.alt > 0 || datum.ust < 0", alt.value(stil.BIRINCIL), alt.value(stil.SOLUK))
    cizim = alt.layer(
        alt.Chart(pd.DataFrame({"x": [0]})).mark_rule(color=stil.MUREKKEP).encode(x="x:Q"),
        taban.mark_errorbar(thickness=2.5, ticks=True).encode(
            y=y, x=alt.X("alt:Q", title="Macro-F1 farkı (ikinci − birinci)", axis=alt.Axis(labelExpr=stil.ONDALIK2)),
            x2="ust:Q", color=renk),
        taban.mark_point(size=110, filled=True, opacity=1).encode(y=y, x="fark:Q", color=renk, tooltip=ipucu),
    )
    grafik(cizim, 50 + 34 * len(cerceve))
    st.caption("Eşleştirilmiş bootstrap: iki yöntem aynı oturum örneklemlerinde karşılaştırılır. Aralık sıfırı içeriyorsa "
               "(soluk) fark güvenilir değildir.")
