"""FDM baskı kusuru sınıflandırma arayüzü (giriş noktası).

Çalıştırma (fdm_v2/ klasöründen ya da depo kökünden):
    streamlit run arayuz/uygulama.py

Sayfalar `sayfalar/` altındadır; ortak altyapı `ortak.py`, görsel dil `stil.py`, model sarmalayıcıları
`model.py`. Tema `fdm_v2/.streamlit/config.toml` dosyasındadır; uygulama başka bir klasörden
başlatılırsa (Streamlit o dosyayı kendiliğinden okumaz) tema buradan yüklenir.
"""
import tomllib
from pathlib import Path

import streamlit as st

ARAYUZ = Path(__file__).resolve().parent
TEMA_DOSYASI = ARAYUZ.parent / ".streamlit" / "config.toml"


def _tema_secenekleri(bolum, on_ek="theme"):
    for anahtar, deger in bolum.items():
        if isinstance(deger, dict):
            yield from _tema_secenekleri(deger, f"{on_ek}.{anahtar}")
        else:
            yield f"{on_ek}.{anahtar}", deger


def temayi_yukle():
    """Çalışma klasörü fdm_v2/ değilse temayı config.toml'dan uygular (bir kez, ardından yeniden çizer)."""
    if not TEMA_DOSYASI.exists():
        return
    tema = tomllib.loads(TEMA_DOSYASI.read_text(encoding="utf-8")).get("theme", {})
    if not tema or st.get_option("theme.backgroundColor") == tema.get("backgroundColor"):
        return
    for secenek, deger in _tema_secenekleri(tema):
        try:
            st._config.set_option(secenek, deger)
        except Exception:  # bu Streamlit sürümünde olmayan seçenek
            pass
    st.rerun()


st.set_page_config(page_title="FDM baskı kusuru sınıflandırma", page_icon=":material/view_in_ar:", layout="wide",
                   initial_sidebar_state="expanded")
temayi_yukle()

# İlk çalıştırmada ortak -> fdm, PyTorch ve torchvision'ı yükler (~10-20 sn). Bu sürede sayfa yalnızca
# gri zemin gösterirdi; bekleme mesajı koyuyoruz. Sonraki çalıştırmalarda modüller bellekte olduğu için atlanır.
import sys  # noqa: E402

_bekleme = st.empty()
if "ortak" not in sys.modules:
    _bekleme.info("Arayüz hazırlanıyor… İlk açılışta PyTorch yüklendiği için 10–20 saniye sürebilir.",
                  icon=":material/hourglass_top:")

import ortak  # noqa: E402  (fdm paketini yola ekler)
import stil  # noqa: E402

_bekleme.empty()
stil.uygula()

# "Hikâye" sunumla aynı sıradadır; bir sonuç yalnızca bulunduğu bölümde gösterilir.
SAYFALAR = {
    "Hikâye": [
        st.Page("sayfalar/veri_seti.py", title="1. Veri seti", icon=":material/photo_library:", default=True),
        st.Page("sayfalar/ilk_testler.py", title="2. İlk testler", icon=":material/science:"),
        st.Page("sayfalar/sorunlar.py", title="3. Sorunları çözmek", icon=":material/troubleshoot:"),
        st.Page("sayfalar/sonuc.py", title="4. Ne elde ettik?", icon=":material/flag:"),
        st.Page("sayfalar/dis_veri.py", title="5. İndirdiğimiz verilerle test", icon=":material/travel_explore:"),
        st.Page("sayfalar/fayda.py", title="6. Ne işe yarar?", icon=":material/lightbulb:"),
    ],
    "Araç": [
        st.Page("sayfalar/tahmin.py", title="Tahmin", icon=":material/center_focus_strong:"),
        st.Page("sayfalar/izleme.py", title="Baskı izleme", icon=":material/monitoring:"),
    ],
    "Başvuru": [
        st.Page("sayfalar/deneyler.py", title="Tüm aşamalar", icon=":material/list_alt:"),
        st.Page("sayfalar/hakkinda.py", title="Hakkında ve yeniden üretim", icon=":material/build:"),
    ],
}

with st.sidebar:
    st.html('<div class="fdm-kenar">FDM baskı kusuru sınıflandırma<small>Yapay Sinir Ağları dersi projesi</small></div>')

sayfa = st.navigation(SAYFALAR, expanded=True)

with st.sidebar:
    hazir = sum(ortak.sonuc(asama.kisa) is not None for asama in ortak.ASAMALAR)
    if hazir < len(ortak.ASAMALAR):
        st.progress(hazir / len(ortak.ASAMALAR), text=f"{hazir} / {len(ortak.ASAMALAR)} aşamanın sonucu hazır")

sayfa.run()
