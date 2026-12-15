"""Son modelle tahmin: arayüzün ve canlı izlemenin tek tahmin yolu.

Yol: orijinal fotoğraf -> nesne kutusu (fdm.nesne) -> nesne kırpması (448 px) -> 336×336 ->
dondurulmuş DINOv2 özelliği (1536) -> ölçekleyici + lojistik regresyon -> olasılıklar;
yanında kosinüs kNN dağılım dışı dedektörü ("eğitim verisine benzemiyor").

Modeller A16 tarafından üretilir (python -m asamalar.a16_son_model):
    ciktilar/agirliklar/ana_model.joblib       5 sınıf; ana test kümesi eğitimde yok
    ciktilar/agirliklar/kusursuz_model.joblib  6 sınıf (+ nimbus Kusursuz), deneysel
Paket (joblib sözlüğü): "olcekleyici" (StandardScaler), "siniflandirici" (LogisticRegression),
"siniflar" (ad listesi; sütun sırası), "ood" (fdm.ood.KnnOOD), "ood_esigi" (float), "kunye" (sözlük).

Karar kuralı (Tahmin.karar):
    "benzemiyor"  dedektör açık ve uzaklık > eşik: kare eğitim verisine benzemiyor, karar verilmez
    "emin_degil"  en yüksek olasılık < esik (varsayılan 0,70)
    "kesin"       diğer durumlar

API
    MODELLER                         ad -> {"baslik", "dosya", "deneysel"}
    modeller()                       [{"ad", "baslik", "deneysel", "hazir"}]
    model_yolu(ad, hizli=False)      joblib dosyasının yolu
    yukle(ad="ana", hizli=False)     paket (süreç içinde önbellekli; dosya değişirse yeniden okunur)
    tahmin(goruntu, model="ana", esik=0.70, ood=True)              -> Tahmin
    ozellikten(ozellik, model="ana", esik=0.70, ood=True, kutu=None, kirpma=None) -> Tahmin
    Izleyici(model="ana", pencere=10, esik=0.70, ardisik=3, ood=True)   baskı izleme
    kutu_ciz(orijinal, kutu, genislik=1200)                         -> PIL önizleme
`model` her yerde bir ad ("ana", "kusursuz") ya da doğrudan yüklenmiş bir paket sözlüğü olabilir.
"""
from collections import deque
from dataclasses import dataclass, field

import numpy as np
from PIL import Image, ImageDraw

from . import ayarlar

ESIK = 0.70
MODELLER = {
    "ana": {"baslik": "DINOv2 + nesne kırpma + sentetik kayma (5 sınıf)", "dosya": "ana_model.joblib",
            "deneysel": False},
    "kusursuz": {"baslik": "DINOv2 + Kusursuz sınıfı (6 sınıf, deneysel)", "dosya": "kusursuz_model.joblib",
                 "deneysel": True},
}
KARARLAR = ("kesin", "emin_degil", "benzemiyor")
KUSUR_OLMAYAN = ("Kusursuz",)   # bu sınıflar için baskı izlemede uyarı verilmez
_paketler = {}


def model_yolu(ad="ana", hizli=False):
    """Model dosyasının yolu: ciktilar/agirliklar/<dosya> (hızlı kipte ciktilar/hizli/agirliklar/)."""
    if ad not in MODELLER:
        raise KeyError(f"Bilinmeyen model '{ad}'. Seçenekler: {', '.join(MODELLER)}")
    return (ayarlar.HIZLI / "agirliklar" if hizli else ayarlar.AGIRLIK) / MODELLER[ad]["dosya"]


def modeller():
    """Tanımlı modeller: [{"ad", "baslik", "deneysel", "hazir"}]; hazir = dosyası diskte var."""
    return [{"ad": ad, "baslik": bilgi["baslik"], "deneysel": bilgi["deneysel"], "hazir": model_yolu(ad).exists()}
            for ad, bilgi in MODELLER.items()]


def yukle(ad="ana", hizli=False):
    """Model paketini yükler (sözlük; anahtarlar modül belgesinde). Süreç içinde önbelleklidir;
    dosya yeniden üretilirse (değişiklik zamanı) baştan okunur. Dosya yoksa FileNotFoundError."""
    import joblib

    yol = model_yolu(ad, hizli)
    if not yol.exists():
        raise FileNotFoundError(f"Model dosyası yok: {yol}. Önce: python -m asamalar.a16_son_model")
    damga = yol.stat().st_mtime_ns
    kayit = _paketler.get(str(yol))
    if kayit is None or kayit[0] != damga:
        kayit = (damga, joblib.load(yol))
        _paketler[str(yol)] = kayit
    return kayit[1]


def _paket(model):
    return yukle(model) if isinstance(model, str) else model


@dataclass
class Tahmin:
    """Tek bir karenin tahmini."""

    olasilik: dict            # sınıf adı -> olasılık (5 ya da 6 sınıf; modelin sınıf sırasıyla)
    sinif: str                # en olası sınıf
    guven: float              # en olası sınıfın olasılığı
    karar: str                # "kesin" | "emin_degil" | "benzemiyor"
    adaylar: list             # en olası iki sınıf: [(ad, olasılık), (ad, olasılık)]
    ood_uzaklik: float        # en yakın 10 eğitim karesine ortalama kosinüs uzaklığı (dedektör yoksa nan)
    ood_esik: float           # dedektörün kabul eşiği (yoksa nan)
    kutu: tuple | None = None            # nesne kutusu (sol, üst, sağ, alt), orijinal piksel
    kirpma: Image.Image | None = None    # modele giren nesne kırpması (448 px)
    ozellik: np.ndarray = field(default=None, repr=False)   # (D,) DINOv2 özelliği

    @property
    def benzemiyor(self):
        """Dedektör uzaklığı eşiğin üstünde mi (ood=False ile çağrılsa bile hesaplanır)."""
        return bool(self.ood_uzaklik > self.ood_esik)


def olasiliklar(ozellikler, model="ana"):
    """(N, D) özellik -> (N, sınıf) olasılık; sütunlar paket["siniflar"] sırasındadır."""
    paket = _paket(model)
    x = np.atleast_2d(np.asarray(ozellikler, dtype=np.float32))
    ham = paket["siniflandirici"].predict_proba(paket["olcekleyici"].transform(x))
    cikti = np.zeros((len(x), len(paket["siniflar"])), dtype=np.float64)
    cikti[:, np.asarray(paket["siniflandirici"].classes_, dtype=int)] = ham
    return cikti


def uzakliklar(ozellikler, model="ana"):
    """(N, D) özellik -> (N,) dağılım dışı uzaklığı (paketin kNN dedektörü)."""
    paket = _paket(model)
    return paket["ood"].uzaklik(np.atleast_2d(np.asarray(ozellikler, dtype=np.float32)))


def karar_ver(guven, uzaklik, ood_esigi, esik=ESIK, ood=True):
    """Karar kuralı: "benzemiyor" (dedektör) > "emin_degil" (güven < eşik) > "kesin"."""
    if ood and np.isfinite(uzaklik) and uzaklik > ood_esigi:
        return "benzemiyor"
    return "kesin" if guven >= esik else "emin_degil"


def ozellikten(ozellik, model="ana", esik=ESIK, ood=True, kutu=None, kirpma=None):
    """Hazır DINOv2 özelliğinden (D,) Tahmin kurar. kutu ve kirpma yalnızca sonuca aktarılır."""
    paket = _paket(model)
    ozellik = np.asarray(ozellik, dtype=np.float32).reshape(-1)
    olasilik = olasiliklar(ozellik, paket)[0]
    siniflar = list(paket["siniflar"])
    sira = np.argsort(-olasilik, kind="stable")
    dedektor, ood_esigi = paket.get("ood"), paket.get("ood_esigi")
    uzaklik = float(dedektor.uzaklik(ozellik[None])[0]) if dedektor is not None else float("nan")
    ood_esigi = float(ood_esigi) if ood_esigi is not None else float("nan")
    guven = float(olasilik[sira[0]])
    return Tahmin(
        olasilik={ad: float(p) for ad, p in zip(siniflar, olasilik)},
        sinif=siniflar[sira[0]],
        guven=guven,
        karar=karar_ver(guven, uzaklik, ood_esigi, esik, ood),
        adaylar=[(siniflar[i], float(olasilik[i])) for i in sira[:2]],
        ood_uzaklik=uzaklik,
        ood_esik=ood_esigi,
        kutu=None if kutu is None else tuple(int(k) for k in kutu),
        kirpma=kirpma,
        ozellik=ozellik,
    )


def hazirla(goruntu):
    """Orijinal fotoğraf (PIL) -> (kutu, kırpma, özellik): nesne kutusu, 448 px nesne kırpması ve
    (D,) DINOv2 özelliği. Model seçiminden bağımsızdır; iki model aynı özelliği kullanır."""
    from . import nesne, ozellik

    orijinal = goruntu.convert("RGB")
    kutu = nesne.nesne_kutusu(orijinal)
    kirpma = nesne.nesne_kirpmasi(orijinal, kutu=kutu)
    girdi = kirpma.resize(ayarlar.DINO_OBJE_BOYUTU[::-1], Image.Resampling.BICUBIC)
    return kutu, kirpma, ozellik.goruntulerden([girdi])[0]


def tahmin(goruntu, model="ana", esik=ESIK, ood=True):
    """Tek bir fotoğrafın (PIL) tahmini: nesne kırpma -> DINOv2 -> model + dağılım dışı dedektörü."""
    kutu, kirpma, ozellik = hazirla(goruntu)
    return ozellikten(ozellik, model, esik, ood, kutu=kutu, kirpma=kirpma)


class Izleyici:
    """Baskı izleme: kareler geldikçe son `pencere` karenin olasılık ortalamasıyla karar verir.

    Her karede (ekle):
      1. Tek kare tahmini (Tahmin). Kare "benzemiyor" ise pencereye ALINMAZ, ardışık sayaç sıfırlanır.
      2. Pencere ortalaması; en yüksek ortalama olasılık eşiğin altındaysa "emin_degil".
      3. Aynı kusur art arda `ardisik` karede kesinleşirse uyarı verilir — her kusur için bir kez
         (karar başka bir kusura dönüp kesinleşirse o kusur için yeniden). "Kusursuz" uyarı vermez.
    """

    def __init__(self, model="ana", pencere=10, esik=ESIK, ardisik=3, ood=True):
        self.model, self.pencere, self.esik, self.ardisik, self.ood = model, int(pencere), float(esik), int(ardisik), ood
        self.paket = _paket(model)
        self.siniflar = list(self.paket["siniflar"])
        self.sifirla()

    def sifirla(self):
        """Yeni baskı: pencereyi, sayaçları ve uyarı durumunu temizler."""
        self.kare = 0
        self._pencere = deque(maxlen=self.pencere)
        self._seri_sinifi, self._seri = None, 0
        self._son_uyari = None
        self.uyarilar = []      # [(kare numarası, sınıf adı)]

    def ekle(self, goruntu):
        """Yeni kare: PIL görüntü ya da önceden hesaplanmış Tahmin. Döner:

        {"kare": 1'den başlayan sıra, "tek": Tahmin, "pencere_olasilik": {sınıf: ortalama olasılık},
         "pencere_sinif": ad | None, "pencere_guven": float, "pencere_karar": "kesin" | "emin_degil" |
         "benzemiyor", "pencere_kare": penceredeki kare sayısı, "uyari": sınıf adı | None}
        Kare "benzemiyor" ise pencere_karar "benzemiyor" olur; pencere_olasilik önceki karelerin
        ortalaması olarak kalır (pencere boşsa hepsi 0, pencere_sinif None).
        """
        tek = goruntu if isinstance(goruntu, Tahmin) else tahmin(goruntu, self.paket, self.esik, self.ood)
        self.kare += 1
        uyari = None
        disarida = self.ood and tek.benzemiyor
        if disarida:
            self._seri_sinifi, self._seri = None, 0
        else:
            self._pencere.append(np.array([tek.olasilik[ad] for ad in self.siniflar], dtype=np.float64))
        if self._pencere:
            ortalama = np.mean(self._pencere, axis=0)
            sinif, guven = self.siniflar[int(ortalama.argmax())], float(ortalama.max())
        else:
            ortalama, sinif, guven = np.zeros(len(self.siniflar)), None, 0.0
        if disarida:
            karar = "benzemiyor"
        else:
            karar = "kesin" if guven >= self.esik else "emin_degil"
            kesin_sinif = sinif if karar == "kesin" else None
            if kesin_sinif == self._seri_sinifi:
                self._seri += 1
            else:
                self._seri_sinifi, self._seri = kesin_sinif, 1
            if (kesin_sinif is not None and kesin_sinif not in KUSUR_OLMAYAN and self._seri >= self.ardisik
                    and self._son_uyari != kesin_sinif):
                self._son_uyari = uyari = kesin_sinif
                self.uyarilar.append((self.kare, kesin_sinif))
        return {"kare": self.kare, "tek": tek, "pencere_olasilik": dict(zip(self.siniflar, ortalama.tolist())),
                "pencere_sinif": sinif, "pencere_guven": guven, "pencere_karar": karar,
                "pencere_kare": len(self._pencere), "uyari": uyari}


def kutu_ciz(orijinal, kutu, genislik=1200):
    """Nesne kutusu çizilmiş önizleme (PIL RGB); en fazla `genislik` piksel genişliğe küçültülür."""
    goruntu = orijinal.convert("RGB")
    olcek = min(1.0, genislik / goruntu.width)
    if olcek < 1.0:
        goruntu = goruntu.resize((round(goruntu.width * olcek), round(goruntu.height * olcek)), Image.Resampling.LANCZOS)
    if kutu is not None:
        sol, ust, sag, alt = (round(k * olcek) for k in kutu)
        kalinlik = max(3, goruntu.width // 250)
        cizim = ImageDraw.Draw(goruntu)
        cizim.rectangle((sol, ust, max(sol, sag - 1), max(ust, alt - 1)), outline=(255, 255, 255), width=kalinlik + 2)
        cizim.rectangle((sol + 1, ust + 1, max(sol, sag - 2), max(ust, alt - 2)), outline=(230, 60, 40), width=kalinlik)
    return goruntu
