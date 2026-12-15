"""A10 — Klasik YSA modelleri ve YSA dışı sınıflandırıcılar: aynı girdi, aynı gün bazlı değerlendirme.

Rapor bölümü 11. Ham fotoğraf 3072×2048 piksel; Perceptron, LVQ, Hopfield gibi klasik ağlar bu
boyutta pikselle çalışamaz. İki girdi denenir:
  ozellik : ana modelin girdisi — nesne kırpması → dondurulmuş DINOv2 → 1536 boyut (fdm.ana_model)
  piksel  : aynı nesne kırpmasının 32×32 gri ton ham pikselleri (1024 boyut)
Her katlamada ölçekleme (ve gerekiyorsa PCA) yalnızca eğitim günlerinde öğrenilir; sentetik
katman kayması eğitime eklenir (ana modelle aynı küme); döngü fdm.dogrusal.gun_bazli'dir.
"10 kare oy": aynı baskının son 10 karesinin tahminlerinde çoğunluk oyu.

LVQ1, Kohonen SOM, RBF ağı, PNN, Hopfield ve ADALINE elle yazılmıştır; diğerleri scikit-learn.
Hiperparametreler önceden sabittir. Tek seçim ADALINE öğrenme oranıdır: her katlamada eğitim
günleri içinden ayrılan bir doğrulama günündeki dengeli doğruluğa göre, sabit ızgaradan
(ADALINE_ADAYLARI) seçilir — test gününe bakılmaz (rapor planı, kural 5).

Ara ürünler: ciktilar/katlamalar/a10_klasik/<girdi>_<model>.npz (model başına katlama dışı tahminler).

Kullanım (çalışma klasörü fdm_v2/):  python -m asamalar.a10_klasik_modeller [--hizli] [--yeniden]
"""
import hashlib
import json
import time
from collections import Counter

import numpy as np
from PIL import Image
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression, Perceptron, RidgeClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from fdm import ana_model, asama, ayarlar, degerlendirme, dogrusal, nesne, veri
from fdm.degerlendirme import md_tablo, tr, yuzde

ASAMA = "a10_klasik_modeller"
KATLAMA_KLASORU = "a10_klasik"
TOHUM = ayarlar.TOHUM
SINIF_SAYISI = ayarlar.SINIF_SAYISI
OY_PENCERESI = 10
PIKSEL_BOYUTU = 32
ADALINE_ADAYLARI = (1e-3, 1e-4, 1e-5)   # önceden sabit ızgara
RIDGE_ALFA = 1.0                         # kapalı çözüm için scikit-learn varsayılanı (ayarlanmadı)
YSA, DIGER = "Klasik YSA", "YSA dışı"


def oran_metni(oran):
    """Öğrenme oranı metni: 1e-05 -> "1e-5"."""
    return f"{oran:.0e}".replace("e-0", "e-").replace("e+0", "e")


def kare_uzaklik(a, b):
    """Satırlar arası Öklid uzaklığının karesi: (len(a), len(b))."""
    uzaklik = (a ** 2).sum(1)[:, None] + (b ** 2).sum(1)[None] - 2.0 * (a @ b.T)
    return np.maximum(uzaklik, 0.0)


# --- Elle yazılan klasik ağlar ---------------------------------------------------------------

class Adaline:
    """ADALINE: tek katmanlı doğrusal ağ, Widrow-Hoff (LMS / delta) kuralıyla çevrim içi eğitim.

    Sınıf başına bir doğrusal birim; hedef +1 (kendi sınıfı) / −1 (diğerleri). Her örnekte
    w ← w + η · a · (hedef − w·x) · x; a sınıf dengeleme ağırlığıdır. Ortalama kare hata `sabir`
    epok boyunca `tolerans` kadar iyileşmezse durur. Ağırlıklar taşarsa (ıraksama) eğitim kesilir.
    """

    def __init__(self, ogrenme_orani, epok=200, tolerans=1e-4, sabir=5):
        self.ogrenme_orani, self.epok, self.tolerans, self.sabir = ogrenme_orani, epok, tolerans, sabir

    def fit(self, x, y):
        rng = np.random.default_rng(TOHUM)
        x = np.asarray(x, dtype=np.float64)
        self.classes_ = np.unique(y)
        hedef = np.where(y[:, None] == self.classes_[None], 1.0, -1.0)
        sayim = np.array([(y == c).sum() for c in self.classes_])
        agirlik = (len(y) / (len(self.classes_) * sayim))[np.searchsorted(self.classes_, y)]
        adim = self.ogrenme_orani * agirlik
        self.w = np.zeros((len(self.classes_), x.shape[1]))
        self.b = np.zeros(len(self.classes_))
        self.iraksadi, self.epok_sayisi = False, 0
        en_iyi, bekleme = np.inf, 0
        with np.errstate(over="ignore", invalid="ignore"):
            for _ in range(self.epok):
                kayip = 0.0
                for i in rng.permutation(len(x)):
                    hata = hedef[i] - (self.w @ x[i] + self.b)
                    kayip += agirlik[i] * float(hata @ hata)
                    self.w += adim[i] * hata[:, None] * x[i][None]
                    self.b += adim[i] * hata
                self.epok_sayisi += 1
                if not np.isfinite(kayip) or not np.isfinite(self.w).all():
                    self.iraksadi = True
                    self.w[:], self.b[:] = 0.0, 0.0
                    break
                kayip /= 2 * len(x)
                bekleme = bekleme + 1 if kayip > en_iyi - self.tolerans else 0
                en_iyi = min(en_iyi, kayip)
                if bekleme >= self.sabir:
                    break
        return self

    def predict(self, x):
        return self.classes_[(np.asarray(x, dtype=np.float64) @ self.w.T + self.b).argmax(1)]


class LVQ1:
    """Öğrenmeli vektör nicemleme (Kohonen LVQ1). Sınıf başına k prototip, k-ortalamalarla başlatılır.
    En yakın prototip doğru sınıftaysa örneğe yaklaşır, yanlış sınıftaysa uzaklaşır."""

    def __init__(self, sinif_basina=6, epok=40, ogrenme_orani=0.05):
        self.sinif_basina, self.epok, self.ogrenme_orani = sinif_basina, epok, ogrenme_orani

    def fit(self, x, y):
        rng = np.random.default_rng(TOHUM)
        prototipler, etiketler = [], []
        for sinif in np.unique(y):
            k = min(self.sinif_basina, int((y == sinif).sum()))
            prototipler.append(KMeans(k, n_init=3, random_state=TOHUM).fit(x[y == sinif]).cluster_centers_)
            etiketler += [sinif] * k
        self.w, self.c = np.concatenate(prototipler), np.array(etiketler)
        for epok in range(self.epok):
            oran = self.ogrenme_orani * (1 - epok / self.epok)
            for i in rng.permutation(len(x)):
                j = np.argmin(((self.w - x[i]) ** 2).sum(1))
                isaret = 1 if self.c[j] == y[i] else -1
                self.w[j] += isaret * oran * (x[i] - self.w[j])
        return self

    def predict(self, x):
        return self.c[kare_uzaklik(x, self.w).argmin(1)]


class SOM:
    """Kohonen öz-örgütlemeli harita (denetimsiz). Eğitimden sonra her düğüm, kendisine düşen eğitim
    örneklerinin (sınıf dengeli) çoğunluk sınıfıyla etiketlenir; test örneği en iyi eşleşen düğümün
    sınıfını alır."""

    def __init__(self, satir=12, sutun=12, epok=30):
        self.satir, self.sutun, self.epok = satir, sutun, epok

    def fit(self, x, y):
        rng = np.random.default_rng(TOHUM)
        izgara = np.array([(r, c) for r in range(self.satir) for c in range(self.sutun)], dtype=float)
        self.w = x[rng.choice(len(x), len(izgara), replace=len(x) < len(izgara))].copy()
        toplam, adim = self.epok * len(x), 0
        sigma0, oran0 = max(self.satir, self.sutun) / 2, 0.5
        for _ in range(self.epok):
            for i in rng.permutation(len(x)):
                ilerleme = adim / toplam
                sigma, oran = sigma0 * (0.05 / sigma0) ** ilerleme, oran0 * (0.01 / oran0) ** ilerleme
                kazanan = np.argmin(((self.w - x[i]) ** 2).sum(1))
                komsuluk = np.exp(-((izgara - izgara[kazanan]) ** 2).sum(1) / (2 * sigma ** 2))
                self.w += oran * komsuluk[:, None] * (x[i] - self.w)
                adim += 1
        kazananlar = self._kazanan(x)
        oylar = np.zeros((len(izgara), SINIF_SAYISI))
        agirlik = len(y) / (SINIF_SAYISI * np.maximum(np.bincount(y, minlength=SINIF_SAYISI), 1))
        np.add.at(oylar, (kazananlar, y), agirlik[y])  # sınıf dengesizliği için ağırlıklı oy
        bos = oylar.sum(1) == 0
        self.dugum_etiketi = oylar.argmax(1)
        if bos.any():  # boş düğümler ızgarada en yakın dolu düğümün etiketini alır
            dolu = np.where(~bos)[0]
            for dugum in np.where(bos)[0]:
                self.dugum_etiketi[dugum] = self.dugum_etiketi[dolu[np.argmin(((izgara[dolu] - izgara[dugum]) ** 2).sum(1))]]
        return self

    def _kazanan(self, x):
        return kare_uzaklik(x, self.w).argmin(1)

    def predict(self, x):
        return self.dugum_etiketi[self._kazanan(x)]


class RBFAgi:
    """Radyal tabanlı fonksiyon ağı: k-ortalamalarla merkezler, Gauss gizli katman, doğrusal (softmax) çıktı."""

    def __init__(self, merkez=60):
        self.merkez = merkez

    def _gizli(self, x):
        return np.exp(-kare_uzaklik(x, self.mu) / (2 * self.genislik ** 2))

    def fit(self, x, y):
        self.mu = KMeans(min(self.merkez, len(x)), n_init=3, random_state=TOHUM).fit(x).cluster_centers_
        uzaklik = np.sqrt(kare_uzaklik(self.mu, self.mu))
        self.genislik = np.median(uzaklik[uzaklik > 1e-9])
        self.cikis = LogisticRegression(max_iter=3000, class_weight="balanced").fit(self._gizli(x), y)
        return self

    def predict(self, x):
        return self.cikis.predict(self._gizli(x))


class PNN:
    """Olasılıksal sinir ağı (Specht): örüntü katmanı = her eğitim örneği için Gauss çekirdek,
    toplama katmanı = sınıf başına ortalama, çıktı = en büyük sınıf yoğunluğu."""

    def fit(self, x, y):
        self.x, self.y = x, y
        uzaklik = np.sqrt(kare_uzaklik(x[:200], x[:200]))
        self.sigma = np.median(uzaklik[uzaklik > 1e-9]) / 2
        return self

    def predict(self, x):
        uzaklik = kare_uzaklik(x, self.x)
        cekirdek = np.exp(-(uzaklik - uzaklik.min(1, keepdims=True)) / (2 * self.sigma ** 2))
        puan = np.stack([cekirdek[:, self.y == c].mean(1) if (self.y == c).any() else np.zeros(len(x))
                         for c in range(SINIF_SAYISI)], 1)
        return puan.argmax(1)


class Hopfield:
    """Hopfield ağı (ilişkisel bellek). Her sınıfın ikili (±1) prototipi Hebb kuralıyla saklanır.
    Test örneği ikiliye çevrilip ağa verilir, ağ kararlı duruma ulaşana dek güncellenir; en çok
    benzeyen saklı prototipin sınıfı çıktıdır. Sınıflandırıcı değil bellek modelidir; karşılaştırma içindir."""

    def fit(self, x, y):
        self.sinif = np.array([c for c in range(SINIF_SAYISI) if (y == c).any()])
        self.p = np.stack([np.sign(x[y == c].mean(0) + 1e-9) for c in self.sinif])
        self.w = (self.p.T @ self.p) / x.shape[1]
        np.fill_diagonal(self.w, 0)
        return self

    def predict(self, x):
        durum = np.sign(x + 1e-9)
        for _ in range(20):  # eşzamanlı güncelleme
            yeni = np.sign(durum @ self.w + 1e-9)
            if np.array_equal(yeni, durum):
                break
            durum = yeni
        return self.sinif[(durum @ self.p.T).argmax(1)]


class KapaliCozum:
    """ADALINE'in kayıp fonksiyonunun (en küçük kareler, hedef ±1) kapalı çözümü: ridge regresyon.
    Normal denklemler float32'de kötü koşullu olduğundan çift duyarlıkta çözülür."""

    def fit(self, x, y):
        self.model = RidgeClassifier(alpha=RIDGE_ALFA, class_weight="balanced").fit(np.asarray(x, dtype=np.float64), y)
        return self

    def predict(self, x):
        return self.model.predict(np.asarray(x, dtype=np.float64))


# --- Ölçekleme + PCA + model hattı; doğrulama günüyle seçim ---------------------------------

class Hat:
    """StandardScaler → (isteğe bağlı PCA → isteğe bağlı ilk bileşenin standart sapmasına bölme) → model.

    Hepsi yalnızca fit'e verilen (eğitim günleri) veride öğrenilir. dogrusal.gun_bazli'nin beklediği
    fit / predict / classes_ arayüzünü sunar; olasılık vermez (tahminin one-hot'u kullanılır).
    """

    def __init__(self, kurucu, pca=None, pca_normu=False):
        self.kurucu, self.pca_boyutu, self.pca_normu = kurucu, pca, pca_normu

    def _donustur(self, x):
        x = self.olcekleyici.transform(x)
        if self.pca is not None:
            x = self.pca.transform(x) / self.bolen
        return x

    def fit(self, x, y):
        self.olcekleyici = StandardScaler().fit(x)
        self.pca, self.bolen = None, 1.0
        if self.pca_boyutu:
            boyut = min(self.pca_boyutu, x.shape[1], len(x) - 1)
            self.pca = PCA(boyut, random_state=TOHUM).fit(self.olcekleyici.transform(x))
            if self.pca_normu:
                self.bolen = float(np.sqrt(self.pca.explained_variance_[0]))
        self.model = self.kurucu().fit(self._donustur(x), np.asarray(y, dtype=int))
        self.classes_ = np.unique(y)
        return self

    def predict(self, x):
        return np.asarray(self.model.predict(self._donustur(x)), dtype=int)


class GunleSecilen:
    """Tek bir hiperparametreyi eğitim günleri içinden ayrılan bir doğrulama günüyle seçer.

    Doğrulama günü: eğitim günleri arasında en çok sınıf içeren gün (eşitlikte en çok kare içeren).
    Her aday, o gün (ve o günden üretilen sentetik kareler) çıkarılarak eğitilir; doğrulama günündeki
    dengeli doğruluğu (bulunan sınıfların duyarlılık ortalaması) en yüksek aday seçilir, eşitlikte
    ızgarada sonra gelen (küçük öğrenme oranı). Seçilen adayla tüm eğitim günlerinde yeniden eğitilir.
    """

    gun_ister = True

    def __init__(self, aday_kurucu, adaylar):
        self.aday_kurucu, self.adaylar = aday_kurucu, tuple(adaylar)

    def fit(self, x, y, gunler):
        gunler = np.asarray(gunler).astype(str)
        gercek = np.array([":" not in g and g != "dis" for g in gunler])
        ozet = {g: (len(set(y[gunler == g].tolist())), int((gunler == g).sum())) for g in sorted(set(gunler[gercek].tolist()))}
        self.dogrulama_gunu = max(ozet, key=lambda g: ozet[g])
        dogrulama = gunler == self.dogrulama_gunu
        ic = ~dogrulama & (gunler != f"sentetik:{self.dogrulama_gunu}")
        self.skorlar = {}
        for aday in self.adaylar:
            tahmin = self.aday_kurucu(aday).fit(x[ic], y[ic]).predict(x[dogrulama])
            self.skorlar[aday] = degerlendirme.metrikler(y[dogrulama], tahmin)["dengeli_dogruluk"]
        self.secilen = max(reversed(self.adaylar), key=lambda aday: self.skorlar[aday])
        self.model = self.aday_kurucu(self.secilen).fit(x, y)
        self.classes_ = self.model.classes_
        return self

    def predict(self, x):
        return self.model.predict(x)


# --- Model listesi ---------------------------------------------------------------------------

def adaline_hatti(ogrenme_orani):
    return Hat(lambda: Adaline(ogrenme_orani))


def modeller():
    """[(anahtar, tablo adı, grup, fabrika)] — fabrika argümansız çağrılıp fit/predict sunan model döndürür.
    Hiperparametreler eski betikteki sabit değerlerdir."""
    return [
        ("perceptron", "Perceptron", YSA,
         lambda: Hat(lambda: Perceptron(class_weight="balanced", max_iter=2000, random_state=TOHUM))),
        ("adaline", "ADALINE (LMS)*", YSA, lambda: GunleSecilen(adaline_hatti, ADALINE_ADAYLARI)),
        ("mlp", "MLP (1 gizli katman, 256 nöron, geri yayılım)", YSA,
         lambda: Hat(lambda: MLPClassifier((256,), alpha=1e-2, early_stopping=True, max_iter=500, random_state=TOHUM))),
        ("rbf_agi", "RBF ağı (60 merkez)", YSA, lambda: Hat(RBFAgi, pca=64, pca_normu=True)),
        ("pnn", "PNN (olasılıksal sinir ağı)", YSA, lambda: Hat(PNN, pca=64, pca_normu=True)),
        ("lvq1", "LVQ1 (sınıf başına 6 prototip)", YSA, lambda: Hat(LVQ1, pca=64, pca_normu=True)),
        ("som", "Kohonen SOM (12×12, denetimsiz)", YSA, lambda: Hat(SOM, pca=64, pca_normu=True)),
        ("hopfield", "Hopfield (ilişkisel bellek)", YSA, lambda: Hat(Hopfield, pca=256)),
        ("lojistik", "Lojistik regresyon (ana model)", DIGER,
         lambda: Hat(lambda: LogisticRegression(C=ayarlar.DOGRUSAL_C, max_iter=5000, class_weight="balanced"))),
        ("svm_dogrusal", "SVM, doğrusal", DIGER, lambda: Hat(lambda: SVC(kernel="linear", C=0.01, class_weight="balanced"))),
        ("svm_rbf", "SVM, RBF çekirdek", DIGER, lambda: Hat(lambda: SVC(kernel="rbf", C=1.0, class_weight="balanced"))),
        ("knn", "k-en yakın komşu (k=15)", DIGER, lambda: Hat(lambda: KNeighborsClassifier(15, weights="distance"))),
        ("random_forest", "Random Forest", DIGER,
         lambda: Hat(lambda: RandomForestClassifier(500, class_weight="balanced", n_jobs=-1, random_state=TOHUM))),
        ("naive_bayes", "Gauss Naive Bayes", DIGER, lambda: Hat(GaussianNB, pca=64)),
    ]


PIKSEL_MODELLERI = ("mlp", "lojistik", "svm_rbf", "lvq1", "random_forest")
# Tabloya girmeyen ek ADALINE koşuları (adaline_notu içindir): sabit öğrenme oranları ve kapalı çözüm.
EK_KOSULAR = [
    *((f"adaline_sabit_{oran:g}", f"ADALINE, sabit öğrenme oranı {oran_metni(oran)}", YSA, (lambda oran=oran: adaline_hatti(oran)))
      for oran in ADALINE_ADAYLARI),
    ("adaline_kapali", "En küçük kareler, kapalı çözüm (ridge)", DIGER,
     lambda: Hat(KapaliCozum)),
]


def piksel_ozellikleri(yollar):
    """Nesne kırpmalarının (ya da hazır kırpık dosyaların) 32×32 gri ton pikselleri: (N, 1024), 0–1."""
    satirlar = []
    for yol in yollar:
        with Image.open(yol) as goruntu:
            kucuk = goruntu.convert("L").resize((PIKSEL_BOYUTU, PIKSEL_BOYUTU), Image.Resampling.BILINEAR)
            satirlar.append(np.asarray(kucuk, dtype=np.float32).ravel() / 255)
    return np.stack(satirlar)


# --- Koşu ve önbellek ------------------------------------------------------------------------

def _imza(x, x_s, kaynak_gunler, ornekler):
    ozet = hashlib.md5()
    for parca in (np.ascontiguousarray(x).tobytes(), np.ascontiguousarray(x_s).tobytes(),
                  "|".join(kaynak_gunler.tolist()).encode(), "|".join(veri.goreli(o.yol) for o in ornekler).encode()):
        ozet.update(parca)
    return ozet.hexdigest()


def kos(girdi, anahtar, fabrika, x, x_s, kaynak_gunler, ornekler, imza, hizli, yeniden):
    """Bir modeli gün bazlı koşar; (sonuç sözlüğü, süre, ek bilgi). Tahminler diskte önbelleklenir."""
    dosya = (ayarlar.HIZLI / "katlamalar" if hizli else ayarlar.KATLAMA) / KATLAMA_KLASORU / f"{girdi}_{anahtar}.npz"
    if dosya.exists() and not yeniden:
        kayit = np.load(dosya)
        if str(kayit["imza"]) == imza:
            sonuc = {a: kayit[a] for a in ("y_gercek", "y_tahmin", "olasilik", "gunler", "oturumlar", "katlama")}
            sonuc["yollar"] = np.array([veri.tam_yol(yol) for yol in kayit["yollar"]])
            return sonuc, float(kayit["sure_sn"]), json.loads(str(kayit["ek"]))
    kurulanlar = []

    def kaydeden_fabrika():
        kurulanlar.append(fabrika())
        return kurulanlar[-1]

    basla = time.time()
    sonuc = dogrusal.gun_bazli(x, ornekler, sentetik=(x_s, kaynak_gunler), siniflandirici_fabrikasi=kaydeden_fabrika)
    sure = time.time() - basla
    ek = {}
    if kurulanlar and isinstance(kurulanlar[0], GunleSecilen):
        gunler = sorted(set(sonuc["gunler"].tolist()))
        ek["katlamalar"] = [{"test_gunu": gun, "dogrulama_gunu": m.dogrulama_gunu, "secilen": m.secilen,
                             "dogrulama_skorlari": {f"{a:g}": s for a, s in m.skorlar.items()}}
                            for gun, m in zip(gunler, kurulanlar)]
    iraksayan = sum(bool(getattr(getattr(m, "model", None), "iraksadi", False)) for m in kurulanlar)
    if iraksayan:
        ek["iraksayan_katlama"] = iraksayan
    dosya.parent.mkdir(parents=True, exist_ok=True)
    np.savez(dosya, **{**sonuc, "yollar": np.array([veri.goreli(yol) for yol in sonuc["yollar"]])},
             imza=imza, sure_sn=sure, ek=json.dumps(ek))
    return sonuc, sure, ek


def satir(girdi, anahtar, ad, grup, sonuc, sure, ek):
    """Bir modelin tablo satırı için sayılar."""
    olcum = degerlendirme.metrikler(sonuc["y_gercek"], sonuc["y_tahmin"])
    diziler = ana_model.diziler(sonuc)
    konum = np.concatenate(list(diziler.values()))
    oy = np.concatenate([ana_model.cogunluk_oyu(sonuc["y_tahmin"], dizi, OY_PENCERESI) for dizi in diziler.values()])
    return {"girdi": girdi, "anahtar": anahtar, "model": ad, "grup": grup, "macro_f1": olcum["macro_f1"],
            "dogruluk": olcum["dogruluk"], "sinif_f1": olcum["sinif_f1"],
            "macro_f1_4": degerlendirme.macro_f1(degerlendirme.dort_sinifa_esle(sonuc["y_gercek"]),
                                                 degerlendirme.dort_sinifa_esle(sonuc["y_tahmin"]), 4),
            "oy10_macro_f1": degerlendirme.macro_f1(sonuc["y_gercek"][konum], oy),
            "sure_sn": round(sure, 1), **ek}


def tablo(satirlar, sinif_sutunlari=True):
    sirali = sorted(satirlar, key=lambda s: -s["macro_f1"])
    en_iyi = sirali[0]["macro_f1"]
    govde = []
    for s in sirali:
        kalin = "**" if s["macro_f1"] == en_iyi else ""
        hucreler = [s["model"], s["grup"], f"{kalin}{tr(s['macro_f1'])}{kalin}", yuzde(s["dogruluk"]), tr(s["oy10_macro_f1"])]
        if sinif_sutunlari:
            hucreler += [tr(s["sinif_f1"][sinif], 2) for sinif in ayarlar.SINIFLAR]
        govde.append(hucreler)
    basliklar = ["Model", "Grup", "Macro-F1", "Doğruluk", f"{OY_PENCERESI} kare oy F1"]
    if sinif_sutunlari:
        basliklar += ayarlar.SINIFLAR
    return md_tablo(basliklar, govde, ["l", "l"] + ["r"] * (len(basliklar) - 2))


def adaline_notu(satirlar):
    """ADALINE öğrenme oranı seçimini ve kapalı çözümü anlatan dipnot (Markdown)."""
    kayit = {s["anahtar"]: s for s in satirlar if s["girdi"] == "ozellik"}
    adaline = kayit["adaline"]
    secimler = Counter(k["secilen"] for k in adaline["katlamalar"])
    secim_metni = ", ".join(f"{oran_metni(oran)} ({secimler[oran]} katlama)" for oran in ADALINE_ADAYLARI if secimler[oran])
    sabitler = ", ".join(
        f"{oran_metni(oran)} → {tr(kayit[f'adaline_sabit_{oran:g}']['macro_f1'])}"
        + (" (ıraksadı)" if kayit[f"adaline_sabit_{oran:g}"].get("iraksayan_katlama") else "")
        for oran in ADALINE_ADAYLARI)
    return (
        f"\\* ADALINE öğrenme oranı her katlamada {{{', '.join(oran_metni(a) for a in ADALINE_ADAYLARI)}}} ızgarasından, "
        "eğitim günleri içinden ayrılan bir doğrulama günündeki (en çok sınıf içeren eğitim günü) dengeli doğruluğa "
        f"göre seçildi; test gününe bakılmadı. Seçilen değerler: {secim_metni}; gün bazlı macro-F1 "
        f"**{tr(adaline['macro_f1'])}**. Karşılaştırma için, seçim yapılmadan tüm katlamalarda sabit öğrenme oranıyla: "
        f"{sabitler}. Aynı kayıp fonksiyonunun kapalı çözümü (ridge en küçük kareler, α = {RIDGE_ALFA:g}, önceden sabit): "
        f"{tr(kayit['adaline_kapali']['macro_f1'])}."
    )


def govde(hizli, yeniden):
    ornekler, x = ana_model.ozellikler(hizli)
    x_s, kaynak_gunler, _ = ana_model.sentetik(hizli)
    ciftler = ana_model.sentetik_ciftleri(hizli)
    kirpmalar = nesne.kirpma_onbellegi_hazirla(ornekler, sessiz=True)
    girdiler = {
        "ozellik": (x, x_s),
        "piksel": (piksel_ozellikleri(kirpmalar), piksel_ozellikleri([hedef for _, hedef in ciftler])),
    }
    if yeniden:
        asama.temizle((ayarlar.HIZLI / "katlamalar" if hizli else ayarlar.KATLAMA) / KATLAMA_KLASORU)

    satirlar = []
    for girdi, (ozellikler, sentetikler) in girdiler.items():
        imza = _imza(ozellikler, sentetikler, kaynak_gunler, ornekler)
        liste = modeller() + (EK_KOSULAR if girdi == "ozellik" else [])
        for anahtar, ad, grup, fabrika in liste:
            if girdi == "piksel" and anahtar not in PIKSEL_MODELLERI:
                continue
            sonuc, sure, ek = kos(girdi, anahtar, fabrika, ozellikler, sentetikler, kaynak_gunler, ornekler, imza,
                                  hizli, yeniden)
            satirlar.append(satir(girdi, anahtar, ad, grup, sonuc, sure, ek))
            s = satirlar[-1]
            print(f"{girdi:7s} | {grup:10s} | {ad:46s} F1 {s['macro_f1']:.3f}  doğr. {s['dogruluk']:.3f}  "
                  f"{OY_PENCERESI} kare oy F1 {s['oy10_macro_f1']:.3f}  ({s['sure_sn']} sn)", flush=True)

    ek_anahtarlar = {kosu[0] for kosu in EK_KOSULAR}
    ozellik_satirlari = [s for s in satirlar if s["girdi"] == "ozellik" and s["anahtar"] not in ek_anahtarlar]
    piksel_satirlari = [s for s in satirlar if s["girdi"] == "piksel"]
    for s in piksel_satirlari:
        s["model"] = s["model"].replace(" (ana model)", "").replace("*", "")

    ayar = {
        "girdiler": {"ozellik": f"DINOv2 nesne kırpma ({x.shape[1]} boyut)",
                     "piksel": f"{PIKSEL_BOYUTU}×{PIKSEL_BOYUTU} gri ton nesne kırpması ({PIKSEL_BOYUTU ** 2} boyut)"},
        "ozellik_etiketi": ana_model.ozellik_etiketi(hizli), "sentetik_etiketi": ana_model.sentetik_etiketi(hizli),
        "sentetik_kare": int(len(x_s)), "kare": len(ornekler), "oy_penceresi": OY_PENCERESI,
        "adaline_adaylari": list(ADALINE_ADAYLARI), "adaline_secim": "eğitim günleri içinden doğrulama günü, dengeli doğruluk",
        "ridge_alfa": RIDGE_ALFA, "piksel_modelleri": list(PIKSEL_MODELLERI),
    }
    kayit = {s["anahtar"]: s for s in satirlar if s["girdi"] == "ozellik"}
    sonuc = {"modeller": satirlar, "adaline": kayit["adaline"]}
    rapor = {
        "tablo": tablo(ozellik_satirlari),
        "piksel_tablosu": tablo(piksel_satirlari, sinif_sutunlari=False),
        "adaline_notu": adaline_notu(satirlar),
        "macro_f1_lojistik": tr(kayit["lojistik"]["macro_f1"]),
        "macro_f1_adaline": tr(kayit["adaline"]["macro_f1"]),
        "ozellik_araligi": f"{tr(min(s['macro_f1'] for s in ozellik_satirlari), 2)}–{tr(max(s['macro_f1'] for s in ozellik_satirlari), 2)}",
        "piksel_araligi": f"{tr(min(s['macro_f1'] for s in piksel_satirlari), 2)}–{tr(max(s['macro_f1'] for s in piksel_satirlari), 2)}",
    }
    return ayar, sonuc, rapor


if __name__ == "__main__":
    asama.calistir(ASAMA, govde, "Klasik YSA modelleri ve YSA dışı yöntemler: DINOv2 özelliği ve ham piksel, gün bazlı")
