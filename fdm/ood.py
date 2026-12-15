"""Dağılım dışı (OOD) dedektörleri: görüntü eğitim verisine benzemiyorsa model karar vermez.

Dedektörler DINOv2 özellikleri üzerinde çalışır ve joblib ile kaydedilebilir (sınıflar bu
modülde tanımlı olduğu için arayüzde de yüklenir). Kullanım: `fit(X)` ile referans kümesi,
`uzaklik(X)` ile kare başına uzaklık; eşik referansın katlama dışı uzaklıklarının bir yüzdeliğidir.
"""
import numpy as np
from sklearn.covariance import LedoitWolf
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

from . import ayarlar


class KnnOOD:
    """Kosinüs kNN: en benzer k eğitim karesine ortalama kosinüs uzaklığı."""

    def __init__(self, k=ayarlar.OOD_K):
        self.k = k

    def fit(self, x):
        x = np.asarray(x, dtype=np.float32)
        self.referans = x / np.linalg.norm(x, axis=1, keepdims=True)
        return self

    def uzaklik(self, x):
        x = np.asarray(x, dtype=np.float32)
        x = x / np.linalg.norm(x, axis=1, keepdims=True)
        return 1 - np.sort(x @ self.referans.T, axis=1)[:, -self.k:].mean(axis=1)


class MahalanobisOOD:
    """PCA (64 bileşen) + Ledoit-Wolf kovaryansıyla Mahalanobis uzaklığı (karşılaştırma dedektörü)."""

    def __init__(self, bilesen=64):
        self.bilesen = bilesen

    def fit(self, x):
        self.olcekleyici = StandardScaler().fit(x)
        self.pca = PCA(self.bilesen, random_state=ayarlar.TOHUM).fit(self.olcekleyici.transform(x))
        self.kovaryans = LedoitWolf().fit(self.pca.transform(self.olcekleyici.transform(x)))
        return self

    def uzaklik(self, x):
        return np.sqrt(self.kovaryans.mahalanobis(self.pca.transform(self.olcekleyici.transform(x))))


def esik(uzakliklar, yuzdelik=0.95):
    """Kabul eşiği: (tercihen katlama dışı) referans uzaklıklarının verilen yüzdeliği."""
    return float(np.quantile(np.asarray(uzakliklar), yuzdelik))


def gun_bazli_uzaklik(ozellikler, gunler, ek_referans=None, dedektor=KnnOOD):
    """Katlama dışı uzaklıklar: her kare, kendi çekim günü DIŞINDAKİ karelerle kurulan dedektöre sorulur.

    ozellikler: (N, D); gunler: (N,) çekim günleri. ek_referans: (M, D) dış kareler — her katlamada
    referansa eklenir (6 sınıflı modelin dedektörü). dedektor: argümansız kurulan sınıf (KnnOOD,
    MahalanobisOOD). Döner: (N,) uzaklık, girişle aynı sırada. Yeni bir çekim gününde bizim karelerin
    ne kadar "uzak" görüneceğinin dürüst ölçüsüdür; kabul eşiği bunun yüzdeliğinden alınır (bkz. esik).
    """
    ozellikler, gunler = np.asarray(ozellikler), np.asarray(gunler)
    uzakliklar = np.zeros(len(ozellikler), dtype=np.float64)
    for gun in sorted(set(gunler.tolist())):
        test = gunler == gun
        referans = ozellikler[~test]
        if ek_referans is not None and len(ek_referans):
            referans = np.concatenate([referans, np.asarray(ek_referans)])
        uzakliklar[test] = dedektor().fit(referans).uzaklik(ozellikler[test])
    return uzakliklar
