"""Doğrusal sınıflandırıcı ve gün bazlı "bir günü dışarıda bırak" döngüsü (katlama dışı tahminler).

Varsayılan sınıflandırıcı: StandardScaler + LogisticRegression(C=DOGRUSAL_C, sınıf dengeli).
`gun_bazli` özellik matrisi üzerinde çalışır; aynı döngü `siniflandirici_fabrikasi` ile klasik
modeller için de kullanılır.
"""
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from . import ayarlar, sentetik as _sentetik


def siniflandirici(C=ayarlar.DOGRUSAL_C):
    """Eğitilmemiş varsayılan model (ölçekleyici + lojistik regresyon)."""
    return make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=5000, class_weight="balanced"))


def egit(x, y, siniflandirici_fabrikasi=None):
    """Modeli kurup eğitir; eğitilmiş modeli döndürür (joblib ile kaydedilebilir)."""
    return (siniflandirici_fabrikasi or siniflandirici)().fit(x, y)


def olasiliklar(model, x, sinif_sayisi):
    """(N, sinif_sayisi) olasılık; sütun = etiket. predict_proba yoksa tahminin one-hot'u."""
    cikti = np.zeros((len(x), sinif_sayisi), dtype=np.float32)
    if hasattr(model, "predict_proba"):
        cikti[:, np.asarray(model.classes_, dtype=int)] = model.predict_proba(x)
    else:
        cikti[np.arange(len(x)), np.asarray(model.predict(x), dtype=int)] = 1.0
    return cikti


def gun_bazli(ozellikler, ornekler, ek_egitim=None, sentetik=None, siniflandirici_fabrikasi=None):
    """Her çekim günü sırayla teste ayrılır; tüm günlerin katlama dışı tahminleri birleştirilir.

    ozellikler: (N, D), `ornekler` (Ornek listesi) ile aynı sırada.
    ek_egitim: (X, y) — dış veri; hiçbir test gününe ait değildir, her katlamada eğitime girer.
        y'de 5'ten büyük etiket (ör. 5 = Kusursuz) olabilir; olasılık sütunları buna göre genişler.
    sentetik: (X, kaynak_gunler) ya da (X, kaynak_gunler, y) — kaynağı test gününden olan
        sentetik örnekler o katlamada eğitime alınmaz; y verilmezse hepsi Layer_shifting'dir.
    siniflandirici_fabrikasi: argümansız çağrılıp fit(X, y) / predict(X) (ve varsa predict_proba,
        classes_) sunan bir model döndürür. Ham özellikleri alır; ölçekleme gerekiyorsa kendi içinde yapmalıdır.
        Modelin `gun_ister = True` özniteliği varsa fit(X, y, gunler=g) çağrılır: g her eğitim satırının
        çekim günüdür (sentetik satırlarda "sentetik:<kaynak günü>", dış veride "dis"). Böylece model kendi
        hiperparametresini eğitim günleri içinden ayırdığı bir doğrulama günüyle seçebilir (test gününe bakmadan).
    Döner (kareler gün sırasıyla; numpy dizileri): y_gercek, y_tahmin, olasilik (N × sınıf),
    yollar, gunler, oturumlar, katlama.
    """
    ozellikler = np.asarray(ozellikler)
    etiketler = np.array([o.etiket for o in ornekler])
    gunler = np.array([o.gun for o in ornekler])
    ek_x, ek_y = (np.asarray(ek_egitim[0]), np.asarray(ek_egitim[1], dtype=int)) if ek_egitim is not None \
        else (np.zeros((0, ozellikler.shape[1])), np.array([], dtype=int))
    if sentetik is not None:
        s_x, s_gun = np.asarray(sentetik[0]), np.asarray(sentetik[1])
        s_y = np.asarray(sentetik[2], dtype=int) if len(sentetik) > 2 else np.full(len(s_x), _sentetik.KAYMA_ETIKETI)
    else:
        s_x, s_gun, s_y = np.zeros((0, ozellikler.shape[1])), np.array([]), np.array([], dtype=int)
    sinif_sayisi = int(max([ayarlar.SINIF_SAYISI - 1, *ek_y.tolist(), *s_y.tolist()])) + 1

    parcalar = {anahtar: [] for anahtar in ("y_gercek", "y_tahmin", "olasilik", "konum", "katlama")}
    for numara, gun in enumerate(sorted(set(gunler.tolist())), start=1):
        test = gunler == gun
        tut = s_gun != gun
        # Boş parçalar birleştirmeye katılmaz: özelliklerin veri tipi (float32) korunur.
        x = np.concatenate([p for p in (ozellikler[~test], s_x[tut], ek_x) if len(p)])
        y = np.concatenate([etiketler[~test], s_y[tut], ek_y])
        model = (siniflandirici_fabrikasi or siniflandirici)()
        if getattr(model, "gun_ister", False):
            satir_gunleri = np.concatenate([gunler[~test], [f"sentetik:{g}" for g in s_gun[tut]], ["dis"] * len(ek_x)])
            model.fit(x, y, gunler=satir_gunleri)
        else:
            model.fit(x, y)
        olasilik = olasiliklar(model, ozellikler[test], sinif_sayisi)
        parcalar["y_gercek"].append(etiketler[test])
        parcalar["y_tahmin"].append(np.asarray(model.predict(ozellikler[test]), dtype=int))
        parcalar["olasilik"].append(olasilik)
        parcalar["konum"].append(np.where(test)[0])
        parcalar["katlama"].append(np.full(int(test.sum()), numara))
    konum = np.concatenate(parcalar["konum"])
    return {
        "y_gercek": np.concatenate(parcalar["y_gercek"]),
        "y_tahmin": np.concatenate(parcalar["y_tahmin"]),
        "olasilik": np.concatenate(parcalar["olasilik"]),
        "yollar": np.array([ornekler[i].yol for i in konum]),
        "gunler": gunler[konum],
        "oturumlar": np.array([ornekler[i].oturum for i in konum]),
        "katlama": np.concatenate(parcalar["katlama"]),
    }
