"""Ana model: DINOv2-base nesne kırpma özellikleri + sentetik katman kayması ("ana" varyantı)
+ lojistik regresyon. Bu yapılandırmanın tek doğruluk kaynağı.

Aşamalar (a09–a14), dış veri deneyleri ve arayüz aynı özellikleri, aynı sentetik kümeyi ve aynı
gün bazlı katlama dışı olasılıkları buradan alır; hiçbiri kendi kopyasını kurmaz.

Sabitler
    OZELLIK_ETIKETI  = "dinov2_obje"   ciktilar/ozellikler/dinov2_obje.npz   (1.895 × 1536)
    SENTETIK_ETIKETI = "sentetik_ana"  ciktilar/ozellikler/sentetik_ana.npz  (sentetik kareler)
                                       görüntüler: ciktilar/onbellek/sentetik_ana/
    KATLAMA_ADI      = "ana_model"     ciktilar/katlamalar/ana_model.npz + ana_model.json
    ESIK             = 0.70            "emin değilim" eşiği (önceden sabit)
    KARE_ARALIGI_DK  = 0.5             kamera ~30 saniyede bir kare verir
    BUYUK_EKI        = "_large"        DINOv2-large özellik etiketlerinin son eki
Hızlı kipte (hizli=True) tüm etiketler "hizli_" öneki alır, katlama dosyaları
ciktilar/hizli/katlamalar/ altına yazılır; gerçek ara ürünlere dokunulmaz.

Fonksiyonlar
    ornek_listesi(hizli=False)                         -> list[Ornek]
    ozellikler(hizli=False, dino=…, yeniden=False)     -> (ornekler, X)
    sentetik(hizli=False, varyant="ana", dino=…, yeniden=False)
                                                       -> (X_s, kaynak_gunler, kaynak_ornekler)
    sentetik_ciftleri(hizli=False, varyant="ana")      -> [(kaynak Ornek, sentetik dosya yolu)]
    gun_bazli(hizli=False, ek_egitim=None, siniflandirici_fabrikasi=None, sentetikli=True)
                                                       -> sonuç sözlüğü (önbelleksiz)
    katlama_disi(hizli=False, yeniden=False)           -> sonuç sözlüğü (diskte önbellekli)
    onbellekli_gun_bazli(ad, x, ornekler, sentetik=None, hizli=False, yeniden=False, kunye=None)
                                                       -> sonuç sözlüğü; ciktilar/katlamalar/<ad>.npz|json
    diziler(sonuc)                                     -> {oturum: zaman sıralı kare konumları}
    pencere_olasiliklari(olasilik, dizi, pencere)      -> (len(dizi), sınıf) kayan ortalama
    cogunluk_oyu(tahmin, dizi, pencere, sinif_sayisi)  -> (len(dizi),) son k karenin çoğunluk oyu

"Sonuç sözlüğü" dogrusal.gun_bazli biçimindedir: y_gercek, y_tahmin, olasilik (N × 5), yollar,
gunler, oturumlar, katlama (numpy dizileri; kareler gün sırasıyla).
"""
import hashlib
from datetime import datetime

import numpy as np

from . import asama, ayarlar, dogrusal, ozellik, veri
from . import sentetik as _sentetik

OZELLIK_ETIKETI = "dinov2_obje"
SENTETIK_ETIKETI = f"sentetik_{_sentetik.ANA}"
KATLAMA_ADI = "ana_model"
BUYUK_EKI = "_large"
ESIK = 0.70
KARE_ARALIGI_DK = 0.5
BASLIK = "DINOv2 (dondurulmuş) + nesne kırpma + sentetik kayma"
_SONUC_ANAHTARLARI = ("y_gercek", "y_tahmin", "olasilik", "yollar", "gunler", "oturumlar", "katlama")


def _ek(dino):
    """Özellik etiketinin omurga son eki: base için "", large için "_large"."""
    if dino == ayarlar.DINO_BASE:
        return ""
    if dino == ayarlar.DINO_LARGE:
        return BUYUK_EKI
    return "_" + dino.rsplit("/", 1)[-1].replace("-", "_")


def ornek_listesi(hizli=False):
    """Kullanılabilir tüm kareler (1.895); hızlı kipte her oturumdan birkaç kare (~160)."""
    ornekler = veri.ornekler()
    return asama.hizli_alt_kume(ornekler) if hizli else ornekler


def ozellik_etiketi(hizli=False, dino=ayarlar.DINO_BASE):
    """Nesne kırpma özelliklerinin önbellek etiketi ("dinov2_obje", "dinov2_obje_large", "hizli_…")."""
    return asama.etiket(OZELLIK_ETIKETI + _ek(dino), hizli)


def sentetik_etiketi(hizli=False, varyant=_sentetik.ANA, dino=ayarlar.DINO_BASE):
    """Sentetik kayma özelliklerinin önbellek etiketi ("sentetik_ana", "sentetik_buyuk_kayma_large", …)."""
    return asama.etiket(f"sentetik_{varyant}{_ek(dino)}", hizli)


def ozellikler(hizli=False, dino=ayarlar.DINO_BASE, yeniden=False):
    """Nesne kırpma özellikleri: (ornekler, X).

    ornekler: ornek_listesi(hizli); X: (N, 1536) float32, aynı sırada (large omurgada 2048).
    Eksik nesne kırpmaları (SAM) ve özellikler üretilip diske yazılır; sonraki çağrılar önbellekten
    okur. yeniden=True özellik dosyasını silip baştan çıkarır (nesne kırpma önbelleği korunur).
    """
    ornekler = ornek_listesi(hizli)
    etiket = ozellik_etiketi(hizli, dino)
    if yeniden:
        asama.temizle(ayarlar.OZELLIK / f"{etiket}.npz")
    return ornekler, ozellik.cikar(ornekler, "obje", etiket, dino)


def sentetik_ciftleri(hizli=False, varyant=_sentetik.ANA):
    """Sentetik kayma görüntüleri: [(kaynak Ornek, sentetik dosya yolu)]. Eksikler üretilir."""
    return _sentetik.uret(ornek_listesi(hizli), asama.etiket(varyant, hizli))


def sentetik(hizli=False, varyant=_sentetik.ANA, dino=ayarlar.DINO_BASE, yeniden=False):
    """Sentetik katman kayması özellikleri: (X_s, kaynak_gunler, kaynak_ornekler).

    X_s: (M, D) float32; kaynak_gunler: (M,) her sentetik karenin kaynağının çekim günü
    ("YYYYMMDD") — dogrusal.gun_bazli(sentetik=(X_s, kaynak_gunler)) test gününden üretilenleri
    eğitime almaz; kaynak_ornekler: M kaynak Ornek. Hepsinin etiketi Layer_shifting'dir.
    varyant: fdm.sentetik.VARYANTLAR anahtarı (varsayılan "ana"). yeniden=True görüntüleri ve
    özellikleri silip baştan üretir.
    """
    etiket = sentetik_etiketi(hizli, varyant, dino)
    if yeniden:
        asama.temizle(ayarlar.OZELLIK / f"{etiket}.npz", _sentetik.klasor(asama.etiket(varyant, hizli)))
    ciftler = sentetik_ciftleri(hizli, varyant)
    x_s = ozellik.cikar([hedef for _, hedef in ciftler], "kirpik", etiket, dino)
    return x_s, np.array([kaynak.gun for kaynak, _ in ciftler]), [kaynak for kaynak, _ in ciftler]


def gun_bazli(hizli=False, ek_egitim=None, siniflandirici_fabrikasi=None, sentetikli=True):
    """Ana modelin girdileriyle "bir günü dışarıda bırak" döngüsü (önbelleksiz); sonuç sözlüğü döner.

    ek_egitim: (X, y) dış veri — her katlamada eğitime girer (bkz. dogrusal.gun_bazli).
    siniflandirici_fabrikasi: lojistik regresyon yerine başka bir model (klasik modeller).
    sentetikli=False sentetik kaymayı eğitime eklemez.
    """
    ornekler, x = ozellikler(hizli)
    sentetik_girdi = sentetik(hizli)[:2] if sentetikli else None
    return dogrusal.gun_bazli(x, ornekler, ek_egitim=ek_egitim, sentetik=sentetik_girdi,
                              siniflandirici_fabrikasi=siniflandirici_fabrikasi)


def katlama_yolu(hizli=False, ad=KATLAMA_ADI):
    """Katlama dışı tahminlerin dosyası: ciktilar/katlamalar/<ad>.npz (yanında <ad>.json)."""
    return (ayarlar.HIZLI / "katlamalar" if hizli else ayarlar.KATLAMA) / f"{ad}.npz"


def _imza(x, ornekler, sentetik_girdi):
    """Girdilerin özeti: özellikler, sentetik küme, kare listesi ya da C değişirse önbellek geçersizdir."""
    ozet = hashlib.md5()
    ozet.update(np.ascontiguousarray(x).tobytes())
    if sentetik_girdi is not None:
        ozet.update(np.ascontiguousarray(sentetik_girdi[0]).tobytes())
        ozet.update("|".join(np.asarray(sentetik_girdi[1]).tolist()).encode())
    ozet.update("|".join(veri.goreli(o.yol) for o in ornekler).encode())
    ozet.update(f"C={ayarlar.DOGRUSAL_C}".encode())
    return ozet.hexdigest()


def onbellekli_gun_bazli(ad, x, ornekler, sentetik=None, hizli=False, yeniden=False, kunye=None):
    """dogrusal.gun_bazli (varsayılan lojistik regresyon) sonucunu diskte önbellekler; sonuç sözlüğü döner.

    Dosyalar: ciktilar/katlamalar/<ad>.npz (diziler; yollar veri klasörüne göreli saklanır) ve
    <ad>.json (girdi imzası, özet skor, `kunye` sözlüğü). Hızlı kipte ciktilar/hizli/katlamalar/.
    Önbellek yalnızca girdiler (x, sentetik küme, kare listesi, C) bayt bayt aynıysa kullanılır;
    yeniden=True her durumda baştan hesaplar. sentetik: (X_s, kaynak_gunler) ya da None.
    Dönen sözlükte `yollar` tam yoldur (Ornek.yol ile aynı).
    """
    from . import degerlendirme

    imza = _imza(x, ornekler, sentetik)
    dosya = katlama_yolu(hizli, ad)
    kunye_yolu = dosya.with_suffix(".json")
    if dosya.exists() and kunye_yolu.exists() and not yeniden and veri.json_oku(kunye_yolu).get("imza") == imza:
        kayit = np.load(dosya)
        sonuc = {anahtar: kayit[anahtar] for anahtar in _SONUC_ANAHTARLARI}
        sonuc["yollar"] = np.array([veri.tam_yol(yol) for yol in sonuc["yollar"]])
        return sonuc
    sonuc = dogrusal.gun_bazli(x, ornekler, sentetik=sentetik)
    dosya.parent.mkdir(parents=True, exist_ok=True)
    np.savez(dosya, **{**sonuc, "yollar": np.array([veri.goreli(yol) for yol in sonuc["yollar"]])})
    veri.json_yaz(kunye_yolu, {
        "ad": ad, "tarih": datetime.now().isoformat(timespec="seconds"), "hizli": bool(hizli), "imza": imza,
        **(kunye or {}),
        "C": ayarlar.DOGRUSAL_C, "siniflar": ayarlar.SINIFLAR, "kare": int(len(sonuc["y_gercek"])),
        "sentetik_kare": 0 if sentetik is None else int(len(sentetik[0])),
        "katlama_sayisi": int(sonuc["katlama"].max()),
        "macro_f1": degerlendirme.macro_f1(sonuc["y_gercek"], sonuc["y_tahmin"]),
        "dogruluk": float(np.mean(sonuc["y_gercek"] == sonuc["y_tahmin"])),
    })
    return sonuc


def katlama_disi(hizli=False, yeniden=False):
    """Ana modelin gün bazlı katlama dışı tahminleri (sonuç sözlüğü); diskte önbelleklenir.

    Her çekim günü sırayla teste ayrılır; o günden üretilen sentetik kareler eğitime alınmaz.
    Dosyalar: ciktilar/katlamalar/ana_model.npz ve ana_model.json (bkz. onbellekli_gun_bazli).
    Özellikler ve sentetik küme eksikse önce onlar üretilir. yeniden=True yalnızca katlama
    tahminlerini baştan hesaplar (özellikleri değil).
    """
    ornekler, x = ozellikler(hizli)
    x_s, kaynak_gunler, _ = sentetik(hizli)
    return onbellekli_gun_bazli(
        KATLAMA_ADI, x, ornekler, (x_s, kaynak_gunler), hizli, yeniden,
        kunye={"ozellik_etiketi": ozellik_etiketi(hizli), "sentetik_etiketi": sentetik_etiketi(hizli),
               "dino": ayarlar.DINO_BASE})


# --- Kare dizileri (oylama, canlı simülasyon) ------------------------------------------------

def diziler(sonuc):
    """Oturum bazında zaman sıralı kare dizileri: {oturum: konum dizisi}.

    Konumlar `sonuc` dizilerinin (y_gercek, olasilik, …) satır numaralarıdır. `_aug` kopyaları
    (özgün karenin artırılmış hâli, aynı zaman damgası) ayıklanmıştır; zaman damgası olmayan
    kareler oturumun sonuna, dosya adı sırasıyla konur. Oturumlar ada göre sıralıdır.
    """
    gruplar = {}
    for konum, (yol, oturum) in enumerate(zip(sonuc["yollar"], sonuc["oturumlar"])):
        yol = str(yol)
        if "_aug" in yol:
            continue
        an = veri.zaman_damgasi(yol)
        gruplar.setdefault(str(oturum), []).append((an is None, an or datetime.min, yol, konum))
    return {oturum: np.array([kayit[-1] for kayit in sorted(gruplar[oturum])], dtype=int)
            for oturum in sorted(gruplar)}


def pencere_olasiliklari(olasilik, dizi, pencere):
    """Bir baskının her karesi için son `pencere` karenin (kendisi dahil, yalnızca geçmiş) olasılık
    ortalaması: (len(dizi), sınıf). Baskının ilk karelerinde pencere kısadır."""
    kareler = np.asarray(olasilik, dtype=np.float64)[np.asarray(dizi, dtype=int)]
    birikim = np.concatenate([np.zeros((1, kareler.shape[1])), np.cumsum(kareler, axis=0)])
    son = np.arange(1, len(kareler) + 1)
    ilk = np.maximum(0, son - int(pencere))
    return (birikim[son] - birikim[ilk]) / (son - ilk)[:, None]


def cogunluk_oyu(tahmin, dizi, pencere, sinif_sayisi=ayarlar.SINIF_SAYISI):
    """Bir baskının her karesi için son `pencere` karenin tahminlerinde çoğunluk oyu (eşitlikte küçük
    etiket). Olasılık vermeyen modeller (Perceptron, LVQ, …) için pencere_olasiliklari'nın karşılığı."""
    tek_sicak = np.eye(sinif_sayisi)[np.asarray(tahmin, dtype=int)]
    return pencere_olasiliklari(tek_sicak, dizi, pencere).argmax(axis=1)
