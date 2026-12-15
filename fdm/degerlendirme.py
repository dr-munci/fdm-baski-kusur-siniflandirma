"""Metrikler, 4 sınıf eşlemesi, oturum oyu, bootstrap güven aralıkları ve Markdown tablo yardımcıları.

Kurallar (belgeler/rapor_plani.md): başlık metriği 5 sınıf macro-F1; yanında doğruluk, sınıf
bazlı F1, 4 sınıf macro-F1 (Cracking + Layer_shifting = "Katman kusuru", sonradan eşleme) ve
oturum doğruluğu (bir oturumun karelerinin çoğunluk oyu). Belirsizlik: oturumlar yeniden
örneklenerek %95 bootstrap güven aralığı; iki yöntem için eşleştirilmiş bootstrap farkı.

"Sonuç sözlüğü": {"y_gercek", "y_tahmin", "olasilik", "yollar", "oturumlar", "gunler"} (numpy
dizileri) — katlamalari_birlestir ve dogrusal.gun_bazli bu biçimi üretir.
"""
from collections import Counter, defaultdict

import numpy as np

from . import ayarlar, veri


# --- Metrikler -------------------------------------------------------------------------------

def _kodla(y_gercek, y_tahmin, sinif_sayisi):
    """(gerçek, tahmin) çiftlerini tek tam sayıya kodlar; (kod, sütun sayısı) döner.

    Tahminlerde sinif_sayisi'ndan büyük etiket varsa (ör. 6 sınıflı modelin "Kusursuz" tahmini
    5 sınıf üzerinden değerlendirilirken) bunlar ek bir "diğer" sütununda toplanır: yanlış sayılır
    ama macro ortalamaya ayrı bir sınıf olarak girmez.
    """
    y_gercek = np.asarray(y_gercek, dtype=int)
    y_tahmin = np.asarray(y_tahmin, dtype=int)
    if y_gercek.size and (y_gercek.min() < 0 or y_gercek.max() >= sinif_sayisi):
        raise ValueError(f"Gerçek etiketler 0..{sinif_sayisi - 1} aralığında olmalı")
    sutun = sinif_sayisi + int(y_tahmin.size and y_tahmin.max() >= sinif_sayisi)
    return y_gercek * sutun + np.minimum(y_tahmin, sutun - 1), sutun


def karisiklik(y_gercek, y_tahmin, sinif_sayisi=ayarlar.SINIF_SAYISI):
    """Karışıklık matrisi (satır: gerçek, sütun: tahmin). Sınıf dışı tahmin varsa sona "diğer" sütunu eklenir."""
    kod, sutun = _kodla(y_gercek, y_tahmin, sinif_sayisi)
    return np.bincount(kod, minlength=sinif_sayisi * sutun).reshape(sinif_sayisi, sutun)


def _prf(matris):
    """Karışıklık matrisinden sınıf bazlı (kesinlik, duyarlılık, F1); payda 0 ise 0.

    matris (..., K, K) ya da "diğer" sütunlu (..., K, K+1) olabilir; sonuçlar (..., K).
    """
    matris = np.asarray(matris, dtype=float)
    sinif_sayisi = matris.shape[-2]
    dogru = np.diagonal(matris, axis1=-2, axis2=-1)
    tahmin_toplam = matris.sum(axis=-2)[..., :sinif_sayisi]
    gercek_toplam = matris.sum(axis=-1)
    with np.errstate(divide="ignore", invalid="ignore"):
        kesinlik = np.where(tahmin_toplam > 0, dogru / tahmin_toplam, 0.0)
        duyarlilik = np.where(gercek_toplam > 0, dogru / gercek_toplam, 0.0)
        f1 = np.where(tahmin_toplam + gercek_toplam > 0, 2 * dogru / (tahmin_toplam + gercek_toplam), 0.0)
    return kesinlik, duyarlilik, f1


def macro_f1(y_gercek, y_tahmin, sinif_sayisi=ayarlar.SINIF_SAYISI):
    """Tüm sınıflar üzerinden macro-F1 (hiç görülmeyen ve tahmin edilmeyen sınıfın F1'i 0 sayılır)."""
    return float(_prf(karisiklik(y_gercek, y_tahmin, sinif_sayisi))[2].mean())


def metrikler(y_gercek, y_tahmin, siniflar=None):
    """Kare düzeyi metrikler.

    siniflar: sınıf adları (varsayılan 5 kusur sınıfı; 4 sınıf için ayarlar.DORT_SINIF verin).
    Döner: dogruluk, dengeli_dogruluk, macro_kesinlik, macro_duyarlilik, macro_f1,
    sinif_f1 / sinif_kesinlik / sinif_duyarlilik ({sınıf: değer}), karisiklik (liste), kare.
    Dengeli doğruluk, veride bulunan sınıfların duyarlılık ortalamasıdır. Tahminlerde listede
    olmayan bir etiket varsa yanlış sayılır ve karışıklık matrisine "diğer" sütunu eklenir.
    """
    siniflar = list(siniflar or ayarlar.SINIFLAR)
    matris = karisiklik(y_gercek, y_tahmin, len(siniflar))
    kesinlik, duyarlilik, f1 = _prf(matris)
    var = matris.sum(axis=1) > 0
    return {
        "dogruluk": float(np.trace(matris[:, :len(siniflar)]) / max(matris.sum(), 1)),
        "dengeli_dogruluk": float(duyarlilik[var].mean()) if var.any() else 0.0,
        "macro_kesinlik": float(kesinlik.mean()),
        "macro_duyarlilik": float(duyarlilik.mean()),
        "macro_f1": float(f1.mean()),
        "sinif_f1": dict(zip(siniflar, f1.tolist())),
        "sinif_kesinlik": dict(zip(siniflar, kesinlik.tolist())),
        "sinif_duyarlilik": dict(zip(siniflar, duyarlilik.tolist())),
        "karisiklik": matris.tolist(),
        "kare": int(matris.sum()),
    }


def dort_sinifa_esle(y):
    """5 sınıf etiketlerini 4 sınıfa çevirir (Cracking ve Layer_shifting -> 0 "Katman kusuru").

    5 ve üstü ek etiketler (ör. 5 = Kusursuz) bir azaltılır (4, …)."""
    y = np.asarray(y, dtype=int)
    tablo = np.array([ayarlar.DORT_SINIF_ESLEME[i] for i in range(ayarlar.SINIF_SAYISI)])
    return np.where(y < ayarlar.SINIF_SAYISI, tablo[np.minimum(y, ayarlar.SINIF_SAYISI - 1)], y - 1)


def oturum_oylari(y_gercek, y_tahmin, oturumlar):
    """Oturum başına çoğunluk oyu: (gerçek, oy, oturum adları) dizileri.

    Eşitlikte, eşit oylu etiketlerden oturumda ilk görülen kazanır (kareler verildiği sırayla sayılır)."""
    oylar, gercek = defaultdict(list), {}
    for g, t, oturum in zip(y_gercek, y_tahmin, oturumlar):
        oylar[oturum].append(int(t))
        gercek[oturum] = int(g)
    adlar = sorted(oylar)
    oy = [Counter(oylar[ad]).most_common(1)[0][0] for ad in adlar]
    return np.array([gercek[ad] for ad in adlar]), np.array(oy), adlar


def oturum_dogrulugu(y_gercek, y_tahmin, oturumlar):
    """Çoğunluk oyu doğru olan oturumların oranı."""
    gercek, oy, _ = oturum_oylari(y_gercek, y_tahmin, oturumlar)
    return float((gercek == oy).mean())


# --- Bootstrap -------------------------------------------------------------------------------

def _oturum_matrisleri(y_gercek, y_tahmin, oturumlar, sinif_sayisi):
    """Oturum başına düzleştirilmiş karışıklık matrisi: (oturum sayısı, K·sütun) ve sütun sayısı."""
    adlar, sira = np.unique(np.asarray(oturumlar), return_inverse=True)
    kod, sutun = _kodla(y_gercek, y_tahmin, sinif_sayisi)
    matris = np.zeros((len(adlar), sinif_sayisi * sutun))
    np.add.at(matris, (sira, kod), 1)
    return matris, sutun


def _cekimler(oturum_sayisi, tekrar, tohum):
    """Yerine koyarak oturum çekimleri: her tekrar için her oturumun kaç kez seçildiği."""
    rng = np.random.default_rng(tohum)
    secim = rng.integers(0, oturum_sayisi, size=(tekrar, oturum_sayisi))
    agirlik = np.zeros((tekrar, oturum_sayisi))
    np.add.at(agirlik, (np.arange(tekrar)[:, None], secim), 1)
    return agirlik


def _bootstrap_f1(y_gercek, tahminler, oturumlar, sinif_sayisi, tekrar, tohum):
    """Her bootstrap örneğinde macro-F1 (birden çok tahmin dizisi verilirse ortalamaları)."""
    agirlik = None
    puanlar = []
    for y_tahmin in tahminler:
        matris, sutun = _oturum_matrisleri(y_gercek, y_tahmin, oturumlar, sinif_sayisi)
        if agirlik is None:
            agirlik = _cekimler(len(matris), tekrar, tohum)
        ornek = (agirlik @ matris).reshape(tekrar, sinif_sayisi, sutun)
        puanlar.append(_prf(ornek)[2].mean(axis=1))
    return np.mean(puanlar, axis=0)


def _tahmin_listesi(y_tahmin):
    """Tek dizi ya da tohum başına dizilerin listesi -> liste."""
    if isinstance(y_tahmin, (list, tuple)) and len(y_tahmin) and np.ndim(y_tahmin[0]) == 1:
        return [np.asarray(t) for t in y_tahmin]
    return [np.asarray(y_tahmin)]


def bootstrap_ga(y_gercek, y_tahmin, oturumlar, tekrar=ayarlar.BOOTSTRAP_TEKRAR, sinif_sayisi=ayarlar.SINIF_SAYISI,
                 olcut=None, tohum=ayarlar.TOHUM):
    """Oturumlar yeniden örneklenerek %95 güven aralığı: (alt, üst).

    Varsayılan ölçüt macro-F1'dir. y_tahmin tohum başına dizilerin listesi olabilir; o zaman her
    örnekte tohumların ortalaması alınır. 4 sınıf için eşlenmiş dizilerle sinif_sayisi=4 verin.
    olcut(y_gercek, y_tahmin) -> float verilirse o ölçüt kullanılır (yavaş yol).
    """
    tahminler = _tahmin_listesi(y_tahmin)
    y_gercek = np.asarray(y_gercek)
    if olcut is None:
        puanlar = _bootstrap_f1(y_gercek, tahminler, oturumlar, sinif_sayisi, tekrar, tohum)
    else:
        adlar, sira = np.unique(np.asarray(oturumlar), return_inverse=True)
        konumlar = [np.where(sira == i)[0] for i in range(len(adlar))]
        rng = np.random.default_rng(tohum)
        puanlar = []
        for _ in range(tekrar):
            secilen = np.concatenate([konumlar[i] for i in rng.integers(0, len(adlar), len(adlar))])
            puanlar.append(np.mean([olcut(y_gercek[secilen], t[secilen]) for t in tahminler]))
    alt, ust = np.percentile(puanlar, [2.5, 97.5])
    return float(alt), float(ust)


def eslestirilmis_bootstrap(a, b, tekrar=ayarlar.BOOTSTRAP_TEKRAR, dort_sinif=False, tohum=ayarlar.TOHUM):
    """İki yöntemin macro-F1 farkı (b − a) için eşleştirilmiş oturum bootstrap'ı.

    a, b: aynı kareleri kapsayan sonuç sözlükleri (ya da tohum başına sonuç sözlüğü listeleri);
    kareler `yollar` üzerinden hizalanır ve her tekrarda iki yöntem aynı oturum örneğinde ölçülür.
    Döner: {"a", "b", "fark", "alt", "ust", "p"}; p, farkın işaretinin ters çıkma olasılığının
    iki katıdır (iki yönlü).
    """
    a_liste = a if isinstance(a, (list, tuple)) else [a]
    b_liste = b if isinstance(b, (list, tuple)) else [b]
    temel = a_liste[0]
    yollar = [str(y) for y in temel["yollar"]]

    def hizali(sonuc):
        konum = {str(y): i for i, y in enumerate(sonuc["yollar"])}
        if set(konum) != set(yollar):
            raise ValueError("Eşleştirilmiş bootstrap: iki sonuç aynı kareleri kapsamıyor.")
        return np.asarray(sonuc["y_tahmin"])[[konum[y] for y in yollar]]

    y_gercek = np.asarray(temel["y_gercek"])
    a_tahmin = [hizali(s) for s in a_liste]
    b_tahmin = [hizali(s) for s in b_liste]
    sinif_sayisi = ayarlar.SINIF_SAYISI
    if dort_sinif:
        y_gercek = dort_sinifa_esle(y_gercek)
        a_tahmin = [dort_sinifa_esle(t) for t in a_tahmin]
        b_tahmin = [dort_sinifa_esle(t) for t in b_tahmin]
        sinif_sayisi = len(ayarlar.DORT_SINIF)
    oturumlar = temel["oturumlar"]
    a_puan = _bootstrap_f1(y_gercek, a_tahmin, oturumlar, sinif_sayisi, tekrar, tohum)
    b_puan = _bootstrap_f1(y_gercek, b_tahmin, oturumlar, sinif_sayisi, tekrar, tohum)  # aynı tohum: aynı çekimler
    fark = b_puan - a_puan
    alt, ust = np.percentile(fark, [2.5, 97.5])
    a_f1 = float(np.mean([macro_f1(y_gercek, t, sinif_sayisi) for t in a_tahmin]))
    b_f1 = float(np.mean([macro_f1(y_gercek, t, sinif_sayisi) for t in b_tahmin]))
    p = 2 * min(float((fark <= 0).mean()), float((fark >= 0).mean()))
    return {"a": a_f1, "b": b_f1, "fark": b_f1 - a_f1, "alt": float(alt), "ust": float(ust), "p": min(1.0, p)}


# --- Katlama sonuçları -----------------------------------------------------------------------

def katlamalari_birlestir(etiket, model, hizli=False):
    """Bir etiketin tüm katlamalarının test tahminlerini tek sonuç sözlüğünde birleştirir.

    Okunan dosyalar: ciktilar/katlamalar/<etiket>/<model>_k*.json (egitim.katlamali_calistir).
    Ek anahtarlar: "katlama" (kare başına katlama no), "katlama_sayisi". Dosya yoksa FileNotFoundError.
    """
    from .egitim import katlama_klasoru

    klasor = katlama_klasoru(etiket, hizli)
    dosyalar = sorted(klasor.glob(f"{model}_k*.json"), key=lambda yol: int(yol.stem.rsplit("_k", 1)[1]))
    if not dosyalar:
        raise FileNotFoundError(f"Katlama sonucu yok: {klasor / (model + '_k*.json')}")
    parcalar = [veri.json_oku(yol) for yol in dosyalar]
    birlesik = {anahtar: np.concatenate([np.asarray(p[anahtar]) for p in parcalar])
                for anahtar in ("y_gercek", "y_tahmin", "olasilik", "yollar", "oturumlar", "gunler")}
    birlesik["katlama"] = np.concatenate([np.full(len(p["y_gercek"]), p["katlama"]) for p in parcalar])
    birlesik["katlama_sayisi"] = len(parcalar)
    return birlesik


def ozetle(sonuclar, tekrar=ayarlar.BOOTSTRAP_TEKRAR):
    """Bir yapılandırmanın rapor satırı için tüm sayılar.

    sonuclar: bir sonuç sözlüğü ya da tohum başına sonuç sözlüklerinin listesi (aynı kareler).
    Döner: tohum_sayisi, kare, oturum_sayisi, dogruluk, macro_f1, macro_f1_std (tohumlar arası),
    macro_f1_ga [alt, üst], sinif_f1, karisiklik (ilk tohum), macro_f1_4, macro_f1_4_ga,
    oturum_dogrulugu, oturum_dogrulugu_4. Çok tohumda değerler tohum ortalamasıdır.
    """
    liste = sonuclar if isinstance(sonuclar, (list, tuple)) else [sonuclar]
    temel = liste[0]
    y_gercek = np.asarray(temel["y_gercek"])
    oturumlar = np.asarray(temel["oturumlar"])
    konum = {str(y): i for i, y in enumerate(temel["yollar"])}
    tahminler = []
    for sonuc in liste:
        sira = [konum[str(y)] for y in sonuc["yollar"]]
        hizali = np.empty(len(y_gercek), dtype=int)
        hizali[sira] = np.asarray(sonuc["y_tahmin"])
        tahminler.append(hizali)
    kare = [metrikler(y_gercek, t) for t in tahminler]
    g4 = dort_sinifa_esle(y_gercek)
    t4 = [dort_sinifa_esle(t) for t in tahminler]
    f1ler = [m["macro_f1"] for m in kare]
    return {
        "tohum_sayisi": len(liste),
        "kare": int(len(y_gercek)),
        "oturum_sayisi": int(len(set(oturumlar.tolist()))),
        "dogruluk": float(np.mean([m["dogruluk"] for m in kare])),
        "macro_f1": float(np.mean(f1ler)),
        "macro_f1_std": float(np.std(f1ler)),
        "macro_f1_ga": list(bootstrap_ga(y_gercek, tahminler, oturumlar, tekrar)),
        "sinif_f1": {s: float(np.mean([m["sinif_f1"][s] for m in kare])) for s in ayarlar.SINIFLAR},
        "sinif_duyarlilik": {s: float(np.mean([m["sinif_duyarlilik"][s] for m in kare])) for s in ayarlar.SINIFLAR},
        "karisiklik": kare[0]["karisiklik"],
        "macro_f1_4": float(np.mean([macro_f1(g4, t, 4) for t in t4])),
        "macro_f1_4_ga": list(bootstrap_ga(g4, t4, oturumlar, tekrar, sinif_sayisi=4)),
        "oturum_dogrulugu": float(np.mean([oturum_dogrulugu(y_gercek, t, oturumlar) for t in tahminler])),
        "oturum_dogrulugu_4": float(np.mean([oturum_dogrulugu(g4, t, oturumlar) for t in t4])),
    }


# --- Markdown biçimleyiciler -----------------------------------------------------------------

def tr(deger, basamak=3):
    """Türkçe ondalık: tr(0.765) -> "0,765". None -> "–"."""
    if deger is None:
        return "–"
    return f"{deger:.{basamak}f}".replace(".", ",")


def yuzde(oran, basamak=1):
    """Oranı Türkçe yüzdeye çevirir: yuzde(0.765) -> "%76,5"."""
    if oran is None:
        return "–"
    return "%" + f"{100 * oran:.{basamak}f}".replace(".", ",")


def tam_sayi(deger):
    """Binlik ayraçlı tam sayı: tam_sayi(1895) -> "1.895"."""
    return f"{int(deger):,}".replace(",", ".")


def ga_metni(aralik, basamak=3):
    """Güven aralığı: ga_metni((0.71, 0.80)) -> "0,710–0,800"."""
    return f"{tr(aralik[0], basamak)}–{tr(aralik[1], basamak)}"


def md_tablo(basliklar, satirlar, hizalama=None):
    """Markdown tablosu (metin). hizalama: sütun başına "l" / "r" / "c"; varsayılan ilk sütun sola, diğerleri sağa.

    Hücreler str() ile yazılır; float değerleri önceden tr()/yuzde() ile biçimleyin.
    """
    hizalama = hizalama or ["l"] + ["r"] * (len(basliklar) - 1)
    cizgi = {"l": ":---", "r": "---:", "c": ":---:"}
    satir_metni = lambda hucreler: "| " + " | ".join(str(h).replace("|", "\\|") for h in hucreler) + " |"
    parcalar = [satir_metni(basliklar), "| " + " | ".join(cizgi[h] for h in hizalama) + " |"]
    parcalar += [satir_metni(satir) for satir in satirlar]
    return "\n".join(parcalar)
