"""Ön işleme: parça bandı kırpma, boyutlandırma, kafa/nesne maskesi ve diskte görüntü önbelleği.

Eğitim, değerlendirme ve arayüz aynı `uygula` adımını kullanır. 3072×2048 kaynaklar her ön
işleme için bir kez işlenip `ciktilar/onbellek/<onisleme.ad>/` altına yazılır.
"""
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image

from . import ayarlar


def uygula(goruntu, onisleme):
    """PIL görüntüye göreli kırpma + boyutlandırma + (isteğe bağlı) maske uygular; PIL RGB döner."""
    goruntu = goruntu.convert("RGB")
    if onisleme.kirpma:
        sol, ust, sag, alt = onisleme.kirpma
        genislik, yukseklik = goruntu.size
        goruntu = goruntu.crop((round(sol * genislik), round(ust * yukseklik),
                                round(sag * genislik), round(alt * yukseklik)))
    yukseklik, genislik = onisleme.boyut
    goruntu = goruntu.resize((genislik, yukseklik), Image.Resampling.BILINEAR)
    if onisleme.nesne_maskesi:
        from . import nesne  # SAM yalnızca nesne maskesi istenirse yüklenir

        goruntu = nesne.yalniz_nesne(goruntu, kafa_alt_satiri(goruntu))
    elif onisleme.kafa_maskesi:
        goruntu = kafa_maskele(goruntu)
    return goruntu


def kafa_alt_satiri(goruntu):
    """Baskı kafasının alt kenarı (satır). Kafa karede yoksa 0.

    Yukarıdan aşağı, koyu piksel oranının KAFA_KOYU_ORANI altına düştüğü ve 4 satır öyle
    kaldığı ilk satır. Kafa üst kenara dayalı geniş koyu bir bloktur; altında açık renkli
    parça/arka plan gelir. Parlak ışıkta kafa açık gri, karanlık oturumlarda arka plan da
    koyu olduğundan iki eşik denenir ve büyük olan satır alınır.
    """
    parlaklik = np.asarray(goruntu.convert("HSV"), dtype=np.float32)[..., 2] / 255.0
    satirlar = []
    for esik in ayarlar.KAFA_V_ESIKLERI:
        oran = (parlaklik < esik).mean(axis=1)
        oran = np.convolve(oran, np.ones(5) / 5, mode="same")
        altinda = oran < ayarlar.KAFA_KOYU_ORANI
        bulunan = 0
        for satir in range(len(altinda) - 4):
            if altinda[satir:satir + 4].all():
                bulunan = satir
                break
        satirlar.append(bulunan)
    return max(satirlar)


def kafa_maskele(goruntu):
    """Kafanın alt kenarının üstünü nötr griyle örter."""
    satir = kafa_alt_satiri(goruntu)
    if satir == 0:
        return goruntu
    pikseller = np.asarray(goruntu).copy()
    pikseller[:satir] = ayarlar.MASKE_DOLGU
    return Image.fromarray(pikseller)


def _yol(deger):
    """Ornek ya da yol -> str yol."""
    return str(getattr(deger, "yol", deger))


def goreli_onbellek_yolu(yol):
    """Kaynağın önbellek klasörü içindeki göreli yolu.

    Ana veri: <Sınıf>/<dosya>; dış veri: _dis/<DIS_VERI'ye göreli yol>; diğer: _diger/<özet>.jpg
    """
    yol = Path(yol)
    try:
        return yol.resolve().relative_to(ayarlar.VERI_KLASORU.resolve())
    except ValueError:
        pass
    try:
        return Path("_dis") / yol.resolve().relative_to(ayarlar.DIS_VERI.resolve())
    except ValueError:
        ozet = hashlib.md5(str(yol.resolve()).encode("utf-8")).hexdigest()[:16]
        return Path("_diger") / f"{ozet}_{yol.stem}.jpg"


def onbellek_yolu(yol, onisleme):
    """Bir kaynağın verilen ön işlemeyle önbellekteki yeri (dosya var olmayabilir)."""
    return ayarlar.ONBELLEK / onisleme.ad / goreli_onbellek_yolu(_yol(yol)).with_suffix(".jpg")


def onbellek_hazirla(ornekler, onisleme, sessiz=False):
    """Eksik görüntüleri ön işleyip diske yazar. `ornekler`: Ornek ya da yol listesi."""
    yollar = list(dict.fromkeys(_yol(ornek) for ornek in ornekler))
    eksik = [yol for yol in yollar if not onbellek_yolu(yol, onisleme).exists()]
    if not sessiz:
        print(f"Önbellek {onisleme.ad}: {len(yollar) - len(eksik)} hazır, {len(eksik)} yazılacak", flush=True)
    yontemler = {}
    try:
        for sira, yol in enumerate(eksik, start=1):
            hedef = onbellek_yolu(yol, onisleme)
            hedef.parent.mkdir(parents=True, exist_ok=True)
            with Image.open(yol) as kaynak:
                uygula(kaynak, onisleme).save(hedef, quality=95)
            if onisleme.nesne_maskesi:
                from . import nesne

                yontemler[_yontem_anahtari(yol)] = nesne.son_yontem
            if not sessiz and (sira % 200 == 0 or sira == len(eksik)):
                print(f"  önbellek {sira}/{len(eksik)}", flush=True)
    finally:
        _yontemleri_kaydet(onisleme, yontemler)
    return len(eksik)


# --- Nesne maskesinin nasıl bulunduğunun kaydı ("renk" | "sam" | "basarisiz") -----------------

def _yontem_dosyasi(onisleme):
    return ayarlar.ONBELLEK / onisleme.ad / "_maske_yontemi.json"


def _yontem_anahtari(yol):
    return goreli_onbellek_yolu(_yol(yol)).as_posix()


def _yontemleri_kaydet(onisleme, yeni):
    """Yeni kayıtları önbellek klasöründeki _maske_yontemi.json dosyasına ekler; tüm kayıtları döndürür."""
    dosya = _yontem_dosyasi(onisleme)
    kayit = json.loads(dosya.read_text(encoding="utf-8")) if dosya.exists() else {}
    if yeni:
        kayit.update(yeni)
        dosya.parent.mkdir(parents=True, exist_ok=True)
        dosya.write_text(json.dumps(kayit, indent=0, ensure_ascii=False, sort_keys=True), encoding="utf-8")
    return kayit


def maske_yontemleri(ornekler, onisleme):
    """Nesne maskeli bir ön işlemede her karenin maskesinin nasıl bulunduğu: yol -> "renk" | "sam" | "basarisiz".

    "basarisiz": nesne ayrılamadı, yalnızca baskı kafası örtüldü. Kayıt önbellek hazırlanırken yazılır;
    kaydı olmayan (kayıt eklenmeden önce önbelleğe alınmış) kareler için maske yeniden hesaplanıp eklenir.
    """
    if not onisleme.nesne_maskesi:
        raise ValueError("maske_yontemleri yalnızca nesne maskeli ön işleme için tanımlı")
    from . import nesne

    yollar = list(dict.fromkeys(_yol(ornek) for ornek in ornekler))
    kayit = _yontemleri_kaydet(onisleme, {})
    yeni = {}
    maskesiz = ayarlar.OnIsleme(onisleme.kirpma, onisleme.boyut)
    try:
        for yol in yollar:
            if _yontem_anahtari(yol) in kayit:
                continue
            goruntu = yukle(yol, maskesiz)
            nesne.nesne_maskesi(goruntu, kafa_alt_satiri(goruntu))
            yeni[_yontem_anahtari(yol)] = nesne.son_yontem
    finally:
        kayit = _yontemleri_kaydet(onisleme, yeni)
    return {yol: kayit[_yontem_anahtari(yol)] for yol in yollar}


def yukle(yol, onisleme):
    """Ön işlenmiş PIL görüntü: önbellekte varsa oradan, yoksa kaynaktan üretilir (diske yazmaz)."""
    hedef = onbellek_yolu(yol, onisleme)
    if hedef.exists():
        with Image.open(hedef) as goruntu:
            return goruntu.convert("RGB")
    with Image.open(_yol(yol)) as kaynak:
        return uygula(kaynak, onisleme)
