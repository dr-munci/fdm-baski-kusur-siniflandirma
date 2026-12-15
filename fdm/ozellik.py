"""Dondurulmuş DINOv2 özellik çıkarımı (diskte önbellekli).

Gerçek örnek sayısı ~40 baskı oturumu olduğundan büyük bir ağı ince ayarlamak ezberlemeye
yatkındır. Burada öz-denetimli eğitilmiş DINOv2 dondurulur; her görüntünün özelliği bir kez
çıkarılır: [CLS ; yama ortalaması] (base: 1536, large: 2048 boyut).

Girişler:
  "obje"   : orijinal fotoğraf -> nesne kırpması (fdm.nesne, 448 px önbellek) -> 336×336
  "tam"    : orijinal fotoğrafın tümü -> 224×336 (en-boy korunur)
  "kirpik" : zaten nesneye kırpılmış görüntü (sentetik kayma, nimbus kareleri) -> 336×336
  "arayuz" : "obje" ile aynı işlem ama nesne kırpması diske önbelleklenmez (arayüzün tahmin yolu:
             fdm.tahmin). Dış kareler (nimbus, SKZ, web) için: önbellek klasörüne dış dosya yazılmaz.
"""
import numpy as np
import torch
from PIL import Image

from . import ayarlar

GIRISLER = ("obje", "tam", "kirpik", "arayuz")
PARTI = 32
_modeller = {}


def _dino(kimlik):
    if kimlik not in _modeller:
        from transformers import AutoModel

        _modeller[kimlik] = AutoModel.from_pretrained(kimlik).to(ayarlar.CIHAZ).eval()
    return _modeller[kimlik]


def bellegi_bosalt():
    """Yüklü DINOv2 modellerini bellekten atar."""
    _modeller.clear()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def girdi_hazirla(yol, giris):
    """Bir dosyayı DINOv2 girişine (PIL) çevirir."""
    if giris == "obje":
        from . import nesne

        return nesne.kirpma_yukle(yol).resize(ayarlar.DINO_OBJE_BOYUTU[::-1], Image.Resampling.BICUBIC)
    if giris == "arayuz":
        from . import nesne

        with Image.open(yol) as goruntu:
            return nesne.nesne_kirpmasi(goruntu).resize(ayarlar.DINO_OBJE_BOYUTU[::-1], Image.Resampling.BICUBIC)
    boyut = ayarlar.DINO_TAM_BOYUTU if giris == "tam" else ayarlar.DINO_OBJE_BOYUTU
    with Image.open(yol) as goruntu:
        return goruntu.convert("RGB").resize(boyut[::-1], Image.Resampling.BICUBIC)


@torch.no_grad()
def goruntulerden(goruntuler, dino=ayarlar.DINO_BASE):
    """Aynı boyuttaki hazır PIL görüntülerinden özellik: (N, D) float32. Yeniden boyutlandırmaz."""
    model = _dino(dino)
    cihaz = ayarlar.CIHAZ
    ort = torch.tensor(ayarlar.IMAGENET_ORT, device=cihaz).view(1, 3, 1, 1)
    std = torch.tensor(ayarlar.IMAGENET_STD, device=cihaz).view(1, 3, 1, 1)
    parti = np.stack([np.asarray(g.convert("RGB"), dtype=np.float32) / 255.0 for g in goruntuler])
    tensor = (torch.from_numpy(parti).permute(0, 3, 1, 2).to(cihaz) - ort) / std
    with torch.autocast(device_type=cihaz, dtype=torch.bfloat16, enabled=cihaz == "cuda"):
        gizli = model(pixel_values=tensor).last_hidden_state.float()
    return torch.cat([gizli[:, 0], gizli[:, 1:].mean(dim=1)], dim=1).cpu().numpy()


def cikar(yollar, giris, etiket, dino=ayarlar.DINO_BASE, sessiz=False):
    """Dosya listesinin özellikleri: (N, D). `ciktilar/ozellikler/<etiket>.npz` altında önbelleklenir.

    yollar: dosya yolları ya da Ornek listesi; sıra korunur. Önbellek, kayıtlı yol listesi, giriş
    ve model aynıysa kullanılır; değilse baştan hesaplanıp ÜZERİNE yazılır. Bu yüzden her farklı
    küme için ayrı etiket verin (hızlı kipte fdm.asama.etiket ile "hizli_" öneki).
    giris="obje" eksik nesne kırpmalarını da üretip önbelleğe yazar.
    """
    if giris not in GIRISLER:
        raise ValueError(f"giris {GIRISLER} içinden olmalı: {giris}")
    yollar = [str(getattr(y, "yol", y)) for y in yollar]
    dosya = ayarlar.OZELLIK / f"{etiket}.npz"
    if dosya.exists():
        kayit = np.load(dosya, allow_pickle=True)
        if (list(kayit["yollar"]) == yollar and str(kayit["giris"]) == giris and str(kayit["dino"]) == dino):
            return kayit["ozellikler"]
    if giris == "obje":
        from . import nesne

        nesne.kirpma_onbellegi_hazirla(yollar, sessiz=sessiz)
    parcalar = []
    for baslangic in range(0, len(yollar), PARTI):
        goruntuler = [girdi_hazirla(yol, giris) for yol in yollar[baslangic:baslangic + PARTI]]
        parcalar.append(goruntulerden(goruntuler, dino))
        if not sessiz and (baslangic // PARTI) % 10 == 0:
            print(f"  özellik {etiket}: {baslangic + len(goruntuler)}/{len(yollar)}", flush=True)
    boyut = _dino(dino).config.hidden_size * 2
    ozellikler = np.concatenate(parcalar) if parcalar else np.zeros((0, boyut), dtype=np.float32)
    dosya.parent.mkdir(parents=True, exist_ok=True)
    np.savez(dosya, ozellikler=ozellikler, yollar=np.array(yollar, dtype=object), giris=giris, dino=dino)
    return ozellikler


def tek_goruntu(goruntu, dino=ayarlar.DINO_BASE, giris="obje"):
    """Tek bir PIL görüntünün özelliği: (1, D). giris="obje" nesne kırpmasını burada uygular."""
    if giris == "obje":
        from . import nesne

        hazir = nesne.nesne_kirpmasi(goruntu).resize(ayarlar.DINO_OBJE_BOYUTU[::-1], Image.Resampling.BICUBIC)
    else:
        boyut = ayarlar.DINO_TAM_BOYUTU if giris == "tam" else ayarlar.DINO_OBJE_BOYUTU
        hazir = goruntu.convert("RGB").resize(boyut[::-1], Image.Resampling.BICUBIC)
    return goruntulerden([hazir], dino)
