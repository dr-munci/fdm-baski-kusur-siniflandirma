"""Grad-CAM: modelin hangi bölgeye baktığını ısı haritası olarak gösterir."""
import numpy as np
import torch
import torch.nn.functional as F
from matplotlib import cm
from PIL import Image, ImageDraw

from . import ayarlar


def hedef_katman(model, model_adi):
    if model_adi == "basit_cnn":
        return model.features[-1][0]
    if model_adi in ("mobilenet_v2", "efficientnet_b0", "convnext_tiny"):
        return model.features[-1]
    if model_adi == "resnet50":
        return model.layer4
    raise ValueError(f"Grad-CAM hedef katmanı yok: {model_adi}")


def tensore_cevir(goruntu):
    """Ön işlenmiş PIL görüntüyü modele verilecek (1, 3, H, W) tensöre çevirir (ImageNet normalizasyonu)."""
    dizi = np.asarray(goruntu.convert("RGB"), dtype=np.float32) / 255.0
    dizi = (dizi - np.array(ayarlar.IMAGENET_ORT, dtype=np.float32)) / np.array(ayarlar.IMAGENET_STD, dtype=np.float32)
    return torch.from_numpy(dizi).permute(2, 0, 1)[None]


def _normalle(harita):
    harita = np.maximum(harita, 0)
    alt, ust = float(harita.min()), float(harita.max())
    if ust - alt < 1e-8:
        return np.zeros_like(harita, dtype=np.float32)
    return ((harita - alt) / (ust - alt)).astype(np.float32)


def harita_hesapla(model, model_adi, girdi, sinif):
    """Tek sınıf için Grad-CAM haritası (H×W, 0–1). girdi: modelin cihazında (1, 3, H, W) tensör."""
    katman = hedef_katman(model, model_adi)
    aktivasyonlar, gradyanlar = [], []
    ileri = katman.register_forward_hook(lambda _m, _g, cikti: aktivasyonlar.append(cikti))
    geri = katman.register_full_backward_hook(lambda _m, _g, cikti: gradyanlar.append(cikti[0]))
    try:
        model.zero_grad(set_to_none=True)
        with torch.enable_grad():
            logit = model(girdi)
            logit[0, sinif].backward()
        akt, grad = aktivasyonlar[0].detach(), gradyanlar[0].detach()
        agirlik = grad.mean(dim=(2, 3), keepdim=True)
        harita = F.relu((agirlik * akt).sum(dim=1, keepdim=True))
        harita = F.interpolate(harita, size=tuple(girdi.shape[-2:]), mode="bilinear", align_corners=False)
        return _normalle(harita.squeeze().float().cpu().numpy())
    finally:
        ileri.remove()
        geri.remove()
        model.zero_grad(set_to_none=True)


def orijinale_bindir(orijinal, harita, kirpma=None, atlanan_satir=0, gorunur_maske=None, genislik=1200, alfa=0.45):
    """Haritayı modelin gördüğü banttan orijinal fotoğraftaki yerine geri yerleştirir (PIL döner).

    kirpma: modele giden göreli kırpma (sol, üst, sağ, alt) ya da None (tüm kare).
    atlanan_satir: haritanın üstten kaç satırı maskeli baskı kafasıydı; orası boyanmaz.
    gorunur_maske: harita boyutunda bool; verilirse yalnızca modelin gördüğü nesne pikselleri boyanır.
    Bandın dışı ve maskelenen bölge orijinal haliyle kalır; analiz bandı ince çerçeveyle gösterilir.
    """
    orijinal = orijinal.convert("RGB")
    genislik = min(genislik, orijinal.width)
    yukseklik = round(orijinal.height * genislik / orijinal.width)
    taban = np.asarray(orijinal.resize((genislik, yukseklik), Image.Resampling.BILINEAR), dtype=np.float32)

    sol, ust, sag, alt = kirpma or (0.0, 0.0, 1.0, 1.0)
    x0, y0 = round(sol * genislik), round(ust * yukseklik)
    x1, y1 = round(sag * genislik), round(alt * yukseklik)
    bant = Image.fromarray(harita.astype(np.float32), mode="F").resize((x1 - x0, y1 - y0), Image.Resampling.BILINEAR)
    tam = np.zeros((yukseklik, genislik), dtype=np.float32)
    tam[y0:y1, x0:x1] = np.asarray(bant)
    agirlik = np.zeros((yukseklik, genislik, 1), dtype=np.float32)
    agirlik[y0:y1, x0:x1] = 1.0
    if atlanan_satir:
        gizli = round(atlanan_satir / harita.shape[0] * (y1 - y0))
        agirlik[y0:y0 + gizli] = 0.0
    if gorunur_maske is not None:
        gorunur = Image.fromarray(gorunur_maske.astype(np.uint8) * 255).resize((x1 - x0, y1 - y0), Image.Resampling.NEAREST)
        agirlik[y0:y1, x0:x1, 0] *= np.asarray(gorunur) > 0

    tam = np.clip(tam, 0, 1)
    isi = cm.jet(tam)[:, :, :3] * 255.0
    # Boyama yoğunluğu ısıyla artar: ilgisiz bölgeler orijinal fotoğraf olarak kalır.
    guc = np.clip(alfa * agirlik * np.sqrt(tam)[..., None] * 1.6, 0, 0.75)
    sonuc = Image.fromarray((taban * (1.0 - guc) + isi * guc).clip(0, 255).astype(np.uint8))
    if kirpma:
        ImageDraw.Draw(sonuc).rectangle((x0, y0, x1 - 1, y1 - 1), outline=(255, 255, 255), width=2)
    return sonuc


def bindir(goruntu, harita, alfa=0.45):
    """PIL görüntü + harita -> jet ısı haritası bindirmesi (harita boyutunda PIL)."""
    taban = goruntu.convert("RGB").resize((harita.shape[1], harita.shape[0]), Image.Resampling.BILINEAR)
    isi = (cm.jet(harita)[:, :, :3] * 255).astype(np.float32)
    return Image.fromarray(((1.0 - alfa) * np.asarray(taban, dtype=np.float32) + alfa * isi).astype(np.uint8))


def acikla(model, model_adi, orijinal, onisleme, sinif=None):
    """Bir fotoğraf için uçtan uca Grad-CAM: (orijinale bindirilmiş PIL, olasılıklar, açıklanan sınıf).

    Ön işleme (kırpma, maske) uygulanır; kafa/nesne maskesi varsa maskelenen bölge boyanmaz.
    sinif None ise en olası sınıf açıklanır.
    """
    from . import onisleme as _oi

    # Maskesiz bant bir kez üretilir; maske ve atlanan satır ondan türetilir (SAM iki kez çalışmasın).
    hazir = _oi.uygula(orijinal, ayarlar.OnIsleme(onisleme.kirpma, onisleme.boyut))
    atlanan, gorunur = 0, None
    if onisleme.nesne_maskesi or onisleme.kafa_maskesi:
        atlanan = _oi.kafa_alt_satiri(hazir)
        pikseller = np.asarray(hazir).copy()
        if onisleme.nesne_maskesi:
            from . import nesne

            gorunur = nesne.nesne_maskesi(hazir, atlanan)
            pikseller[~gorunur] = ayarlar.MASKE_DOLGU
        else:
            pikseller[:atlanan] = ayarlar.MASKE_DOLGU
        hazir = Image.fromarray(pikseller)
    cihaz = next(model.parameters()).device
    girdi = tensore_cevir(hazir).to(cihaz)
    model.eval()
    with torch.no_grad():
        olasilik = F.softmax(model(girdi).float(), dim=1)[0].cpu().numpy()
    sinif = int(olasilik.argmax()) if sinif is None else int(sinif)
    harita = harita_hesapla(model, model_adi, girdi, sinif)
    return orijinale_bindir(orijinal, harita, onisleme.kirpma, atlanan, gorunur), olasilik, sinif
