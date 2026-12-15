"""Baskı nesnesini (parça + iplikler) ayırır: maske, sınır kutusu ve nesneye yakınlaşmış kırpma.

1. Renkli filament (sarı/altın): doygunluk eşiği parçayı ve iplikleri neredeyse kusursuz ayırır.
2. Gri filament: renk ayırt etmez. SAM (Segment Anything) nozul ucunun altına konan iki
   pozitif nokta ve bandın köşelerine konan negatif noktalarla (fon ve tabla) parçayı ayırır.
   Nozul her zaman baskının üstüne değdiği için nokta parçaya düşer.

Renkli piksel oranı RENK_MIN_ORAN üstündeyse renk maskesi, değilse SAM kullanılır.
SAM yalnızca gerektiğinde ve bir kez yüklenir.
"""
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage

from . import ayarlar, onisleme

_sam = None
# Son nesne_maskesi çağrısında maskenin nasıl bulunduğu: "renk" | "sam" | "basarisiz" (yalnızca kafa örtüldü).
son_yontem = None


def _sam_yukle():
    global _sam
    if _sam is None:
        import torch
        from transformers import SamModel, SamProcessor

        cihaz = ayarlar.CIHAZ
        _sam = (
            SamProcessor.from_pretrained(ayarlar.SAM_KIMLIGI),
            SamModel.from_pretrained(ayarlar.SAM_KIMLIGI).to(cihaz).eval(),
            cihaz,
        )
    return _sam


def bellegi_bosalt():
    """SAM'i bellekten atar (ESA eğitiminden önce GPU belleğini boşaltmak için)."""
    global _sam
    _sam = None
    import torch

    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def renk_maskesi(goruntu):
    """Doygun ve parlak pikseller (renkli filament). H×W bool."""
    hsv = np.asarray(goruntu.convert("HSV"), dtype=np.float32) / 255.0
    maske = (hsv[..., 1] > ayarlar.RENK_S_ESIK) & (hsv[..., 2] > ayarlar.RENK_V_ESIK)
    return ndimage.binary_opening(maske, iterations=1)


def nozul_noktasi(goruntu, kafa_satiri):
    """Kafanın altındaki dar koyu sütun öbeği nozuldur; ucunun biraz altını (x, y) döndürür."""
    parlaklik = np.asarray(goruntu.convert("HSV"), dtype=np.float32)[..., 2] / 255.0
    yukseklik, genislik = parlaklik.shape
    bant = parlaklik[kafa_satiri:min(yukseklik, kafa_satiri + 25)] < 0.30
    sutunlar = np.where(bant.mean(axis=0) > 0.3)[0]
    x = genislik // 2
    if len(sutunlar):
        obekler = np.split(sutunlar, np.where(np.diff(sutunlar) > 2)[0] + 1)
        dar = [obek for obek in obekler if len(obek) < genislik * 0.15] or obekler
        x = int(np.median(max(dar, key=len)))
    uc = kafa_satiri
    while uc < yukseklik - 1 and parlaklik[uc, x] < 0.35:
        uc += 1
    return x, min(yukseklik - 1, uc + 12)


def sam_maskesi(goruntu, kafa_satiri):
    """SAM ile nesne maskesi (H×W bool). Nokta istemleri nozul konumundan türetilir."""
    import torch

    islemci, model, cihaz = _sam_yukle()
    genislik, yukseklik = goruntu.size
    x, y = nozul_noktasi(goruntu, kafa_satiri)
    asagi = min(yukseklik - 6, y + max(10, (yukseklik - y) // 3))
    noktalar = [[x, y], [x, asagi], [6, kafa_satiri + 6], [genislik - 6, kafa_satiri + 6],
                [6, yukseklik - 4], [genislik - 6, yukseklik - 4]]
    etiketler = [1, 1, 0, 0, 0, 0]
    girdi = islemci(goruntu, input_points=[[noktalar]], input_labels=[[etiketler]], return_tensors="pt").to(cihaz)
    with torch.no_grad():
        cikti = model(**girdi, multimask_output=True)
    maskeler = islemci.image_processor.post_process_masks(
        cikti.pred_masks.cpu(), girdi["original_sizes"].cpu(), girdi["reshaped_input_sizes"].cpu()
    )[0][0]
    puanlar = cikti.iou_scores[0, 0].cpu()
    alanlar = maskeler.float().mean(dim=(1, 2))
    # En güvenilir ama karenin yarısından küçük maske: tabla ya da fon seçilmesin.
    sira = [i for i in torch.argsort(puanlar, descending=True).tolist() if alanlar[i] < 0.5] or [0]
    return maskeler[sira[0]].numpy()


def nesne_maskesi(goruntu, kafa_satiri):
    """Kırpılmış ve boyutlandırılmış bant için nesne maskesi (H×W bool).

    Maskenin nasıl bulunduğu modül düzeyindeki `son_yontem`e yazılır (önbellek kaydı için)."""
    global son_yontem
    maske = renk_maskesi(goruntu)
    yontem = "renk"
    if maske.mean() < ayarlar.RENK_MIN_ORAN:
        maske = maske | sam_maskesi(goruntu, kafa_satiri)
        yontem = "sam"
    maske = ndimage.binary_dilation(maske, iterations=ayarlar.MASKE_GENISLETME)
    maske[:kafa_satiri] = False
    if maske.mean() < ayarlar.BOS_MASKE_ORANI:
        # Ayırma başarısız (çoğunlukla ince gri parça): boş giriş yerine yalnızca kafayı ört.
        maske = np.ones_like(maske)
        maske[:kafa_satiri] = False
        yontem = "basarisiz"
    son_yontem = yontem
    return maske


def yalniz_nesne(goruntu, kafa_satiri):
    """Nesne dışını nötr griyle örter (BANT_NESNE ön işlemesinin son adımı)."""
    maske = nesne_maskesi(goruntu, kafa_satiri)
    pikseller = np.asarray(goruntu).copy()
    pikseller[~maske] = ayarlar.MASKE_DOLGU
    return Image.fromarray(pikseller)


def nesne_kutusu(orijinal):
    """Nesnenin orijinal fotoğraftaki sınır kutusu (sol, üst, sağ, alt piksel).

    Bant görüntüsünde nesne maskesi bulunur; tekil benekler kutuyu şişirmesin diye kutu,
    nesne piksellerinin %1–%99 yüzdeliklerinden alınır ve orijinal koordinatlara çevrilir.
    """
    bant = onisleme.uygula(orijinal, ayarlar.BANT)
    kafa_satiri = onisleme.kafa_alt_satiri(bant)
    maske = nesne_maskesi(bant, kafa_satiri)
    ys, xs = np.nonzero(maske)
    bant_y, bant_g = maske.shape
    x0, x1 = np.percentile(xs, [1, 99])
    y0, y1 = np.percentile(ys, [1, 99])
    sol, ust, sag, alt = ayarlar.PARCA_BANDI
    genislik, yukseklik = orijinal.size
    # bant pikseli -> orijinal piksel
    x_cevir = lambda x: (sol + (sag - sol) * x / bant_g) * genislik
    y_cevir = lambda y: (ust + (alt - ust) * y / bant_y) * yukseklik
    kutu = [x_cevir(x0), y_cevir(y0), x_cevir(x1 + 1), y_cevir(y1 + 1)]
    kutu_g, kutu_y = kutu[2] - kutu[0], kutu[3] - kutu[1]
    pay_x = max(kutu_g * ayarlar.KUTU_PAYI, (ayarlar.KUTU_MIN_ORAN * genislik - kutu_g) / 2)
    pay_y = max(kutu_y * ayarlar.KUTU_PAYI, (ayarlar.KUTU_MIN_ORAN * genislik - kutu_y) / 2)
    return (max(0, round(kutu[0] - pay_x)), max(0, round(kutu[1] - pay_y)),
            min(genislik, round(kutu[2] + pay_x)), min(yukseklik, round(kutu[3] + pay_y)))


def nesne_kirpmasi(orijinal, boyut=ayarlar.NESNE_KIRPMA_BOYUTU, kutu=None):
    """Nesneye yakınlaşmış kare görüntü: kutu tam çözünürlükte kesilir, en-boy korunarak sığdırılır.

    kutu: önceden hesaplanmış nesne_kutusu(orijinal); verilmezse burada bulunur."""
    orijinal = orijinal.convert("RGB")
    kirpik = orijinal.crop(kutu if kutu is not None else nesne_kutusu(orijinal))
    olcek = boyut / max(kirpik.size)
    kirpik = kirpik.resize((max(1, round(kirpik.width * olcek)), max(1, round(kirpik.height * olcek))),
                           Image.Resampling.BICUBIC)
    tuval = Image.new("RGB", (boyut, boyut), ayarlar.MASKE_DOLGU)
    tuval.paste(kirpik, ((boyut - kirpik.width) // 2, (boyut - kirpik.height) // 2))
    return tuval


# --- Nesne kırpması önbelleği (448 px) -------------------------------------------------------

def kirpma_yolu(yol):
    """Bir kaynağın nesne kırpmasının önbellekteki yeri (dosya var olmayabilir)."""
    yol = str(getattr(yol, "yol", yol))
    klasor = ayarlar.ONBELLEK / f"nesne_{ayarlar.NESNE_KIRPMA_BOYUTU}"
    return klasor / onisleme.goreli_onbellek_yolu(yol).with_suffix(".jpg")


def kirpma_onbellegi_hazirla(ornekler, sessiz=False):
    """Eksik nesne kırpmalarını üretip diske yazar; kırpma yollarını (str) kaynak sırasıyla döndürür."""
    yollar = [str(getattr(ornek, "yol", ornek)) for ornek in ornekler]
    eksik = [yol for yol in dict.fromkeys(yollar) if not kirpma_yolu(yol).exists()]
    if not sessiz:
        print(f"Nesne kırpma önbelleği: {len(yollar) - len(eksik)} hazır, {len(eksik)} yazılacak", flush=True)
    for sira, yol in enumerate(eksik, start=1):
        hedef = kirpma_yolu(yol)
        hedef.parent.mkdir(parents=True, exist_ok=True)
        with Image.open(yol) as kaynak:
            nesne_kirpmasi(kaynak).save(hedef, quality=95)
        if not sessiz and (sira % 200 == 0 or sira == len(eksik)):
            print(f"  nesne kırpma {sira}/{len(eksik)}", flush=True)
    return [str(kirpma_yolu(yol)) for yol in yollar]


def kirpma_yukle(yol):
    """Nesne kırpması (PIL, 448 px): önbellekte varsa oradan, yoksa üretilir (diske yazmaz)."""
    hedef = kirpma_yolu(yol)
    if hedef.exists():
        with Image.open(hedef) as goruntu:
            return goruntu.convert("RGB")
    with Image.open(Path(str(getattr(yol, "yol", yol)))) as kaynak:
        return nesne_kirpmasi(kaynak)
