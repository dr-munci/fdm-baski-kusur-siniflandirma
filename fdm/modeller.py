"""Basit CNN, ImageNet ağırlıklı transfer modelleri ve gün-çekişmeli (DANN) başlık."""
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models

from . import ayarlar


def _evrisim_blogu(giris, cikis):
    return nn.Sequential(
        nn.Conv2d(giris, cikis, kernel_size=3, padding=1, bias=False),
        nn.BatchNorm2d(cikis),
        nn.ReLU(inplace=True),
        nn.MaxPool2d(kernel_size=2),
    )


class BasitCNN(nn.Module):
    """Sıfırdan eğitilen dört bloklu evrişim ağı."""

    def __init__(self, sinif_sayisi=ayarlar.SINIF_SAYISI, dropout=ayarlar.DROPOUT):
        super().__init__()
        self.features = nn.Sequential(
            _evrisim_blogu(3, 32), _evrisim_blogu(32, 64), _evrisim_blogu(64, 128), _evrisim_blogu(128, 256),
        )
        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(dropout), nn.Linear(256, sinif_sayisi),
        )

    def forward(self, girdi):
        return self.classifier(self.features(girdi))


def _mobilenet_v2(sinif_sayisi, onegitimli):
    model = models.mobilenet_v2(weights=models.MobileNet_V2_Weights.DEFAULT if onegitimli else None)
    model.classifier[1] = nn.Linear(model.classifier[1].in_features, sinif_sayisi)
    return model


def _efficientnet_b0(sinif_sayisi, onegitimli):
    model = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.DEFAULT if onegitimli else None)
    model.classifier[1] = nn.Linear(model.classifier[1].in_features, sinif_sayisi)
    return model


def _resnet50(sinif_sayisi, onegitimli):
    model = models.resnet50(weights=models.ResNet50_Weights.DEFAULT if onegitimli else None)
    model.fc = nn.Sequential(nn.Dropout(ayarlar.DROPOUT), nn.Linear(model.fc.in_features, sinif_sayisi))
    return model


def _convnext_tiny(sinif_sayisi, onegitimli):
    model = models.convnext_tiny(weights=models.ConvNeXt_Tiny_Weights.DEFAULT if onegitimli else None)
    model.classifier[2] = nn.Linear(model.classifier[2].in_features, sinif_sayisi)
    return model


_KURUCULAR = {
    "mobilenet_v2": _mobilenet_v2,
    "efficientnet_b0": _efficientnet_b0,
    "resnet50": _resnet50,
    "convnext_tiny": _convnext_tiny,
}
# Gün-çekişmeli eğitim, havuzlanmış özelliği `classifier`a doğrudan verilebilen modellerde tanımlı.
DANN_MODELLERI = ("mobilenet_v2", "efficientnet_b0")


def model_kur(model_adi, onegitimli=True, sinif_sayisi=ayarlar.SINIF_SAYISI):
    """ayarlar.MODELLER içinden bir model kurar (cihaza taşımaz)."""
    if model_adi == "basit_cnn":
        return BasitCNN(sinif_sayisi)
    if model_adi in _KURUCULAR:
        return _KURUCULAR[model_adi](sinif_sayisi, onegitimli)
    raise ValueError(f"Bilinmeyen model: {model_adi}. Seçenekler: {', '.join(ayarlar.MODELLER)}")


def transfer_mi(model_adi):
    return model_adi in _KURUCULAR


def govde_bloklari(model):
    """Gövdeyi girişten çıkışa sıralı bloklar olarak döndürür."""
    if hasattr(model, "features"):
        return list(model.features.children())
    return [model.conv1, model.bn1, model.layer1, model.layer2, model.layer3, model.layer4]  # ResNet


def bas_modulu(model):
    return model.fc if hasattr(model, "fc") else model.classifier


def gomme(model, girdi):
    """Sınıflandırıcıdan önceki havuzlanmış özellik vektörü (MobileNetV2 / EfficientNet)."""
    if not hasattr(model, "features"):
        raise ValueError("Özellik çıkarımı yalnızca features gövdeli modeller için tanımlı")
    return F.adaptive_avg_pool2d(model.features(girdi), 1).flatten(1)


def egitilebilir_parametre(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def asama_ayarla(model, asama, son_blok=None):
    """asama="bas": gövde donuk. asama="ince_ayar": son `son_blok` blok açık (None: tüm gövde)."""
    for parametre in model.parameters():
        parametre.requires_grad = False
    if asama == "ince_ayar":
        bloklar = govde_bloklari(model)
        baslangic = 0 if son_blok is None else max(0, len(bloklar) - son_blok)
        for modul in bloklar[baslangic:]:
            for parametre in modul.parameters():
                parametre.requires_grad = True
    for parametre in bas_modulu(model).parameters():
        parametre.requires_grad = True
    return model


def donuk_bn_uygula(model):
    """Eğitim kipine alır; donuk katmanların BatchNorm istatistikleri kaymasın diye onları eval'de bırakır."""
    model.train()
    for modul in model.modules():
        if isinstance(modul, nn.BatchNorm2d) and not any(p.requires_grad for p in modul.parameters()):
            modul.eval()


class GradyanTersle(torch.autograd.Function):
    """İleri geçişte kimlik; geri geçişte gradyanı -λ ile çarpar (Ganin ve Lempitsky, 2015)."""

    @staticmethod
    def forward(ctx, girdi, guc):
        ctx.guc = guc
        return girdi.view_as(girdi)

    @staticmethod
    def backward(ctx, gradyan):
        return -ctx.guc * gradyan, None


class GunAyirici(nn.Module):
    """Sınıf koşullu gün ayırıcı başlık (DANN).

    Girişine gerçek sınıfın one-hot kodu eklenir: veride gün ile sınıf iç içe olduğu için
    koşulsuz ayırıcı sınıf bilgisini de sildirirdi. Böylece yalnızca sınıfın ötesindeki gün
    bilgisi (kadraj, ışık, filament) bastırılır.
    """

    def __init__(self, ozellik_boyutu, gun_sayisi, sinif_sayisi=ayarlar.SINIF_SAYISI):
        super().__init__()
        self.sinif_sayisi = sinif_sayisi
        self.ag = nn.Sequential(
            nn.Linear(ozellik_boyutu + sinif_sayisi, ayarlar.DANN_GIZLI),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(ayarlar.DANN_GIZLI, gun_sayisi),
        )

    def forward(self, ozellik, etiket, guc):
        ters = GradyanTersle.apply(ozellik, guc)
        kosul = F.one_hot(etiket, self.sinif_sayisi).to(ters.dtype)
        return self.ag(torch.cat([ters, kosul], dim=1))
