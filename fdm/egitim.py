"""ESA eğitimi: iki aşamalı transfer (baş → ince ayar), erken durdurma, isteğe bağlı DANN.

Transfer modelleri önce yalnızca son katmanla, ardından gövde düşük öğrenme oranıyla ince
ayarlanarak eğitilir; basit CNN tek aşamada eğitilir. Doğrulama kaybı SABIR epok iyileşmezse
aşama durur; en düşük doğrulama kayıplı ağırlık saklanır. Kayıp, sınıf frekansının tersiyle
ağırlıklı ve etiket yumuşatmalı çapraz entropidir. GPU'da bfloat16 karışık hassasiyet kullanılır.

Windows'ta eğitim yükleyicisi işçi süreçleri açar: çağıran betik `if __name__ == "__main__":`
koruması altında çalışmalıdır (fdm.asama.calistir bunu sağlar).
"""
import gc
import math
import time
from copy import deepcopy
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import Adam
from torch.optim.lr_scheduler import ReduceLROnPlateau

from . import ayarlar, modeller, veri
from . import onisleme as _oi


def sinif_agirliklari(ornekler, sinif_sayisi=ayarlar.SINIF_SAYISI):
    """Ters frekans ağırlığı: N / (K · n_c). Ortalama ağırlık 1 civarında kalır."""
    sayilar = torch.zeros(sinif_sayisi)
    for ornek in ornekler:
        sayilar[ornek.etiket] += 1
    sayilar = sayilar.clamp(min=1)
    return sayilar.sum() / (sinif_sayisi * sayilar)


class _GunCekismesi:
    """Gün ayırıcı başlığı ve gradyan tersleme gücünün çizelgesini tutar."""

    def __init__(self, egitim_ornekleri, cihaz):
        self.gun = {o.yol: o.gun for o in egitim_ornekleri}
        gunler = sorted(set(self.gun.values()))
        self.sira = {gun: i for i, gun in enumerate(gunler)}
        self.cihaz = cihaz
        self.guc = 0.0
        self.bas = None

    def kur(self, ozellik_boyutu):
        if self.bas is None:
            self.bas = modeller.GunAyirici(ozellik_boyutu, len(self.sira)).to(self.cihaz)
        return self.bas

    def ilerleme(self, oran):
        # Ganin ve Lempitsky çizelgesi: başta zayıf, eğitim ilerledikçe güçlenir.
        self.guc = ayarlar.DANN_LAMBDA * (2.0 / (1.0 + math.exp(-10.0 * oran)) - 1.0)

    def kayip(self, ozellik, etiketler, yollar):
        gunler = torch.tensor([self.sira[self.gun[yol]] for yol in yollar], device=self.cihaz)
        return F.cross_entropy(self.bas(ozellik, etiketler, self.guc).float(), gunler)


def _macro_f1(gercek, tahmin, sinif_sayisi=ayarlar.SINIF_SAYISI):
    from .degerlendirme import macro_f1

    return macro_f1(np.asarray(gercek), np.asarray(tahmin), sinif_sayisi)


def _epok(model, yukleyici, olcut, cihaz, eniyileyici=None, cekisme=None):
    """Bir epok; (ortalama kayıp, doğruluk, macro-F1). eniyileyici None ise değerlendirme."""
    egitimde = eniyileyici is not None
    if egitimde:
        modeller.donuk_bn_uygula(model)
    else:
        model.eval()
    amp = cihaz.type == "cuda"
    toplam_kayip, gercek, tahmin = 0.0, [], []
    for goruntuler, etiketler, yollar in yukleyici:
        goruntuler, etiketler = goruntuler.to(cihaz), etiketler.to(cihaz)
        if egitimde:
            eniyileyici.zero_grad(set_to_none=True)
        with torch.set_grad_enabled(egitimde), torch.autocast(cihaz.type, dtype=torch.bfloat16, enabled=amp):
            if egitimde and cekisme is not None:
                ozellik = modeller.gomme(model, goruntuler)
                logit = model.classifier(ozellik)
                kayip = olcut(logit.float(), etiketler) + cekisme.kayip(ozellik, etiketler, yollar)
            else:
                logit = model(goruntuler)
                kayip = olcut(logit.float(), etiketler)
            if egitimde:
                kayip.backward()
                eniyileyici.step()
        toplam_kayip += kayip.item() * goruntuler.size(0)
        gercek.extend(etiketler.tolist())
        tahmin.extend(logit.argmax(dim=1).tolist())
    adet = max(len(gercek), 1)
    dogruluk = float(np.mean(np.array(gercek) == np.array(tahmin))) if gercek else 0.0
    return toplam_kayip / adet, dogruluk, (_macro_f1(gercek, tahmin) if gercek else 0.0)


def _asama(model, ad, etiket, yukleyiciler, olcut, cihaz, epok, ogrenme_orani, gecmis, en_iyi, cekisme):
    """Bir eğitim aşaması (bas / ince_ayar / tum). Güncel en iyi durumu döndürür."""
    parametreler = [p for p in model.parameters() if p.requires_grad]
    if cekisme is not None:
        with torch.no_grad():
            ornek = next(iter(yukleyiciler["dogrulama"]))[0][:2].to(cihaz)
            boyut = modeller.gomme(model.eval(), ornek).shape[1]
        parametreler += list(cekisme.kur(boyut).parameters())
    eniyileyici = Adam(parametreler, lr=ogrenme_orani, weight_decay=ayarlar.AGIRLIK_AZALTMA)
    cizelge = ReduceLROnPlateau(eniyileyici, mode="min", factor=0.5, patience=2)
    asama_en_iyi, kotu_epok = float("inf"), 0
    for e in range(1, epok + 1):
        baslangic = time.time()
        if cekisme is not None:
            cekisme.ilerleme((e - 1) / max(1, epok - 1))
            cekisme.bas.train()
        e_kayip, e_dogruluk, e_f1 = _epok(model, yukleyiciler["egitim"], olcut, cihaz, eniyileyici, cekisme)
        d_kayip, d_dogruluk, d_f1 = _epok(model, yukleyiciler["dogrulama"], olcut, cihaz)
        cizelge.step(d_kayip)
        iyilesti = d_kayip < gecmis["en_iyi_dogrulama_kayip"]
        if iyilesti:
            gecmis["en_iyi_dogrulama_kayip"] = d_kayip
            gecmis["en_iyi_dogrulama_f1"] = d_f1
            gecmis["en_iyi_epok"] = len(gecmis["egitim_kayip"]) + 1
            gecmis["en_iyi_asama"] = ad
            en_iyi = deepcopy(model.state_dict())
        for anahtar, deger in (("egitim_kayip", e_kayip), ("dogrulama_kayip", d_kayip),
                               ("egitim_dogruluk", e_dogruluk), ("dogrulama_dogruluk", d_dogruluk),
                               ("egitim_macro_f1", e_f1), ("dogrulama_macro_f1", d_f1),
                               ("ogrenme_orani", eniyileyici.param_groups[0]["lr"]), ("asama", ad)):
            gecmis[anahtar].append(deger)
        print(f"[{etiket} | {ad}] epok {e}/{epok}  eğitim kayıp {e_kayip:.4f} doğr. {e_dogruluk:.3f}  "
              f"doğrulama kayıp {d_kayip:.4f} doğr. {d_dogruluk:.3f} macro-F1 {d_f1:.3f}  "
              f"{time.time() - baslangic:.0f} sn" + ("  en iyi" if iyilesti else ""), flush=True)
        # Erken durdurma aşama içinde sayılır: aşamanın kendi en iyisi SABIR epok geçilmezse durur.
        if d_kayip < asama_en_iyi:
            asama_en_iyi, kotu_epok = d_kayip, 0
        else:
            kotu_epok += 1
            if kotu_epok >= ayarlar.SABIR:
                print(f"Doğrulama kaybı {ayarlar.SABIR} epok iyileşmedi; aşama durdu.", flush=True)
                break
    return en_iyi


def _egit(model_adi, egitim, dogrulama, onisleme, tohum, dann, hizli, etiket=None, parti=None):
    """Modeli kurup eğitir; (en iyi ağırlıkları yüklenmiş model, geçmiş) döner."""
    if dann and model_adi not in modeller.DANN_MODELLERI:
        raise ValueError(f"DANN yalnızca {modeller.DANN_MODELLERI} için tanımlı")
    basla = time.time()
    veri.tohumla(tohum)
    cihaz = torch.device(ayarlar.CIHAZ)
    _oi.onbellek_hazirla(list(egitim) + list(dogrulama), onisleme, sessiz=True)
    yukleyiciler = {
        "egitim": veri.yukleyici(egitim, onisleme, egitim=True, tohum=tohum, isci=0 if hizli else None, parti=parti),
        "dogrulama": veri.yukleyici(dogrulama, onisleme, parti=parti),
    }
    agirlik = sinif_agirliklari(egitim).to(cihaz) if ayarlar.SINIF_AGIRLIKLI else None
    olcut = nn.CrossEntropyLoss(weight=agirlik, label_smoothing=ayarlar.ETIKET_YUMUSATMA)
    cekisme = _GunCekismesi(egitim, cihaz) if dann else None
    etiket = etiket or model_adi
    gecmis = {anahtar: [] for anahtar in (
        "egitim_kayip", "dogrulama_kayip", "egitim_dogruluk", "dogrulama_dogruluk",
        "egitim_macro_f1", "dogrulama_macro_f1", "ogrenme_orani", "asama")}
    gecmis.update(en_iyi_dogrulama_kayip=float("inf"), en_iyi_dogrulama_f1=0.0, en_iyi_epok=0, en_iyi_asama=None)
    ortak = dict(etiket=etiket, yukleyiciler=yukleyiciler, olcut=olcut, cihaz=cihaz, gecmis=gecmis, cekisme=cekisme)

    model = modeller.model_kur(model_adi, onegitimli=True).to(cihaz)
    if modeller.transfer_mi(model_adi):
        modeller.asama_ayarla(model, "bas")
        en_iyi = _asama(model, "bas", epok=1 if hizli else ayarlar.BAS_EPOK,
                        ogrenme_orani=ayarlar.OGRENME_ORANI, en_iyi=None, **ortak)
        model.load_state_dict(en_iyi)
        modeller.asama_ayarla(model, "ince_ayar", ayarlar.INCE_AYAR_SON_BLOK.get(model_adi))
        en_iyi = _asama(model, "ince_ayar", epok=1 if hizli else ayarlar.INCE_AYAR_EPOK,
                        ogrenme_orani=ayarlar.INCE_AYAR_OGRENME_ORANI, en_iyi=en_iyi, **ortak)
    else:
        en_iyi = _asama(model, "tum", epok=2 if hizli else ayarlar.EPOK,
                        ogrenme_orani=ayarlar.OGRENME_ORANI, en_iyi=None, **ortak)
    model.load_state_dict(en_iyi)
    model.eval()
    gecmis.update(model=model_adi, onisleme=onisleme.sozluk(), tohum=tohum, dann=bool(dann), hizli=bool(hizli),
                  parti=parti or ayarlar.PARTI,
                  egitim_kare=len(egitim), dogrulama_kare=len(dogrulama), sure_sn=round(time.time() - basla, 1))
    del yukleyiciler
    return model, gecmis


def egit(model_adi, egitim, dogrulama, onisleme, tohum=ayarlar.TOHUM, cikti_yolu=None, dann=False, hizli=False,
         parti=None):
    """Bir modeli eğitir ve en iyi ağırlığı `cikti_yolu`na (.pth) yazar; eğitim geçmişini döndürür.

    parti: parti boyutu (varsayılan ayarlar.PARTI; 8 GB GPU'da 384 px için küçültülür).

    egitim, dogrulama: Ornek listeleri. Ağırlıkla birlikte model adı, ön işleme ve sınıflar
    kaydedilir; geçmiş ayrıca `<cikti_yolu>.json` olarak yazılır. hizli=True: 1 + 1 epok.
    Geçmiş anahtarları: egitim_kayip, dogrulama_kayip, egitim_dogruluk, dogrulama_dogruluk,
    egitim_macro_f1, dogrulama_macro_f1, ogrenme_orani, asama (epok başına listeler) ve
    en_iyi_epok, en_iyi_dogrulama_kayip, en_iyi_dogrulama_f1, sure_sn.
    """
    model, gecmis = _egit(model_adi, egitim, dogrulama, onisleme, tohum, dann, hizli, parti=parti)
    if cikti_yolu is not None:
        cikti_yolu = Path(cikti_yolu)
        cikti_yolu.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"durum": model.state_dict(), "model_adi": model_adi, "onisleme": onisleme.sozluk(),
                    "siniflar": ayarlar.SINIFLAR, "tohum": tohum, "dann": bool(dann),
                    "en_iyi_epok": gecmis["en_iyi_epok"],
                    "en_iyi_dogrulama_kayip": gecmis["en_iyi_dogrulama_kayip"]}, cikti_yolu)
        veri.json_yaz(cikti_yolu.with_suffix(".json"), gecmis)
    del model
    _bellegi_bosalt()
    return gecmis


def _bellegi_bosalt():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def model_yukle(agirlik_yolu):
    """Kayıtlı ağırlığı yükler; (eval kipinde model, OnIsleme, kayıt sözlüğü) döner."""
    kayit = torch.load(agirlik_yolu, map_location=ayarlar.CIHAZ, weights_only=False)
    model = modeller.model_kur(kayit["model_adi"], onegitimli=False, sinif_sayisi=len(kayit["siniflar"]))
    model.load_state_dict(kayit.pop("durum"))
    return model.to(ayarlar.CIHAZ).eval(), ayarlar.OnIsleme.sozlukten(kayit["onisleme"]), kayit


def _ornek_yap(deger):
    """Ornek ya da yol -> Ornek (yol verilirse etiket -1)."""
    return deger if hasattr(deger, "yol") else veri.Ornek(str(deger), -1, "", "", "", None)


@torch.no_grad()
def olasilik_hesapla(model, ornekler, onisleme, parti=None, donusum=None):
    """Softmax olasılıkları (N × sınıf, float32). ornekler: Ornek ya da yol listesi.

    donusum verilirse standart değerlendirme dönüşümünün yerine kullanılır (ör. gri ton testi)."""
    cihaz = next(model.parameters()).device
    model.eval()
    parcalar = []
    for goruntuler, _, _ in veri.yukleyici([_ornek_yap(o) for o in ornekler], onisleme, parti=parti, donusum=donusum):
        with torch.autocast(cihaz.type, dtype=torch.bfloat16, enabled=cihaz.type == "cuda"):
            logit = model(goruntuler.to(cihaz))
        parcalar.append(F.softmax(logit.float(), dim=1).cpu().numpy())
    return np.concatenate(parcalar) if parcalar else np.zeros((0, ayarlar.SINIF_SAYISI), dtype=np.float32)


def tahmin_et(agirlik_yolu, ornekler, onbellek=True):
    """Kayıtlı modelle, eğitildiği ön işlemeyle tahmin: olasılıklar (N × sınıf).

    onbellek=True ön işlenmiş görüntüleri diske yazar (tekrar kullanılacak kümeler için);
    tek seferlik görüntülerde False verin.
    """
    model, onisleme, _ = model_yukle(agirlik_yolu)
    if onbellek:
        _oi.onbellek_hazirla(ornekler, onisleme, sessiz=True)
    olasilik = olasilik_hesapla(model, ornekler, onisleme)
    del model
    _bellegi_bosalt()
    return olasilik


def katlama_klasoru(etiket, hizli=False):
    """Katlama sonuçlarının klasörü: ciktilar/katlamalar/<etiket> (hızlı kipte ciktilar/hizli/katlamalar/<etiket>)."""
    return (ayarlar.HIZLI / "katlamalar" if hizli else ayarlar.KATLAMA) / etiket


def katlamali_calistir(model_adi, katlamalar, onisleme, etiket, tohum=ayarlar.TOHUM, dann=False, hizli=False,
                       yeniden=False, parti=None):
    """Her katlamada modeli eğitip test tahminlerini `<katlama_klasoru>/<model>_k<N>.json` olarak yazar.

    katlamalar: veri.katlamalar("oturum" | "gun") çıktısı. Var olan katlama dosyası atlanır
    (yeniden=True ya da hizli=True ise baştan hesaplanır). Katlama N'in eğitim tohumu tohum + N'dir;
    ikinci tohum için ayrı bir etiketle ayarlar.TOHUMLAR[1] verin (bölme değişmez).
    hizli=True: ilk 2 katlama, her kümeden oturum başına birkaç kare, 1 + 1 epok.
    parti: parti boyutu (varsayılan ayarlar.PARTI).
    Dosya: {model, etiket, katlama, gun, tohum, onisleme, dann, en_iyi_epok, dogrulama_kayip,
    sure_sn, y_gercek, y_tahmin, olasilik, yollar, oturumlar, gunler}. Sonuç sözlüklerinin listesi döner.
    """
    klasor = katlama_klasoru(etiket, hizli)
    if hizli:
        katlamalar = [{**k, **{p: veri.alt_kume(k[p], 3) for p in veri.PARCALAR}} for k in katlamalar[:2]]
    sonuclar = []
    for katlama in katlamalar:
        numara = katlama["katlama"]
        yol = klasor / f"{model_adi}_k{numara}.json"
        if yol.exists() and not (yeniden or hizli):
            print(f"{etiket} / {model_adi} katlama {numara} kayıtlı, atlanıyor.", flush=True)
            sonuclar.append(veri.json_oku(yol))
            continue
        print(f"\n=== {etiket} | {model_adi} | katlama {numara}/{len(katlamalar)}"
              + (f" | gün {katlama['gun']}" if "gun" in katlama else "") + " ===", flush=True)
        model, gecmis = _egit(model_adi, katlama["egitim"], katlama["dogrulama"], onisleme,
                              tohum + numara, dann, hizli, etiket=f"{etiket} k{numara}", parti=parti)
        test = katlama["test"]
        _oi.onbellek_hazirla(test, onisleme, sessiz=True)
        olasilik = olasilik_hesapla(model, test, onisleme, parti=parti)
        y_gercek = [o.etiket for o in test]
        y_tahmin = olasilik.argmax(axis=1).tolist()
        sonuc = {
            "model": model_adi, "etiket": etiket, "katlama": numara, "gun": katlama.get("gun"),
            "tohum": tohum + numara, "onisleme": onisleme.sozluk(), "dann": bool(dann), "hizli": bool(hizli),
            "en_iyi_epok": gecmis["en_iyi_epok"], "dogrulama_kayip": gecmis["en_iyi_dogrulama_kayip"],
            "sure_sn": gecmis["sure_sn"],
            "y_gercek": y_gercek, "y_tahmin": y_tahmin, "olasilik": np.round(olasilik, 4).tolist(),
            "yollar": [o.yol for o in test], "oturumlar": [o.oturum for o in test], "gunler": [o.gun for o in test],
        }
        veri.json_yaz(yol, sonuc, girinti=None)
        dogruluk = float(np.mean(np.array(y_gercek) == np.array(y_tahmin)))
        print(f"Katlama {numara} test: {len(test)} kare, doğruluk {dogruluk:.3f}, "
              f"macro-F1 {_macro_f1(y_gercek, y_tahmin):.3f}", flush=True)
        sonuclar.append(sonuc)
        # İşçi süreçlerini ve GPU belleğini bir sonraki katlamadan önce bırak.
        del model
        _bellegi_bosalt()
    return sonuclar
