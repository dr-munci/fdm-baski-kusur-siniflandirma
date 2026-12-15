"""Veri seti: tarama, denetim, oturum/gün gruplama, bölmeler, katlamalar ve torch yükleyicileri.

Kareler baskı sırasında saniyeler arayla çekildiği için örnek birimi baskı oturumudur:
aynı sınıfta aralarında OTURUM_BOSLUK_DK'dan uzun boşluk olan kareler ayrı oturumdur ve bir
oturum hiçbir zaman iki kümeye bölünmez.

Günlük kullanım (hepsi diskteki kayıttan okur, kayıt yoksa üretip `ciktilar/bolmeler/` altına yazar):
    ornekler()            -> list[Ornek]                      kullanılabilir tüm kareler
    bolme("oturum")       -> {"egitim","dogrulama","test"}    %70/15/15, oturum bazlı
    bolme("rastgele")     -> aynı anahtarlar                  kare bazlı (yalnızca sızıntı deneyi)
    katlamalar("oturum")  -> 3 katlama                        [{"katlama","egitim","dogrulama","test"}]
    katlamalar("gun")     -> 8 katlama                        + "gun": teste ayrılan çekim günü
"""
import hashlib
import itertools
import json
import random
import re
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from PIL import Image, UnidentifiedImageError
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from . import ayarlar
from . import onisleme as _oi

UZANTILAR = {".jpg", ".jpeg", ".png"}
# Dosya adı çekim anını taşır: Image_20231128195336980.jpg -> 2023-11-28 19:53:36.980
ZAMAN_DESENI = re.compile(r"Image_(\d{17})")
PARCALAR = ("egitim", "dogrulama", "test")
TUM_OLASILIK_SINIRI = 20000   # atama sayısı bunu aşmıyorsa tüm olasılıklar denenir
RASTGELE_DENEME = 20000
DENETIM_YOLU = ayarlar.BOLME / "denetim.json"


@dataclass(frozen=True)
class Ornek:
    """Bir kare. `oturum` ör. "Warping_03", `gun` "YYYYMMDD", `zaman` çekim anı (yoksa None)."""

    yol: str
    etiket: int
    sinif: str
    oturum: str
    gun: str
    zaman: datetime | None = None


# --- Genel yardımcılar -----------------------------------------------------------------------

def tohumla(tohum):
    """Python, numpy ve torch rastgeleliğini sabitler."""
    random.seed(tohum)
    np.random.seed(tohum)
    torch.manual_seed(tohum)
    torch.cuda.manual_seed_all(tohum)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def _json_varsayilan(deger):
    if isinstance(deger, np.generic):
        return deger.item()
    if isinstance(deger, np.ndarray):
        return deger.tolist()
    if isinstance(deger, (Path, datetime)):
        return str(deger)
    raise TypeError(f"JSON'a yazılamıyor: {type(deger)}")


def json_yaz(yol, veri, girinti=1):
    """Sözlük/listeyi UTF-8 JSON olarak yazar (numpy değerleri ve Path desteklenir)."""
    yol = Path(yol)
    yol.parent.mkdir(parents=True, exist_ok=True)
    yol.write_text(json.dumps(veri, indent=girinti, ensure_ascii=False, default=_json_varsayilan), encoding="utf-8")
    return yol


def json_oku(yol):
    return json.loads(Path(yol).read_text(encoding="utf-8"))


def goreli(yol):
    """Ana veri klasörüne göreli, / ayraçlı yol (ör. "Cracking/Image_….jpg"); dışındaysa tam yol."""
    try:
        return Path(yol).relative_to(ayarlar.VERI_KLASORU).as_posix()
    except ValueError:
        return str(yol)


def tam_yol(goreli_yol):
    return str(ayarlar.VERI_KLASORU / goreli_yol)


# --- Tarama ve denetim -----------------------------------------------------------------------

def goruntuleri_tara(klasor=None):
    """(yol, etiket, sinif) listesi (sınıf sırası, dosya adı sırası) ve görsel olmayan dosyalar."""
    klasor = Path(klasor or ayarlar.VERI_KLASORU)
    if not klasor.is_dir():
        raise FileNotFoundError(f"Veri klasörü bulunamadı: {klasor}\nBeklenen yapı: <klasör>/<Sınıf>/*.jpg")
    bulunan = sorted(yol.name for yol in klasor.iterdir() if yol.is_dir())
    if bulunan != ayarlar.SINIFLAR:
        raise ValueError(f"Sınıf klasörleri ayarla eşleşmiyor.\nDiskte: {bulunan}\nAyar:   {ayarlar.SINIFLAR}")
    kayitlar, diger = [], []
    for etiket, sinif in enumerate(ayarlar.SINIFLAR):
        for yol in sorted((klasor / sinif).iterdir()):
            if not yol.is_file():
                continue
            if yol.suffix.lower() in UZANTILAR:
                kayitlar.append((yol, etiket, sinif))
            else:
                diger.append(str(yol))
    return kayitlar, diger


def dosya_md5(yol):
    ozet = hashlib.md5()
    with open(yol, "rb") as dosya:
        for parca in iter(lambda: dosya.read(1 << 20), b""):
            ozet.update(parca)
    return ozet.hexdigest()


def _dosya_incele(yol, tam=True):
    """Görüntüyü açar (tam=True ise tümüyle çözer) ve md5 özetini alır."""
    try:
        with Image.open(yol) as goruntu:
            goruntu.verify()
        with Image.open(yol) as goruntu:
            genislik, yukseklik = goruntu.size
            if tam:
                goruntu.load()
    except (UnidentifiedImageError, OSError, ValueError) as hata:
        return {"gecerli": False, "hata": str(hata)}
    return {"gecerli": True, "genislik": genislik, "yukseklik": yukseklik, "md5": dosya_md5(yol)}


def denetle(klasor=None, tam=True, is_parcacigi=8):
    """Dosya sayımı, bozuk dosyalar, bayt bayt aynı kopyalar (_aug ↔ _original) ve boyutlar.

    tam=False görüntüleri tümüyle çözmez (yalnızca başlık + md5); duman testi içindir.
    Yollar veri klasörüne görelidir. Her özdeş gruptan bir kopya (varsa _original) tutulur,
    diğerleri `ayiklanan_dosyalar` listesine girer.
    """
    klasor = Path(klasor or ayarlar.VERI_KLASORU)
    kayitlar, diger = goruntuleri_tara(klasor)
    with ThreadPoolExecutor(is_parcacigi) as havuz:
        bilgiler = list(havuz.map(lambda kayit: _dosya_incele(kayit[0], tam), kayitlar))

    bozuk, genislikler, yukseklikler, ozetler = [], [], [], {}
    for (yol, _, sinif), bilgi in zip(kayitlar, bilgiler):
        ad = Path(yol).relative_to(klasor).as_posix()
        if not bilgi["gecerli"]:
            bozuk.append({"yol": ad, "sinif": sinif, "hata": bilgi["hata"]})
            continue
        genislikler.append(bilgi["genislik"])
        yukseklikler.append(bilgi["yukseklik"])
        ozetler.setdefault(bilgi["md5"], []).append(ad)
    yinelenenler = [grup for grup in ozetler.values() if len(grup) > 1]
    ayiklanan = []
    for grup in yinelenenler:
        ozgun = [ad for ad in grup if "_original" in ad]
        tutulan = ozgun[0] if ozgun else sorted(grup)[0]
        ayiklanan.extend(ad for ad in grup if ad != tutulan)

    sayilar = Counter(sinif for _, _, sinif in kayitlar)
    return {
        "veri_klasoru": goreli_depo(klasor),
        "tam_cozuldu": bool(tam),
        "dosya_sayisi": len(kayitlar),
        "veri_karti_toplam": ayarlar.KART_TOPLAM,
        "veri_karti_sinif_toplami": sum(ayarlar.KART_SAYILARI.values()),
        "siniflar": [{"sinif": sinif, "dosya_sayisi": sayilar[sinif], "veri_karti": ayarlar.KART_SAYILARI[sinif],
                      "fark": sayilar[sinif] - ayarlar.KART_SAYILARI[sinif]} for sinif in ayarlar.SINIFLAR],
        "gorsel_olmayan_dosyalar": diger,
        "bozuk_goruntuler": bozuk,
        "yinelenen_grup_sayisi": len(yinelenenler),
        "yinelenenler": yinelenenler,
        "ayiklanan_dosyalar": sorted(ayiklanan),
        "kullanilabilir_kare": len(kayitlar) - len(bozuk) - len(ayiklanan),
        "genislik": [min(genislikler), max(genislikler)] if genislikler else None,
        "yukseklik": [min(yukseklikler), max(yukseklikler)] if yukseklikler else None,
    }


def goreli_depo(yol):
    """Depo köküne göreli yol (kayıtlara kullanıcı klasörü yazılmasın)."""
    try:
        return Path(yol).resolve().relative_to(ayarlar.DEPO_KOK.resolve()).as_posix()
    except ValueError:
        return str(yol)


def denetim(yeniden=False):
    """Kayıtlı denetim raporu; yoksa (ya da yeniden=True ise) veri taranıp kaydedilir."""
    if DENETIM_YOLU.exists() and not yeniden:
        return json_oku(DENETIM_YOLU)
    print("Veri denetleniyor (1.912 görüntü çözülüyor, ~1–2 dk)…", flush=True)
    rapor = denetle()
    json_yaz(DENETIM_YOLU, rapor)
    return rapor


# --- Zaman, gün, oturum ----------------------------------------------------------------------

def zaman_damgasi(yol):
    """Dosya adındaki çekim anı (datetime) ya da None."""
    eslesme = ZAMAN_DESENI.search(Path(yol).name)
    return datetime.strptime(eslesme.group(1), "%Y%m%d%H%M%S%f") if eslesme else None


def cekim_gunu(yol):
    """Çekim günü (YYYYMMDD). Aynı gün çekilen oturumlar kadraj, ışık ve filamenti paylaşır."""
    eslesme = ZAMAN_DESENI.search(Path(yol).name)
    return eslesme.group(1)[:8] if eslesme else "bilinmiyor"


def oturumlari_ata(kayitlar, bosluk_dk=ayarlar.OTURUM_BOSLUK_DK):
    """(yol, etiket, sinif) kayıtlarının her birine oturum kimliği verir (ör. Warping_03).

    Bir sınıfta zamana göre sıralı iki kare arasında bosluk_dk'dan uzun boşluk varsa yeni
    oturum başlar. Zaman damgası olmayan dosya tek başına bir oturumdur.
    """
    oturumlar = [None] * len(kayitlar)
    for sinif in ayarlar.SINIFLAR:
        zamanli = []
        for sira, (yol, _, ad) in enumerate(kayitlar):
            if ad != sinif:
                continue
            an = zaman_damgasi(yol)
            if an is None:
                oturumlar[sira] = f"{sinif}_{Path(yol).stem}"
            else:
                zamanli.append((an, sira))
        zamanli.sort()
        numara, onceki = 0, None
        for an, sira in zamanli:
            if onceki is not None and (an - onceki).total_seconds() > bosluk_dk * 60:
                numara += 1
            oturumlar[sira] = f"{sinif}_{numara + 1:02d}"
            onceki = an
    return oturumlar


def ornekleri_kur(denetim_raporu, klasor=None):
    """Bozuk dosyalar ve özdeş kopyalar çıkarılmış Ornek listesi (sınıf, dosya adı sırasında)."""
    klasor = Path(klasor or ayarlar.VERI_KLASORU)
    haric = set(denetim_raporu.get("ayiklanan_dosyalar", []))
    haric |= {kayit["yol"] for kayit in denetim_raporu.get("bozuk_goruntuler", [])}
    kayitlar, _ = goruntuleri_tara(klasor)
    kayitlar = [kayit for kayit in kayitlar if Path(kayit[0]).relative_to(klasor).as_posix() not in haric]
    if not kayitlar:
        raise RuntimeError("Kullanılabilir görüntü kalmadı.")
    oturumlar = oturumlari_ata(kayitlar)
    return [Ornek(str(yol), etiket, sinif, oturum, cekim_gunu(yol), zaman_damgasi(yol))
            for (yol, etiket, sinif), oturum in zip(kayitlar, oturumlar)]


_ornek_bellegi = None


def ornekler(yeniden=False):
    """Kullanılabilir tüm kareler (1.895). Süreç içinde bellekte tutulur; kopyası döner."""
    global _ornek_bellegi
    if _ornek_bellegi is None or yeniden:
        _ornek_bellegi = ornekleri_kur(denetim(yeniden))
    return list(_ornek_bellegi)


def komsu_orani(ornek_listesi, saniye=60):
    """Aynı sınıfta bir önceki kareden en çok `saniye` sonra çekilmiş karelerin oranı."""
    yakin = toplam = 0
    for sinif in ayarlar.SINIFLAR:
        anlar = sorted(o.zaman for o in ornek_listesi if o.sinif == sinif and o.zaman is not None)
        toplam += len(anlar)
        yakin += sum((sonraki - onceki).total_seconds() <= saniye for onceki, sonraki in zip(anlar, anlar[1:]))
    return yakin / max(toplam, 1)


def alt_kume(ornek_listesi, oturum_basina=4):
    """Her oturumdan zamana yayılmış birkaç kare: tüm oturumlar, sınıflar ve günler temsil edilir."""
    gruplar = {}
    for ornek in ornek_listesi:
        gruplar.setdefault(ornek.oturum, []).append(ornek)
    secilen = []
    for oturum in sorted(gruplar):
        kareler = sorted(gruplar[oturum], key=lambda o: o.yol)
        adet = min(oturum_basina, len(kareler))
        konumlar = sorted({round(i * (len(kareler) - 1) / max(adet - 1, 1)) for i in range(adet)})
        secilen.extend(kareler[konum] for konum in konumlar)
    return secilen


# --- Bölme algoritması -----------------------------------------------------------------------

def _gruplari_dagit(boyutlar, oranlar, rng):
    """Grupları parçalara dağıtır; kare oranı hedefe en yakın atamayı seçer.

    Grup sayısı yetiyorsa her parça en az bir grup alır. Az grupta tüm olasılıklar, çok
    grupta tohumlu rastgele arama denenir. Eşitlikte son parçası büyük olan seçilir.
    """
    boyutlar = np.asarray(boyutlar)
    parca = len(oranlar)
    toplam = boyutlar.sum()
    hedef = np.asarray(oranlar) * toplam
    hepsi_dolu = len(boyutlar) >= parca
    if parca ** len(boyutlar) <= TUM_OLASILIK_SINIRI:
        adaylar = (np.array(secim) for secim in itertools.product(range(parca), repeat=len(boyutlar)))
    else:
        adaylar = (rng.integers(0, parca, len(boyutlar)) for _ in range(RASTGELE_DENEME))
    en_iyi_anahtar, en_iyi = None, None
    for secim in adaylar:
        if hepsi_dolu and len(set(secim.tolist())) < parca:
            continue
        alinan = np.array([boyutlar[secim == p].sum() for p in range(parca)])
        anahtar = (float((((alinan - hedef) / toplam) ** 2).sum()), -int(alinan[-1]))
        if en_iyi_anahtar is None or anahtar < en_iyi_anahtar:
            en_iyi_anahtar, en_iyi = anahtar, secim.copy()
    return en_iyi


def grup_bolmesi(ornek_listesi, oranlar, adlar, tohum=ayarlar.TOHUM):
    """Her sınıfın oturumlarını ayrı ayrı dağıtır (her parçada her sınıf bulunsun). ad -> Ornek listesi."""
    rng = np.random.default_rng(tohum)
    atama = {}
    for sinif in ayarlar.SINIFLAR:
        boyutlar = Counter(o.oturum for o in ornek_listesi if o.sinif == sinif)
        gruplar = sorted(boyutlar)
        if not gruplar:
            continue
        if len(gruplar) < len(oranlar):
            print(f"Uyarı: {sinif} için yalnızca {len(gruplar)} oturum var; bazı kümeler bu sınıfı içermez.")
        secim = _gruplari_dagit([boyutlar[grup] for grup in gruplar], oranlar, rng)
        for grup, parca in zip(gruplar, secim):
            atama[grup] = adlar[int(parca)]
    return {ad: [o for o in ornek_listesi if atama[o.oturum] == ad] for ad in adlar}


def sizinti_denetle(bolme_sozlugu, parcalar=PARCALAR):
    """Bir oturum birden fazla kümede görünüyorsa hata verir."""
    sahip = {}
    for parca in parcalar:
        for ornek in bolme_sozlugu.get(parca, []):
            onceki = sahip.setdefault(ornek.oturum, parca)
            if onceki != parca:
                raise RuntimeError(f"Oturum {ornek.oturum} hem {onceki} hem {parca} kümesinde.")


def oturum_bolmesi_kur(ornek_listesi, tohum=ayarlar.TOHUM):
    """Oturum bazlı %70/15/15 bölme."""
    oranlar = (ayarlar.EGITIM_ORANI, ayarlar.DOGRULAMA_ORANI, ayarlar.TEST_ORANI)
    sonuc = grup_bolmesi(ornek_listesi, oranlar, PARCALAR, tohum)
    sizinti_denetle(sonuc)
    return sonuc


def rastgele_bolme_kur(ornek_listesi, tohum=ayarlar.TOHUM):
    """Kare bazlı, sınıfa göre katmanlı %70/15/15 bölme. Komşu kareler farklı kümelere düşer;
    yalnızca veri sızıntısını göstermek için kullanılır."""
    from sklearn.model_selection import train_test_split

    sira = np.arange(len(ornek_listesi))
    etiketler = np.array([o.etiket for o in ornek_listesi])
    egitim, kalan = train_test_split(sira, test_size=1.0 - ayarlar.EGITIM_ORANI, stratify=etiketler, random_state=tohum)
    test_payi = ayarlar.TEST_ORANI / (ayarlar.DOGRULAMA_ORANI + ayarlar.TEST_ORANI)
    dogrulama, test = train_test_split(kalan, test_size=test_payi, stratify=etiketler[kalan], random_state=tohum)
    return {ad: [ornek_listesi[i] for i in sorted(secim)]
            for ad, secim in zip(PARCALAR, (egitim, dogrulama, test))}


def _ic_bolme(kalan, tohum):
    """Test dışı kareleri oturum bazında eğitim/doğrulamaya ayırır (doğrulama payı 15/85)."""
    pay = ayarlar.DOGRULAMA_ORANI / (ayarlar.EGITIM_ORANI + ayarlar.DOGRULAMA_ORANI)
    return grup_bolmesi(kalan, (1.0 - pay, pay), ("egitim", "dogrulama"), tohum)


def oturum_katlamalari_kur(ornek_listesi, k=ayarlar.KATLAMA_SAYISI, tohum=ayarlar.TOHUM):
    """Oturum bazlı K katlama: her sınıfın oturumları K parçaya dağıtılır; test oturumları
    eğitimde hiç görülmez. Doğrulama, kalan oturumlardan ayrılır."""
    adlar = tuple(f"k{i + 1}" for i in range(k))
    parcalar = grup_bolmesi(ornek_listesi, [1.0 / k] * k, adlar, tohum)
    sonuc = []
    for numara, ad in enumerate(adlar, start=1):
        testteki = {o.yol for o in parcalar[ad]}
        # Eski sırayla aynı: kalan kareler katlama parçalarının sırasıyla dizilir.
        kalan = [o for diger in adlar if diger != ad for o in parcalar[diger]]
        ic = _ic_bolme(kalan, tohum + numara)
        katlama = {"katlama": numara, "egitim": ic["egitim"], "dogrulama": ic["dogrulama"],
                   "test": [o for o in ornek_listesi if o.yol in testteki]}
        sizinti_denetle(katlama)
        sonuc.append(katlama)
    return sonuc


def gun_katlamalari_kur(ornek_listesi, tohum=ayarlar.TOHUM):
    """Bir günü dışarıda bırak: her katlamada test bir çekim gününün tüm kareleridir.

    Aynı gün çekilen oturumlar kadraj, ışık ve filament rengini paylaştığı için oturum bazlı
    bölme bu ipuçlarını teste taşır; gün bazlı bölme modeli hiç görmediği bir çekim düzeninde
    ölçer. Doğrulama, kalan (eğitim) günlerinin oturumlarından oturum bazında ayrılır.
    """
    sonuc = []
    for numara, gun in enumerate(sorted({o.gun for o in ornek_listesi}), start=1):
        kalan = [o for o in ornek_listesi if o.gun != gun]
        ic = _ic_bolme(kalan, tohum + numara)
        katlama = {"katlama": numara, "gun": gun, "egitim": ic["egitim"], "dogrulama": ic["dogrulama"],
                   "test": [o for o in ornek_listesi if o.gun == gun]}
        sizinti_denetle(katlama)
        sonuc.append(katlama)
    return sonuc


# --- Bölmelerin kaydı ------------------------------------------------------------------------

def bolme_ozeti(bolme_sozlugu, parcalar=PARCALAR):
    """Parça -> {"kare": {sınıf: n, "toplam": n}, "oturum": {sınıf: n, "toplam": n}}."""
    ozet = {}
    for parca in parcalar:
        kareler = bolme_sozlugu[parca]
        kare = Counter(o.sinif for o in kareler)
        oturum = Counter(sinif for sinif, _ in {(o.sinif, o.oturum) for o in kareler})
        ozet[parca] = {
            "kare": {**{s: kare[s] for s in ayarlar.SINIFLAR}, "toplam": len(kareler)},
            "oturum": {**{s: oturum[s] for s in ayarlar.SINIFLAR}, "toplam": sum(oturum.values())},
        }
    return ozet


def _parca_kaydi(kareler, birim):
    if birim == "oturum":
        return sorted({o.oturum for o in kareler})
    return [goreli(o.yol) for o in kareler]


def _parca_coz(kayit, birim, tum_ornekler):
    secilen = set(kayit)
    if birim == "oturum":
        return [o for o in tum_ornekler if o.oturum in secilen]
    return [o for o in tum_ornekler if goreli(o.yol) in secilen]


def _bolme_yolu(ad):
    return ayarlar.BOLME / f"{ad}.json"


def bolme(ad="oturum", yeniden=False):
    """"oturum" ya da "rastgele" bölmesi: {"egitim","dogrulama","test"} -> Ornek listesi."""
    kurucu = {"oturum": oturum_bolmesi_kur, "rastgele": rastgele_bolme_kur}[ad]
    birim = "oturum" if ad == "oturum" else "kare"
    yol = _bolme_yolu(f"bolme_{ad}")
    tum = ornekler()
    if yol.exists() and not yeniden:
        kayit = json_oku(yol)
        return {parca: _parca_coz(kayit["parcalar"][parca], birim, tum) for parca in PARCALAR}
    sonuc = kurucu(tum)
    json_yaz(yol, {"ad": ad, "birim": birim, "tohum": ayarlar.TOHUM,
                   "oranlar": [ayarlar.EGITIM_ORANI, ayarlar.DOGRULAMA_ORANI, ayarlar.TEST_ORANI],
                   "ozet": bolme_ozeti(sonuc),
                   "parcalar": {parca: _parca_kaydi(sonuc[parca], birim) for parca in PARCALAR}})
    return sonuc


def katlamalar(ad="gun", yeniden=False):
    """"oturum" (3 katlama) ya da "gun" (bir günü dışarıda bırak, 8 katlama).

    Her katlama: {"katlama": no, ["gun": "YYYYMMDD"], "egitim", "dogrulama", "test"} (Ornek listeleri).
    """
    kurucu = {"oturum": oturum_katlamalari_kur, "gun": gun_katlamalari_kur}[ad]
    yol = _bolme_yolu(f"katlamalar_{ad}")
    tum = ornekler()
    if yol.exists() and not yeniden:
        sonuc = []
        for kayit in json_oku(yol)["katlamalar"]:
            katlama = {"katlama": kayit["katlama"]}
            if "gun" in kayit:
                katlama["gun"] = kayit["gun"]
            katlama.update({parca: _parca_coz(kayit[parca], "oturum", tum) for parca in PARCALAR})
            sonuc.append(katlama)
        return sonuc
    sonuc = kurucu(tum)
    kayitlar = []
    for katlama in sonuc:
        kayit = {anahtar: katlama[anahtar] for anahtar in ("katlama", "gun") if anahtar in katlama}
        kayit["ozet"] = bolme_ozeti(katlama)
        kayit.update({parca: _parca_kaydi(katlama[parca], "oturum") for parca in PARCALAR})
        kayitlar.append(kayit)
    json_yaz(yol, {"ad": ad, "birim": "oturum", "tohum": ayarlar.TOHUM, "katlamalar": kayitlar})
    return sonuc


# --- torch veri kümesi -----------------------------------------------------------------------

def donusumler(onisleme):
    """(eğitim, değerlendirme) dönüşümleri.

    Kenarlarda görülen eğilme ve platform kaçması kesilmesin diye büyük kırpma yok; yalnızca
    hafif ölçek/kaydırma. Renk ve bulanıklık, oturumlar arası ışık ve odak farkını taklit eder.
    """
    boyut = tuple(onisleme.boyut)
    normalle = transforms.Normalize(ayarlar.IMAGENET_ORT, ayarlar.IMAGENET_STD)
    egitim = transforms.Compose([
        transforms.Resize(boyut),
        transforms.RandomHorizontalFlip(),
        transforms.RandomAffine(degrees=10, translate=(0.05, 0.05), scale=(0.9, 1.1)),
        transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.3, hue=0.03),
        transforms.RandomApply([transforms.GaussianBlur(kernel_size=5, sigma=(0.1, 1.5))], p=0.2),
        transforms.ToTensor(),
        normalle,
        transforms.RandomErasing(p=0.2, scale=(0.02, 0.08)),
    ])
    degerlendirme = transforms.Compose([transforms.Resize(boyut), transforms.ToTensor(), normalle])
    return egitim, degerlendirme


class GoruntuKumesi(Dataset):
    """(tensör, etiket, yol) döndürür. Görüntü önbellekte varsa oradan, yoksa kaynaktan ön işlenir."""

    def __init__(self, ornek_listesi, onisleme, donusum):
        self.ornekler = list(ornek_listesi)
        self.onisleme = onisleme
        self.donusum = donusum

    def __len__(self):
        return len(self.ornekler)

    def __getitem__(self, sira):
        ornek = self.ornekler[sira]
        goruntu = _oi.yukle(ornek.yol, self.onisleme)
        return self.donusum(goruntu), ornek.etiket, ornek.yol


def yukleyici(ornek_listesi, onisleme, egitim=False, tohum=ayarlar.TOHUM, parti=None, isci=None, donusum=None):
    """DataLoader. egitim=True: artırma + karıştırma + kalıcı işçi süreçleri; değilse sıralı, tek süreç.

    İşçi süreçleri yalnızca eğitim yükleyicisinde: doğrulama/test küçük ve artırmasız; Windows'ta
    her epokta yeni süreç açmak onları ana süreçten yavaş yapar.
    donusum verilirse standart dönüşümün yerine kullanılır (ör. gri ton testi).
    """
    egitim_d, degerlendirme_d = donusumler(onisleme)
    if donusum is not None:
        egitim_d = degerlendirme_d = donusum
    isci = (ayarlar.ISCI_SAYISI if isci is None else isci) if egitim else 0
    uretec = torch.Generator()
    uretec.manual_seed(tohum)
    return DataLoader(
        GoruntuKumesi(ornek_listesi, onisleme, egitim_d if egitim else degerlendirme_d),
        batch_size=parti or ayarlar.PARTI,
        shuffle=egitim,
        num_workers=isci,
        persistent_workers=isci > 0,
        pin_memory=ayarlar.CIHAZ == "cuda",
        generator=uretec if egitim else None,
    )
