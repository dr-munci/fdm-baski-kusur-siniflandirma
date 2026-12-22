"""Anlatının tek kaynağı: her deney neden yapıldı, ne bulundu, hangi soruyu açtı (sunumla aynı sıra).

Metinlerdeki sayılar sonuç dosyalarından okunur; aşama henüz çalışmadıysa bulgu None döner.
"""
from dataclasses import dataclass
from typing import Callable

import ortak
from ortak import ham, tr, yuzde

SORU = "Baskı sırasında çekilen tek bir fotoğraftan kusurun türü, modelin hiç görmediği bir çekim gününde de tanınabilir mi?"


@dataclass(frozen=True)
class Adim:
    kisa: str
    ad: str              # adım seçicideki kısa ad
    neden: str
    bulgu: Callable      # () -> metin
    sonra: str
    skor: Callable = lambda: None   # tabloda gösterilen macro-F1
    yontem: str = ""     # bu adımda ilk kez geçen yöntemin tek cümlelik açıklaması


def _a02():
    m = ham("a02", "modeller", "mobilenet_v2", "test")
    return (f"MobileNetV2 doğruluğu {yuzde(m['dogruluk'])}. Ama her test karesinin en yakın eğitim karesi yaklaşık "
            f"{ham('a02', 'sizinti', 'zaman_farki_medyan_sn'):.0f} sn uzakta: test, eğitimin kopyası.")


def _cd(model):
    return ham("a03", "modeller", model, "cd", "macro_f1_ort")


def _a03():
    return (f"Sıfırdan eğitilen CNN {tr(_cd('basit_cnn'), 2)}; ImageNet'ten transfer {tr(_cd('mobilenet_v2'), 2)}–"
            f"{tr(_cd('efficientnet_b0'), 2)}. Transfer şart, ama yetmiyor.")


def _a04():
    degerler = [d["tam_224"]["macro_f1_ort"] for d in ham("a04", "modeller").values() if d.get("tam_224")]
    buyuk = ham("a04", "modeller", "efficientnet_b0", "tam_384", "macro_f1_ort")
    return (f"2 milyondan 28 milyon parametreye çıkmak skoru {tr(min(degerler), 2)}–{tr(max(degerler), 2)} bandından çıkarmıyor; "
            f"384 piksel de {tr(buyuk, 2)}, fark sapmanın içinde.")


def _a05():
    etki = ham("a05", "gun_etkisi", "efficientnet_b0")
    return (f"Aynı günden baskı eğitimde varsa doğruluk {yuzde(etki['gorulmus']['dogruluk'], 0)}, yoksa "
            f"{yuzde(etki['yeni']['dogruluk'], 0)}. Grad-CAM'e göre dikkatin {yuzde(ham('a05', 'ust_bant_dikkat', 'efficientnet_b0', 'ortalama'), 0)} "
            "kadarı baskı kafası bandında (bant karenin %30'u; tek başına güçlü kanıt değil). Renk silinince skor düşüyor.")


def _a06():
    d = [v["cd"]["macro_f1_ort"] for v in ham("a06", "onislemeler").values()]
    return (f"Dikkat parçaya iniyor, ama skorlar {tr(min(d), 2)}–{tr(max(d), 2)} arasında ve bu sapmayla fark kanıt sayılmaz. "
            "Görülmüş gün ile yeni gün arasındaki fark da sürüyor.")


def _a07():
    o = ham("a07", "ozet")
    return (f"Dürüst ölçütte ESA {tr(o['tam']['macro_f1'])}. DANN {tr(o['dann']['macro_f1'])}, nesne maskesi "
            f"{tr(o['nesne']['macro_f1'])}: hiçbiri ölçülebilir kazanç vermiyor.")


def _a08():
    o = ham("a08", "ozet")
    return (f"Tam karede {tr(o['tam']['macro_f1'])}, nesneye yakınlaşınca {tr(o['obje']['macro_f1'])}; 4 sınıfta "
            f"{tr(o['obje']['macro_f1_4'])}. Ama Layer_shifting F1 = {tr(o['obje']['sinif_f1']['Layer_shifting'], 2)}.")


def _a09():
    return (f"Layer_shifting F1 {ortak.rapor('a09', 'ls_f1_sentetiksiz')} → {ortak.rapor('a09', 'ls_f1_ana')}; 5 sınıf macro-F1 "
            f"{ortak.rapor('a09', 'macro_f1_sentetiksiz')} → {ortak.rapor('a09', 'macro_f1_ana')}.")


def _a10():
    m = ham("a10", "modeller")
    skor = lambda ad, girdi="ozellik": next(x["macro_f1"] for x in m if x["model"].startswith(ad) and x["girdi"] == girdi)
    piksel = [x["macro_f1"] for x in m if x["girdi"] == "piksel"]
    return (f"Klasik YSA'larda en iyi ADALINE ({tr(skor('ADALINE (LMS)'))}); YSA dışında lojistik regresyon ve doğrusal SVM "
            f"({tr(skor('SVM, doğrusal'))}). MLP {tr(skor('MLP'))}, Random Forest {tr(skor('Random Forest'))}. Ham pikselle hepsi "
            f"{tr(min(piksel), 2)}–{tr(max(piksel), 2)}: belirleyici olan girdi.")


def pencere(k=10):
    return next((p for p in ham("a11", "pencere_tablosu", varsayilan=[]) if p.get("pencere") == k), {})


def esik(e=0.7):
    return next((x for x in ham("a11", "esik_tablosu", varsayilan=[]) if x.get("esik") == e), {})


def _a11():
    return (f"0,70 eşiğiyle karelerin {yuzde(esik()['kapsama'], 0)} kadarında karar veriliyor, bunlarda doğruluk "
            f"{yuzde(esik()['dogruluk'], 0)}. Son 10 karenin ortalaması macro-F1'i {tr(ham('a09', 'ana', 'macro_f1'))} → "
            f"{tr(pencere()['macro_f1'])} yapıyor.")


ADIMLAR = [
    Adim("a02", "Rastgele bölme",
         "Bu veri setiyle yapılan çalışmalardaki gibi başladık: kareleri rastgele bölüp ESA eğitmek. Amaç görevin ne kadar zor olduğunu görmek.",
         _a02, "Skor fazla iyi. Aynı baskının kareleri iki kümeye düşmemeli: oturuma göre bölüp yeniden ölçelim.",
         lambda: ham("a02", "modeller", "mobilenet_v2", "test", "macro_f1")),
    Adim("a03", "Temel ESA",
         "Görüntü sınıflandırmada standart YSA, evrişimli ağdır (ESA). Az veride sıfırdan eğitim mi, ImageNet'ten transfer mi daha iyi?",
         _a03, "Skor neden düşük? Model küçük ya da çözünürlük yetersiz olabilir.", lambda: _cd("efficientnet_b0"),
         "Transfer öğrenme: ImageNet'te öğrenilmiş ağırlıklarla başlayıp ağı bizim karelerimizle ince ayarlamak."),
    Adim("a04", "Büyük model",
         "Düşük skorun sebebi ağın kapasitesi ya da 224 piksellik giriş olabilir. Büyütmek en kolay ilk denemedir.",
         _a04, "Kapasite sınır değil. Belki model yanlış şeye bakıyor: ölçelim.",
         lambda: ham("a04", "modeller", "efficientnet_b0", "tam_384", "macro_f1_ort")),
    Adim("a05", "Neye bakıyor?",
         "Büyük model kazandırmadı. Şüphe: model kusura değil gün, ışık, renk ya da baskı kafası gibi ipuçlarına yaslanıyor. Grad-CAM, renk testi ve gün testi bunu ölçer.",
         _a05, "İki yol var: girişi kusurun bölgesine daraltmak ve ölçütü gün bazlı yapmak.",
         yontem="Grad-CAM: modelin kararını görüntünün hangi bölgesinin etkilediğini ısı haritası olarak gösterir."),
    Adim("a06", "Maskeleme",
         "Grad-CAM dikkatin bir kısmını baskı kafasında gösterdi. Model görmediği şeye yaslanamaz: kafayı örtüp yalnızca parçayı bırakalım.",
         _a06, "Doğru yere bakmak yetmiyor, gün izi kalıyor. Günü tamamen dışarıda bırakarak ölçelim ve gün bilgisini eğitimde silmeyi deneyelim.",
         lambda: ham("a06", "onislemeler", "bant_nesne_224x560", "cd", "macro_f1_ort"),
         "Nesne maskesi: renkli filament renk eşiğiyle, gri filament SAM ile arka plandan ayrılır; geri kalan pikseller örtülür."),
    Adim("a07", "Gün bazlı ölçüm",
         "Aynı günün baskısı eğitimdeyse sonuç iyimser çıkıyor. Bundan sonra bir çekim günü tamamen dışarıda bırakılıyor. Aynı anda DANN ile gün bilgisini eğitimde silmeyi deniyoruz.",
         _a07, "ESA ince ayarı burada tıkandı. 40 baskıyla milyonlarca ağırlığı ayarlamak yerine hazır bir temsil kullanırsak?",
         lambda: ham("a07", "ozet", "tam", "macro_f1"),
         "DANN (gün-çekişmeli eğitim): ağ kusuru tanırken günü tanıyamaz hâle getirilmeye çalışılır."),
    Adim("a08", "DINOv2",
         "İnce ayar az veride güne uyuyor. Genel bir temsili dondurup yalnızca doğrusal bir katman öğretelim; maskelemedeki nesne fikrini de tam çözünürlükle geri getirelim.",
         _a08, "Dört sınıfta iyi, ama Layer_shifting hiç bulunamıyor. Neden?", lambda: ham("a08", "ozet", "obje", "macro_f1"),
         "DINOv2: etiketsiz milyonlarca görüntüyle eğitilmiş hazır ağ. Burada donuktur; her kareyi 1536 sayıya çevirir."),
    Adim("a09", "Sentetik kayma",
         "Layer_shifting yalnız 2 günde ve Cracking ile aynı parçada çekilmiş; bir gün teste ayrılınca eğitimde tek gün kalıyor. Yeni baskı yok, örneği biz üretelim.",
         _a09, "Ana model hazır. Peki kazanç sınıflandırıcıdan mı, girdiden mi geliyor? Dersteki klasik YSA'lar aynı girdiyle ne yapar?",
         lambda: ham("a09", "ana", "macro_f1")),
    Adim("a10", "Klasik YSA",
         "Dersin konusu klasik YSA. Aynı girdide klasik YSA'ları ve YSA dışı yöntemleri, bir de ham pikseli karşılaştırarak belirleyici olanı bulalım.",
         _a10, "Doğrusal modeller en iyi ve aralarındaki fark gürültü düzeyinde. Olasılık verdiği için lojistik regresyon kaldı; bu olasılıklarla güveni yönetelim.",
         lambda: max((x["macro_f1"] for x in ham("a10", "modeller", varsayilan=[])), default=None)),
    Adim("a11", "Eşik ve oylama",
         "Yeni bir günde model yanlışlarına da yüksek güven veriyor. Gerçek kullanımda ise kareler 30 saniyede bir art arda geliyor.",
         _a11, "Parçalar tamam. Şimdi hepsi tek bir araçta birleşiyor.", lambda: pencere().get("macro_f1")),
]
ADIM = {adim.kisa: adim for adim in ADIMLAR}
ILK_TESTLER = ["a02", "a03", "a04"]
SORUNLAR = ["a05", "a06", "a07", "a08", "a09", "a10", "a11"]

# On halkanın perdeleri. Adları sonucu söylediği için yalnızca sonuç sayfasında gösterilir.
PERDELER = [
    ("1. Kolay yol yetmedi", ["a02", "a03", "a04"]),
    ("2. Sorunu teşhis ettik", ["a05", "a06", "a07"]),
    ("3. Çözümü kurduk", ["a08", "a09", "a10", "a11"]),
]


def _gun_farki():
    etki = ham("a05", "gun_etkisi", "efficientnet_b0")
    return f"{yuzde(etki['gorulmus']['dogruluk'], 0)} ↔ {yuzde(etki['yeni']['dogruluk'], 0)}"


# Zincirin kısa hâli: neden yapıldı, ne bulundu ve sonra ne (sunumdaki "geriye bakış" tablosu).
_ZINCIR = {
    "a02": ("Herkesin yaptığı gibi başladık",
            lambda: f"{yuzde(ham('a02', 'modeller', 'mobilenet_v2', 'test')['dogruluk'])} sahte → oturuma göre bölmeliyiz"),
    "a03": ("Görüntüde standart YSA; transfer mi, sıfırdan mı?", lambda: "Transfer şart, ama skor düşük → model küçük mü?"),
    "a04": ("Kapasite ya da çözünürlük yetmiyor olabilir", lambda: "Fark yok → model belki yanlış yere bakıyor"),
    "a05": ("Modelin neye yaslandığını ölçmek",
            lambda: f"Doğruluk güne bağlı ({_gun_farki()}) → girişi daralt, günü ayır"),
    "a06": ("Model görmediği şeye yaslanamaz", lambda: "Doğru yere bakıyor ama daha başarılı değil → günü dışarıda bırak"),
    "a07": ("Dürüst ölçüt; gün bilgisini eğitimde silmek", lambda: "ESA tıkandı → hazır bir temsil kullanalım"),
    "a08": ("Milyonlarca ağırlık yerine hazır temsil",
            lambda: f"4 sınıfta {tr(ham('a08', 'ozet', 'obje')['macro_f1_4'])}, ama Layer_shifting = "
                    f"{tr(ham('a08', 'ozet', 'obje')['sinif_f1']['Layer_shifting'], 2)} → örneğini üretelim"),
    "a09": ("Layer_shifting yalnız 2 günde var", lambda: "Ana model hazır → kazanç nereden geliyor?"),
    "a10": ("Dersin konusu; girdi mi, sınıflandırıcı mı?",
            lambda: "Belirleyici olan girdi; doğrusal modeller önde → güveni yönetelim"),
    "a11": ("Model yanlışlarına da yüksek güven veriyor", lambda: "Emin değilse susuyor, son 10 kareyi birleştiriyor"),
}


def halka(kisa):
    """Aşamanın zincirdeki sırası (1–10); zincirde değilse None."""
    return next((i for i, adim in enumerate(ADIMLAR, 1) if adim.kisa == kisa), None)


# Dış veri sayfasındaki sekmelerin gerekçeleri (sunum, bölüm 5).
DIS_NEDEN = {
    "a12": "Veri setinde kusursuz baskı yok; model her kareye bir kusur adı veriyor. Başka kameralardan kusursuz kare ekleyerek bu eksiği kapatmayı denedik.",
    "a13": "Kusursuz sınıfı kusursuzu değil kamerayı öğrendi. Sınıf eklemek yerine modelin tanımadığı görüntüde susmasını sağlayalım.",
    "a15": "Elimizdeki bütün parçalar hazır. Son sınav: internetten topladığımız, tamamen yabancı fotoğraflar.",
}

# Son hattın parçaları ve onları doğuran bulgular (sunum, "Son hat nereden geldi?").
HAT = [
    ("Oturum ve gün bazlı değerlendirme", "Rastgele bölme sızdırıyor; oturum bölmesinde de gün izi var", "A02, A05, A07"),
    ("Nesne kutusu (renk eşiği / SAM)", "Doğruluk güne bağlı; dikkatin bir kısmı parçada değil, baskı kafasında", "A05, A06"),
    ("Tam çözünürlükte kırpma", "İnce çatlak 224 piksele küçülünce kayboluyor", "A08"),
    ("Donuk DINOv2 temsili", "Büyük ağ, maske ve DANN kazandırmadı", "A04, A07, A08"),
    ("Sentetik katman kayması", "Layer_shifting bulunamıyor: eğitimde tek gün, tek parça", "A09"),
    ("Lojistik regresyon", "Doğrusal modeller en iyi; olasılık veriyor", "A10"),
    ("0,70 eşiği ve 10 kare oylama", "Yanlışa da yüksek güven; tek kare dalgalanıyor", "A11"),
    ("\"Benzemiyor\" dedektörü", "Yabancı kamerada emin ama yanlış karar (bölüm 5)", "A12, A13"),
]


def bulgu(kisa):
    """Adımın bulgu cümlesi; sonucu yoksa ya da biçimi beklenenden farklıysa None."""
    try:
        return ADIM[kisa].bulgu()
    except (KeyError, TypeError, IndexError, ValueError, AttributeError, StopIteration):
        return None


def skor(kisa):
    try:
        return ADIM[kisa].skor()
    except (KeyError, TypeError, ValueError, AttributeError):
        return None


def zincir():
    """Perde perde zincir satırları: (perde adı, [satır, ...])."""
    def ozet(kisa):
        try:
            return _ZINCIR[kisa][1]()
        except (KeyError, TypeError, IndexError, ValueError, AttributeError):
            return "Sonuç bekleniyor"

    return [(ad, [{"Halka": str(halka(k)), "Deney": f"{k.upper()} {ADIM[k].ad}", "Neden yaptık?": _ZINCIR[k][0],
                   "Ne bulduk → sonra ne?": ozet(k), "Macro-F1": tr(skor(k)) if skor(k) is not None else "–"} for k in kisalar])
            for ad, kisalar in PERDELER]
