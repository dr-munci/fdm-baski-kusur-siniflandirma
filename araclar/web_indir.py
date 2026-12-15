"""Web test görsellerini indirir: adresler.json (sınıf -> adres listesi) -> hedef/<kaynak>_<sınıf>_<nn>.jpg.

A15'in (internet görselleriyle test) veri toplama aracıdır; aşamalar bunu çağırmaz. Adres listeleri
görsel aramalarından elle derlenir. Tüm görseller tek klasörde durur; hedef/kaynaklar.json dosya adı ->
adres eşlemesini tutar. Daha önce indirilmiş adresler atlanır, numaralandırma kaldığı yerden sürer.
Yalnızca görüntü olarak açılabilen ve kısa kenarı en az 200 piksel olan dosyalar tutulur (PIL ile
doğrulanır, JPEG olarak yeniden kaydedilir). İndirilen görseller telif nedeniyle depoya konmaz;
etiketleri veri_ek/web_etiketleri.csv dosyasına arayüzden girilir.

Yalnızca standart kütüphane ve Pillow kullanır; proje paketini içe aktarmaz.
Kullanım: python -I araclar/web_indir.py <adresler.json> <hedef_klasor> <kaynak: bing|google|firecrawl>
"""
import io
import json
import sys
import urllib.request
from pathlib import Path

from PIL import Image

EN_KUCUK_KENAR = 200
EN_BUYUK_BAYT = 15_000_000
ZAMAN_ASIMI_SN = 20


def indir(adres):
    """Adresteki görseli RGB PIL olarak döndürür; açılamıyorsa ya da küçükse hata fırlatır."""
    istek = urllib.request.Request(adres, headers={"User-Agent": "Mozilla/5.0"})
    veri = urllib.request.urlopen(istek, timeout=ZAMAN_ASIMI_SN).read(EN_BUYUK_BAYT)
    goruntu = Image.open(io.BytesIO(veri)).convert("RGB")
    if min(goruntu.size) < EN_KUCUK_KENAR:
        raise ValueError(f"küçük {goruntu.size}")
    return goruntu


def main():
    if len(sys.argv) != 4:
        raise SystemExit(__doc__)
    sys.stdout.reconfigure(encoding="utf-8")
    adresler = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    hedef, kaynak = Path(sys.argv[2]), sys.argv[3]
    hedef.mkdir(parents=True, exist_ok=True)
    dizin_yolu = hedef / "kaynaklar.json"
    kaynaklar = json.loads(dizin_yolu.read_text(encoding="utf-8")) if dizin_yolu.exists() else {}
    bilinen = set(kaynaklar.values())
    yeni = 0
    for sinif, liste in adresler.items():
        alinmis = [int(yol.stem.rsplit("_", 1)[1]) for yol in hedef.glob(f"{kaynak}_{sinif}_*.jpg")]
        numara = max(alinmis, default=0)
        for adres in liste:
            if adres in bilinen:
                continue
            try:
                goruntu = indir(adres)
            except Exception as hata:
                print("atla", sinif, adres[:70], type(hata).__name__)
                continue
            numara += 1
            ad = f"{kaynak}_{sinif}_{numara:02d}.jpg"
            goruntu.save(hedef / ad, quality=92)
            kaynaklar[ad] = adres
            bilinen.add(adres)
            yeni += 1
    dizin_yolu.write_text(json.dumps(kaynaklar, indent=1), encoding="utf-8")
    print("yeni indirilen", yeni, "| klasörde toplam", len(kaynaklar))


if __name__ == "__main__":
    main()
