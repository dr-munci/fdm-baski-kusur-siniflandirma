"""RAPOR.md dosyasını şablondan ve sonuç dosyalarından üretir.

Yer tutucular:
  {{aNN:anahtar}}       ciktilar/sonuclar/aNN_*.json içindeki rapor[anahtar]
  {{yorum:ad}}          rapor/yorumlar/<ad>.md
  {{sekil:dosya|alt}}   rapor/sekiller/<dosya> varsa görsel
  {{ozet:baslik_tablosu}}  a07, a08, a09'un rapor["baslik_satirlari"] birleşimi
  {{meta:tarih}}, {{meta:sure_tablosu}}

Kullanım (fdm_v2/ klasöründen):  python -m rapor.uret
"""
import json
import re
from datetime import datetime
from pathlib import Path

KOK = Path(__file__).resolve().parent.parent
SONUC = KOK / "ciktilar" / "sonuclar"
SABLON = KOK / "rapor" / "sablon.md"
YORUM = KOK / "rapor" / "yorumlar"
SEKIL = KOK / "rapor" / "sekiller"
HEDEF = KOK / "RAPOR.md"

BASLIK_SUTUNLARI = ["Yapılandırma", "Tohum", "Macro-F1, 5 sınıf [%95 GA]", "Macro-F1, 4 sınıf [%95 GA]",
                    "Layer_shifting F1", "Oturum doğruluğu (5 / 4)"]
EKSIK = "*(bu aşama henüz çalıştırılmadı)*"


def sonuclari_oku():
    sonuclar = {}
    for yol in sorted(SONUC.glob("a[0-9][0-9]_*.json")):
        sonuclar[yol.name[:3]] = json.loads(yol.read_text(encoding="utf-8"))
    return sonuclar


def md_tablo(basliklar, satirlar):
    cizgi = ["| " + " | ".join(basliklar) + " |", "|" + "---|" * len(basliklar)]
    return "\n".join(cizgi + ["| " + " | ".join(str(h) for h in satir) + " |" for satir in satirlar])


def baslik_tablosu(sonuclar):
    satirlar = []
    for asama in ("a09", "a08", "a07"):
        satirlar += sonuclar.get(asama, {}).get("rapor", {}).get("baslik_satirlari", [])
    if not satirlar:
        return EKSIK
    return md_tablo(BASLIK_SUTUNLARI, satirlar)


def sure_tablosu(sonuclar):
    if not sonuclar:
        return EKSIK
    satirlar = []
    for anahtar, sonuc in sonuclar.items():
        sure = sonuc.get("sure_sn", 0)
        satirlar.append([sonuc.get("asama", anahtar), f"{sure / 60:.1f} dk".replace(".", ","), sonuc.get("tarih", "")])
    return md_tablo(["Aşama", "Süre", "Çalıştırma"], satirlar)


def uret():
    sonuclar = sonuclari_oku()
    eksikler = []

    def doldur(eslesme):
        tur, ad = eslesme.group(1), eslesme.group(2).strip()
        if tur == "meta":
            return datetime.now().strftime("%d.%m.%Y %H:%M") if ad == "tarih" else sure_tablosu(sonuclar)
        if tur == "ozet":
            return baslik_tablosu(sonuclar)
        if tur == "yorum":
            yol = YORUM / f"{ad}.md"
            if yol.exists():
                return yol.read_text(encoding="utf-8").strip()
            eksikler.append(f"yorum:{ad}")
            return ""
        if tur == "sekil":
            dosya, _, alt = ad.partition("|")
            if (SEKIL / dosya).exists():
                return f"![{alt}](rapor/sekiller/{dosya})\n\n*Şekil: {alt}.*"
            eksikler.append(f"sekil:{dosya}")
            return ""
        rapor = sonuclar.get(tur, {}).get("rapor", {})
        if ad not in rapor:
            eksikler.append(f"{tur}:{ad}")
            return EKSIK
        return str(rapor[ad])

    metin = re.sub(r"\{\{(a\d\d|yorum|sekil|ozet|meta):([^}]+)\}\}", doldur, SABLON.read_text(encoding="utf-8"))
    metin = re.sub(r"\n{3,}", "\n\n", metin)
    HEDEF.write_text(metin, encoding="utf-8")
    print(f"Rapor: {HEDEF}")
    if eksikler:
        print(f"Eksik {len(eksikler)} yer tutucu: " + ", ".join(eksikler))
    return eksikler


if __name__ == "__main__":
    uret()
