"""Aşamaları sırayla çalıştırır.

  python calistir.py --hepsi            tüm aşamalar (bir aşama hata verirse durur)
  python calistir.py --asama 8          tek aşama
  python calistir.py --asama 8-11       aralık
  python calistir.py --durum            hangi aşamanın sonucu var
  python calistir.py --hepsi --hizli    duman testi (sonuçlar ciktilar/hizli/ altına)
  python calistir.py --hepsi --devam    sonucu olan aşamaları atla
"""
import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

KOK = Path(__file__).resolve().parent
ASAMALAR = sorted(yol.stem for yol in (KOK / "asamalar").glob("a[0-9][0-9]_*.py"))


def sonuc_yolu(asama, hizli=False):
    return KOK / "ciktilar" / ("hizli" if hizli else "sonuclar") / f"{asama}.json"


def durum():
    for asama in ASAMALAR:
        yol = sonuc_yolu(asama)
        if yol.exists():
            sonuc = json.loads(yol.read_text(encoding="utf-8"))
            print(f"  {asama:<28} {sonuc.get('tarih', '?'):<18} {sonuc.get('sure_sn', 0) / 60:6.1f} dk")
        else:
            print(f"  {asama:<28} -")


def sec(ifade):
    if "-" in ifade:
        ilk, son = (int(parca) for parca in ifade.split("-"))
    else:
        ilk = son = int(ifade)
    return [asama for asama in ASAMALAR if ilk <= int(asama[1:3]) <= son]


def main():
    parser = argparse.ArgumentParser(description="Aşamaları sırayla çalıştırır")
    parser.add_argument("--hepsi", action="store_true")
    parser.add_argument("--asama", help="Numara ya da aralık: 8 ya da 8-11")
    parser.add_argument("--durum", action="store_true")
    parser.add_argument("--hizli", action="store_true", help="Duman testi")
    parser.add_argument("--yeniden", action="store_true", help="Ara ürünleri silip baştan üret")
    parser.add_argument("--devam", action="store_true", help="Sonucu olan aşamaları atla")
    args = parser.parse_args()
    if args.durum or not (args.hepsi or args.asama):
        durum()
        return
    secilen = ASAMALAR if args.hepsi else sec(args.asama)
    ortam = {**os.environ, "PYTHONUTF8": "1", "PYTHONUNBUFFERED": "1"}
    kayit_klasoru = KOK / "ciktilar" / "kayitlar"
    kayit_klasoru.mkdir(parents=True, exist_ok=True)
    for asama in secilen:
        if args.devam and sonuc_yolu(asama, args.hizli).exists():
            print(f"== {asama}: sonuç var, atlandı", flush=True)
            continue
        komut = [sys.executable, "-m", f"asamalar.{asama}"]
        komut += ["--hizli"] if args.hizli else []
        komut += ["--yeniden"] if args.yeniden else []
        kayit = kayit_klasoru / f"{asama}{'_hizli' if args.hizli else ''}.log"
        print(f"== {asama} başladı ({time.strftime('%H:%M')}); kayıt: {kayit}", flush=True)
        basla = time.time()
        with open(kayit, "w", encoding="utf-8") as dosya:
            kod = subprocess.run(komut, cwd=KOK, env=ortam, stdout=dosya, stderr=subprocess.STDOUT).returncode
        print(f"== {asama} {'bitti' if kod == 0 else 'HATA'} ({(time.time() - basla) / 60:.1f} dk)", flush=True)
        if kod != 0:
            print(kayit.read_text(encoding="utf-8", errors="replace")[-3000:])
            sys.exit(kod)


if __name__ == "__main__":
    main()
