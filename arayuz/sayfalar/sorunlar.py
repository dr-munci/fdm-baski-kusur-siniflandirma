"""3. Sorunları tek tek çözmek: a05–a11, her adım bir öncekinin açtığı soruyla başlar."""
import gezgin
import hikaye
import ortak

ortak.sayfa_basligi("3. Sorunları tek tek çözmek", "Zincirin 4–10. halkaları. Asıl soru: " + hikaye.SORU)

if gezgin.adim_sayfasi(hikaye.SORUNLAR, "adim_sorun"):
    ortak.sonraki_bolum("sayfalar/sonuc.py", "4. Ne elde ettik?")
