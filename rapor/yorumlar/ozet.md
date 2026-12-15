**Soru.** Baskı sırasında çekilen tek bir fotoğraftan FDM baskı kusurunun türü, modelin hiç
görmediği bir çekim gününde de tanınabilir mi?

**Bulgular.**
1. **Rastgele bölme yanıltıcı.** Aynı baskının kareleri hem eğitime hem teste düştüğü için skor
   0,95–1,00 çıkıyor; baskı oturumuna göre bölününce 0,37–0,74'e iniyor.
2. **Daha büyük ağ, daha yüksek çözünürlük, giriş maskeleme ve gün-çekişmeli eğitim** ölçülebilir
   bir kazanç sağlamadı. İnce ayarlı EfficientNet-B0 gün bazlı değerlendirmede 0,578'de kalıyor.
3. **Ana yapılandırma** dondurulmuş DINOv2 özelliği + nesneye yakınlaşma + sentetik katman
   kayması + doğrusal sınıflandırıcı: 5 sınıfta **0,765**, Cracking ile Layer_shifting
   birleştirildiğinde **0,910**. 5 sınıfta ESA'ya göre fark +0,187 [+0,069, +0,302]. ADALINE aynı
   özelliklerle 0,794 verdi; fark belirsizlik payının içinde.
4. **Son 10 karenin ortalaması** skoru 0,827'ye çıkarıyor.
5. **Zayıf nokta:** Cracking ve Layer_shifting birbirinden güvenle ayrılamıyor (F1 0,52 ve 0,55).
6. **Yabancı görüntüde** sistem çoğunlukla susuyor: internet görsellerinin %93'ü "eğitim verisine
   benzemiyor" olarak işaretleniyor.

Güven aralıkları geniş; bağımsız örnek sayısı 1895 kare değil, 40 oturum ve 8 gündür.
