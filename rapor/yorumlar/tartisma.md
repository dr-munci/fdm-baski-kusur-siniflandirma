**Ne öğrendik?**
- **Değerlendirme düzeni, model seçiminden daha belirleyici.** Aynı model ailesi bölmeye göre
  1,00 ile 0,45 arasında skor alıyor. Sık örneklenmiş baskı karelerinde rastgele bölme kullanan
  sonuçlar, yeni bir baskıdaki başarıyı göstermez.
- **Az sayıda bağımsız baskıyla, hazır temsil ince ayardan iyi sonuç verdi.** Ancak kazancın
  kaynağı tek değil: tam karede DINOv2 ile ESA 5 sınıfta eşit (0,572 ↔ 0,578). Nesne kırpma tek
  başına ESA'ya göre 5 sınıfta anlamlı bir fark vermiyor (p = 0,122), 4 sınıfta veriyor. 5 sınıftaki
  anlamlı fark, sentetik kaymayla birlikte ortaya çıkıyor.

**Sınırlamalar.**
- **Küçük etkin örneklem.** 40 oturum, 8 gün; Layer_shifting yalnızca 2 günde (5 oturum),
  Off_platform 2 günde (3 oturum) var. Güven aralıkları bu yüzden yaklaşık 0,25 genişliğinde.
- **Gün ile sınıf iç içe.** Bazı günlerde tek bir sınıf çekilmiş. Gün bazlı değerlendirme bu kısa
  yolu azaltır ama tamamen kaldırmaz.
- **Tek yazıcı, tek kamera.** Başka kurulumlarda başarı ölçülen düzeyde değil; internet
  görsellerinde dedektörsüz doğruluk %54.
- **Kusursuz baskı verisi yok.** Sistem "kusur var mı?" sorusunu yanıtlamaz, yalnızca kusurun
  türünü seçer. Deneysel Kusursuz sınıfı kendi kameramızda doğrulanamadı.
- **Seçim iyimserliği.** Bu çalışma, aynı veriyle yapılmış önceki bir çalışmanın adımlarını yeni
  kodla yineliyor. Ana ayarlar (C, sentetik kayma reçetesi, 0,70 eşiği, 10 kare) o çalışmadan
  biliniyordu; dolayısıyla test günlerinden tümüyle bağımsız seçilmiş sayılmazlar.
  Çok sayıda karşılaştırma için p değerlerine düzeltme uygulanmadı.
- **Tohum sayısı.** Gün bazlı ESA'lar iki tohumla, oturum bazlı olanlar tek tohumla çalıştırıldı.

**Sonraki adım.** En çok kazandıracak şey yeni model değil, yeni veri: farklı günlerde ve farklı
parçalarla çekilmiş Layer_shifting ve Cracking baskıları ile aynı kameradan kusursuz baskılar.
