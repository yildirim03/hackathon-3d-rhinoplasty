# K3 çalışma kuralları

Bu bölüm yalnızca Batuhan adına yürütülen K3 görevlerine ve `feature/deformation-v2` çalışmalarına uygulanır. K1, K2 ve K4 görevlerinin iş akışı ve dosya sahipliği kendi kapsamlarında geçerlidir. K3’te Türkçe iletişim kur ve teknik kararları doğrulanabilir bulgularla açıkla.

## Görev başlangıcı

- `git status --short --branch`, `git branch --show-current` ve `git fetch origin` ile çalışma ağacını, aktif dalı ve güncel uzak referansları kontrol et. Yerel, staged ve untracked kullanıcı değişikliklerini koru.
- `origin/main` ve görevle ilgili ekip dallarının güncel commit ve değişikliklerini `git log`, `git diff` veya `git show` ile salt okunur incele. Yerel ve uzak README, docs ve yürürlükteki teknik arayüzleri karşılaştır. İlgili işin başka bir dalda uygulanıp uygulanmadığını kontrol et.
- [K3 durum panosunu](docs/K3_DURUM.md) ve [K3 oturum aktarımını](docs/K3_CONTEXT.md) oku. Kaydedilmiş SHA’ları canlı Git durumuyla doğrula. Gerektiğinde yerel `docs/references/kaynaklar.md` kaydına bak.
- Uzak geçmiş yeniden yazılmışsa, dallar ayrışmışsa veya yerel çalışmayı etkileyebilecek bir değişiklik varsa entegrasyonu durdur ve durumu raporla. Bir görev kapsamında yetki verilmiş güvenli fast-forward dışında, merge, rebase veya dal taşıma için açık onay al.

## Geliştirme

- Yalnızca K3 görev kapsamındaki dosyalarda çalış. Topolojiye duyarlı ağırlıklı vertex deformasyonunu ve güncel model arayüzünü esas al. Ölçek, eksenler ve araç birimleri için [oturum aktarımındaki](docs/K3_CONTEXT.md) kararları doğrula. Zorunlu özellikleri önce tamamla. Gereksiz bağımlılık ve mimari katman ekleme.
- Başka bir ekip üyesinin özelliğini yeniden yazmadan önce ilgili dalı ve arayüzü incele. K4 ile ortak entegrasyon noktalarını belirle. Büyük mimari değişikliklerde önce Batuhan’ın onayını al. Ortak model arayüzü değişikliği gerekiyorsa önce ekiple paylaş ve görev yetkisi içinde ilerle.
- Yerel teknik işlemleri ve otomatik kontrolleri mümkün olduğunca kendin tamamla. Windows güvenlik politikalarını değiştirme. Sentetik geometriyle çalışabilen K3 görevlerinde CPU tabanlı yerel ortamı kullan.

## Doğrulama ve teslim

- İlgili otomatik testleri, mümkünse yerel tarayıcı testlerini çalıştır. Ölçülen süreleri örnek sayısı ve ölçüm koşuluyla kaydet. Geçen, başarısız olan ve çalıştırılmayan kontrolleri ayrı belirt.
- `git diff`, `git diff --check` ve `git status` ile kapsamı ve untracked dosyaları kontrol et. Geliştirme sonunda [durum panosunu](docs/K3_DURUM.md) ve [oturum aktarımını](docs/K3_CONTEXT.md) güncelle.
- Kullanıcıya yalnızca otomatik doğrulamanın karşılayamadığı kontrolleri ver. Gerekiyorsa yerel adresi, kontrol edilecek özelliği, beklenen sonucu ve hata bildirme koşulunu açıkça yaz.
- Batuhan açıkça onayladıktan sonra yalnızca göreve ait kod ve dokümanları `feature/deformation-v2` dalına commit et ve o dala push et. Push çıktısını ve uzak dalın tam SHA’sının yerel commit ile eşleştiğini doğrula. Açık onay olmadan commit, push, PR veya merge işlemi yapma. `main` dalına izinsiz merge yapma, force push kullanma, ekip dallarını değiştirme.
- İstenen aşama tamamlandığında dur ve Türkçe rapor ver. Sonraki aşamaya ayrıca istenince başla.

## Veri güvenliği

- Otomatik testte kişisel veri içermeyen sentetik mesh veya fotoğrafsız prosedürel şablon kullan. Gerçek fotoğraf, video ve yüz modellerini ajan bağlamına alma. Gerçek veri testlerini yalnızca izinli yerel uygulamada yürüt.
- Veri dizinlerindeki kişisel verileri, kişisel veri içerebilecek HTML raporlarını, ekran görüntülerini, test çıktılarını, lisanslı model dosyalarını ve özel kaynak belgeleri GitHub’a veya dış servislere gönderme.
- Hazırlanan değişikliklerde `git check-ignore` ve `git ls-files` ile ignore ve izleme durumunu doğrula. Özel bir kaynak belgenin paylaşım izni ve Batuhan’ın onayı doğrulanana kadar yalnızca yerel, Git dışında kalan kopyasını kullan.
