# K3 · FLAME mimarisine geçiş durumu

**Çalışma dalı** `feature/deformation-v2` · **Entegrasyon tabanı** `421321b98ede6646e68d3e2921e54b1e96ea0cd5` · **Konum** `C:\Users\batuh\Projects\hackathon-3d-rhinoplasty-v2`.

Aşama 0–2 tarihçesi ve commit edilmemiş kod eski worktree’de korunuyor. 5 Aralık 2026 güncellemesinde yerel dalın kendine özgü commit’i yoktu ve `origin/main` 10 commit ilerideydi. `git merge --ff-only --autostash` ile dal `ab156e7` üzerinden ilerletildi ve yerel `.gitignore` düzenlemeleri geri uygulandı. Güncelleme K2 video, otomatik poz seçimi ve GPU profil seçicisini getirdi. Uygulama kaynakları `origin/main` tabanından geliyor.

## Ekip dalları

| Dal | İnceleme |
| --- | --- |
| `origin/main` · `421321b` | FLAME/SAM tabanı, K4 ölçüm/fark/pafta, K2 video girdisi, otomatik poz ve GPU profil seçici. |
| `origin/feature/mvp-pipeline` · `421321b` | Fetch sırasında `origin/main` ile aynı commit. |
| `origin/feature/frontend` | `e09fa58`. Ölçüm, fark haritası, karşılaştırma ve export’un eski arayüz uygulaması. |
| `origin/feature/k4-extras` | `ad76f46`. Yeni tabana göre `frontend/src/measurements.js`, `pafta.js` ve viewer fark haritası. Değişiklikleri `ab156e7` ile ana dala alınmış. |
| `origin/feature/backend` · `e638a47` | PyAV ve video taraması güncellemeleri eski pipeline’da. |
| `origin/feature/k2-video` · `bc777f0` | Video ve otomatik poz temeli ana dalda. `a57d5bd` ile `bc777f0` sunucunun takılı iş ve kuyruk zamanlamasını güncelliyor. |

## Eski Aşama 2 bileşenlerinin kararı

| Dosya | Kategori | Geçiş kararı |
| --- | --- | --- |
| `deformationCore.js` | Yeni mimaride zaten karşılığı var | `backend/tools.py` ile `Viewer.apply` temel alanları ve başlangıçtan hesaplamayı sağlıyor. |
| `noseTools.js` | Yeni mimaride zaten karşılığı var | Yeni `Viewer.load/apply` sözleşmesi `meta.tools/vmap` ile çalışıyor. |
| `noseMasks.js` | Artık gerekli değil | Elipsoit prosedürel bölgelerin yerini kanonik FLAME maskeleri aldı. |
| `proceduralHead.js` | Artık gerekli değil | Eski şablon kimliği doğrulaması yeni atlas topolojisine uygun değil. |
| `symmetry.js` | Yeni mimariye uyarlanabilir | İleride gerçek FLAME sağ-sol eşleri verilirse karşılıklı eş kontrolü ve orta hat yaklaşımı testlere alınabilir. |
| `vertexMapping.js` | Yeni mimariye uyarlanabilir | İndeks, uzunluk ve aynı konumlu UV kopyası kontrolü kullanılabilir. Eski birebir üçgen sırası kontrolü, yeni atlas yüz ve xatlas üçgenlerini birleştirdiği için uyarlama ister. |
| `deformation.test.js` | Yeni mimariye uyarlanabilir | Sıfırlama, drift, mm/metre, pivot ve dikiş testlerinin fikirleri korunacak. Genişlik beklentisi toplam genişliğe göre değişmeli. |

Yedi dosya da yeni çalışma ağacına alınmadı. Özellikle eski 12/12 test sonucu arşiv niteliğinde. Yeni hattın kabulü ayrı sentetik ve model testleriyle yapılıyor.

`ab156e7` tabanındaki önceki oturumda `Viewer.apply` için 6/6 sentetik araç kontrolü geçti. Testler mm ofseti, pivot işareti, UV kopyalarının eş konumu, etkisiz vertex, tekrar ve sıfırlamayı kapsadı. Önceki fotoğrafsız prosedürel kafa 6.208 vertex ve 12.096 üçgen içeriyordu. Bu oturumdaki FLAME temelli çıktının ölçümleri aşağıdadır.

## Teknik riskler ve takip

- **Yüksek · Birim ve anatomik genlik.** [Ağırlık üretimi](../backend/tools.py#L31), kemer, çıkıklık ve pivot alanlarında tepe ağırlığını 1’e normalize etmiyor. Kemer yönünün normu asimetrik eksende 1’den küçük olabilir. Uç ve kanat genişliği toplam değişimi hedefliyor, gerçek anatomik referansların aldığı hareket daha küçük olabilir. Kamera odağı kaynaklı fiziksel ölçek farkını slider semantiğinden ayrı ölç.
- **Yüksek · Anatomik simetri ve pivot.** [Viewer](../frontend/src/viewer.js#L139) genişlik işaretini `tip.x` ile ayırıyor. Karşılıklı anatomik vertex eşleri yok. Kanat alanı MP 129 ve 358’e bağlı ve bu iki nokta da eksikse boş. `axis` metadata alanı bulunsa da mevcut viewer kalkışı sabit −X hesaplıyor. Düz ve asimetrik örneklerde ayrı kabul testi gerekir.
- **Orta · UV ve topoloji.** [GLB export](../backend/texture.py#L216) `verts[vmap]` ve `process=False` kullanıyor. Viewer kanonik ağırlıkları UV kopyalarına yayar ve normalleri ortalar. GLB round-trip’te `vmap` uzunluğu, geçerli indeks, aynı konumlu kopyalar, yüz eşleşmesi ve winding kontrol edilmeli. Birebir üçgen sırasını yeni atlas için önkoşul kabul etme.
- **Orta · K4 ankrajları ve istatistikler.** Backend şu anda `tip/root/subnasale` veriyor. Ana dala alınan K4 ölçüm kodunun bazı ankrajları tip çevresinde tahmin ediliyor ve mesh boyundan birim seziliyor. Kanonik eksik ankrajları, açı çizgisi ile hesaplanan vektörlerin uyumunu ve metreye sabit dönüşümü doğrula. K4 fark haritası zaten metreyi mm’ye çeviriyor ve önce/sonra malzemelerini ayırıyor. Yeniden yazma yerine UV kopyalarını istatistikten tekilleştirmeyi değerlendir.
- **Yerel güvenlik.** V2 API ve demo loopback’te kullanılır. Run dosyası rotalarının uygulama düzeyinde oturum/yetki kontrolü yok. `data/`, `foto/`, `runs/`, `outputs/`, rapor ve görsel çıktılarıyla model ağırlıkları yeni ignore kurallarıyla korunuyor. Kişisel dosyaları bu worktree’ye otomatik kopyalama.

## Yerel ortam ve varlıklar

- Windows x64, imzalı Python 3.12.10, Torch 2.15.0+cpu, MediaPipe 1.3.0, Node 26.13.1 ve npm 11.20.0. RTX 3050 Ti Laptop 4 GiB ve sürücü 621.47 mevcut. Ölçümler CPU ortamında `OMP_NUM_THREADS=4` ve `OPENBLAS_NUM_THREADS=4` ile yapıldı.
- Eksik PyAV için `.venv` içinde 16.1.0 seçildi. 19.0.2’nin DLL’ini Windows Uygulama Denetimi engelledi. SAM için torchvision 0.29.2+cpu, SAM-2 1.0 (`2b90b9f5ceec907a1c18123530e92e794ad901a4`, CUDA uzantısı kapalı), hydra-core 1.3.8 ve iopath 0.1.10 kuruldu. `pip check` geçti.
- `assets/flame/` içinde `flame2023_Open.pkl`, `FLAME_masks.pkl`, `mediapipe_landmark_embedding.npz` ve `assets/models/` içinde `face_landmarker.task`, `selfie_multiclass_256x256.tflite`, `sam2.1_hiera_small.pt` doğrulandı. Altı dosya Batuhan’ın kopyaladığı `assets/` içinden kullanıldı. Önceki ön kontrol hatası eksik `face_landmarker.task` dosyasından kaynaklanıyordu.
- `git check-ignore` ile `assets/`, `runs/`, `.python/`, `.venv/`, `data/`, `foto/`, `outputs/`, raporlar ve özel kaynak dizini doğrulandı. `git ls-files` bu dizinlerde ve model, fotoğraf, video ve GLB uzantılarında izlenen dosya göstermedi. Yarışma bağlantısını içeren `docs/references/kaynaklar.md` yerel çalışma ağacında tutuldu.

## 5 Aralık 2026 · Entegrasyon doğrulaması

- `npm ls --depth=0` ve Vite üretim derlemesi geçti. Three.js 0.187.0, Vite 8.4.1. Derleme 159 ms (tek çalıştırma), ana JS paketi 705,20 kB. Vite paket boyutu uyarısı verdi.
- Model kontrolü geçti. Altı dosya, ZIP tabanlı dosyaların CRC’si, FLAME şablonu, maskeleri ve 105 noktalı eşleme, UV atlası ve MediaPipe CPU çıkarımı 0,99 sn sürdü. SAM checkpoint yükleme ve sentetik görüntü çıkarımı 4,28 sn sürdü. Her ölçüm tek çalıştırmadır.
- `scripts/synth_test.py` bir sentetik baş ve üç açıdan GLB üretti. Toplam betik süresi 31,20 sn, işlem hattı 27,96 sn. Betiğin ölçtüğü ortalama burun öncesi şablon hatası 3,97 mm, rekonstrüksiyon hatası 5,02 mm. Bu örnekte geometri hatası azalmadı. Betik üretimi ve hata ölçümünü doğruluyor, sayısal bir kabul eşiği uygulamıyor.
- Normal model ısıtmasıyla açılan 8001 sunucusunda arayüz, OpenAPI, otomatik açı seçimi, düz sentetik PNG’nin yüz bulunamadı sonucu, hatalı yükleme yanıtları ve çıktı rotaları geçti. Sentetik GLB’de 6.297 vertex, `vmap`, eş konumlu UV kopyaları ve altı ağırlık alanı doğrulandı.
- HTTP üzerinden bir üç açılı sentetik fotoğraf işi 24,25 sn (işlem hattı 24,06 sn) sürdü. Bir video işi 5 sn’lik, 15 kareli sentetik AVI’den üç zorunlu açıyı buldu ve 30,41 sn’de (işlem hattı 30,19 sn) GLB üretti. Ölçümler ısınmış CPU sunucusuna ait.
- Edge ve Playwright ile sentetik düzenleyicide altı aracın geometriye etkisi ve sıfırlaması, geri alma, altı kamera seçeneği, yan yana/perde, ölçüm, fark haritası ve dışa aktarma geçti. İndirilen JSON’da +4 mm düzenleme, GLB başlığı ve 2.400 × 1.760 PNG pafta bütünlüğü doğrulandı. Tarayıcı `favicon.ico` için 404 kaydetti.
- Gönüllü verisi, CUDA/NVDEC profil yolu ve PDF yazdırma bu aşamada çalıştırılmadı.

## İlk gerçek fotoğraf testi

- Üç gerçek fotoğrafla tek çalıştırmada 3B model üretimi başarılı oldu. Yüklemeden modele toplam süre 36,8 saniye, sunucu işlem süresi 35,8 saniye ve doku kapsaması %84 olarak kaydedildi.
- Kafa arkası, şakak ve boyun bölgelerinde doku eksiklikleri gözlemlendi.
- Altı temel burun aracının ayrıntılı manuel doğrulaması henüz tamamlanmadı.

[Uygulama](http://127.0.0.1:8001/) · [API belgeleri](http://127.0.0.1:8001/docs) · [Yerel başlatma ve oturum aktarımı](K3_CONTEXT.md) · [Çalışma kuralları](../AGENTS.md)
