# K3 oturum aktarımı · FLAME ana mimarisi

[Kod deposu](https://github.com/yildirim03/hackathon-3d-rhinoplasty) · Marmara Bölgesi Yapay Zekâ Hackathonu · Kod dondurma **6 Aralık 2026, 12.30 TRT**.

Çalışma klasörü `C:\Users\batuh\Projects\hackathon-3d-rhinoplasty-v2`. `feature/deformation-v2` dalının entegrasyon tabanı `421321b98ede6646e68d3e2921e54b1e96ea0cd5`. Dal `ab156e7` üzerinden `origin/main` ile 10 commit fast-forward aldı. K4 düzenleyici ekleri ile K2 video ve otomatik açı seçimi tabanda yer alıyor. Eski `feature/deformation` dalı ve Aşama 2 kodu ayrı `C:\Users\batuh\Projects\hackathon-3d-rhinoplasty` worktree’sinde.

## Amaç ve sorumluluklar

Ön ve sağ/sol çapraz fotoğraflardan kişiye özgü dokulu 3B kafa üretmek, altı temel aracı tarayıcıda uygulamak, önce/sonra karşılaştırmak ve GLB/JSON çıktısı vermek. K3 kapsamına ayrıca altı ek araç, ölçüm ve renkli fark haritası girer. [README](../README.md)

| Sorumlu | Görev ve bağımlılık |
| --- | --- |
| K1 Ahmet | FLAME fit, SAM silüet iyileştirmesi, altı temel araç. K3 için kanonik landmark/simetri, pivot ve fiziksel ölçek doğrulaması. |
| K2 Eren | Fotoğraf/video, ön işleme ve doku. K3 için UV/GLB eşlemesi. Video ve otomatik poz ana dalda. `origin/feature/k2-video` (`bc777f0`) sırada bekleme ve takılı iş tespiti için ek sunucu güncellemeleri içeriyor. `origin/feature/backend` (`e638a47`) eski mimariyi kullanıyor. |
| K3 Batuhan | Araç kalite doğrulaması, altı ek araç ve ölçüm/fark entegrasyonu. Yerel manuel kontroller ve Git yazma onayı. |
| K4 Doğan | Arayüz ve karşılaştırma/export. Ölçüm, fark haritası ve pafta geliştirmeleri `origin/feature/k4-extras` (`ad76f46`) üzerinden güncel main’e alınmış durumda. Eski frontend dalı `e09fa58` önceki API ve viewer yapısında. |

## Güncel model arayüzü

- FastAPI `POST /api/check?kind=…`, `POST /api/jobs`, `GET /api/jobs/{jid}`, `GET /api/runs/{rid}/{name}` ve ilgili DELETE rotasını sunar. `kind=auto` açı yuvasını belirler. `video` alanı fotoğraf yuvalarındaki eksikleri tamamlayabilir. Tarayıcı `?run=…` ile mevcut sentetik çalışmayı açabilir. [Sunucu](../backend/server.py) · [Video](../backend/video.py)
- [pipeline.py](../backend/pipeline.py), MediaPipe, SAM 2.1 kafa sınırı, çok açılı FLAME fit, silüet ofseti, UV doku ve GLB export’u birleştirir. [flame.py](../backend/flame.py) PyTorch FLAME modelini, topolojiyi ve landmark embedding’ini yükler. [config.py](../backend/config.py) yerel model ve çıktı yollarını tanımlar.
- [tools.py](../backend/tools.py) kanonik FLAME indeksleriyle altı sparse ağırlık alanı üretir. `meta.json` içindeki `tools` değerleri `idx/w`, hareket türü ve parametrelerini, `vmap` GLB vertex’inden kanonik FLAME vertex’ine eşlemeyi, `keypoints` ise `tip/root/subnasale` konumlarını taşır. [viewer.js](../frontend/src/viewer.js) değişmez pozisyonlardan başlayıp UV kopyalarına aynı ağırlıkları yayar ve dikiş normallerini ortalar. [main.js](../frontend/src/main.js) araç paneli, kamera, geri alma ve çıktıları bağlar.
- GLB ve pivot metre, +Y yukarı, +Z ön, +X kişinin solu. Ağırlık hesapları için backend mm’ye, tarayıcı hareketi için mm tekrar metreye çevrilir. Genişlik slider’ları **iki tarafın toplam genişlik değişimini hedefler**. Tek tarafa `w × mm / 2` uygulanır. Ötelemede tepe hareketi gerçek maskenin ağırlığına ve yön vektörüne bağlı. Açı yerel ağırlıkla çarpılır, pozitif değer mevcut viewer’da −X etrafında kalkışı sağlar. Eski `shared/CONTRACT.md` yok ve eski “tek vertex’in tepe hareketi” kuralı bu arayüze otomatik uygulanmaz. Fiziksel mm kesinliği kamera kalibrasyonu ile ayrıca sınanır.

Önceki 8001 yükleme hatasının nedeni eksik `face_landmarker.task` dosyasıydı. Kopyalanan `assets/` içindeki iki MediaPipe modeli, üç FLAME varlığı ve SAM ağırlığı beklenen yollarda. Model indirme betiği mevcut kurulumda gereksiz. [Durum ve test sonuçları](K3_DURUM.md)

## İlk gerçek fotoğraf testi

Üç gerçek fotoğrafla ilk 3B model başarıyla üretildi. Tek çalıştırmada toplam üretim süresi 36,8 saniye, sunucu işlem süresi 35,8 saniye ve doku kapsaması %84’tü. Kafa arkası, şakak ve boyunda doku eksiklikleri görüldü. Altı temel burun aracının ayrıntılı manuel doğrulaması bekliyor. [Test kaydı](K3_DURUM.md#ilk-gerçek-fotoğraf-testi)

## Yerel geliştirme ve demo

Windows x64, Node 26.13.1, npm 11.20.0, Three.js 0.187.0 ve Vite 8.4.1. `.venv` imzalı Python 3.12.10, Torch 2.15.0+cpu, torchvision 0.29.2+cpu, SAM-2 1.0 ve PyAV 16.1.0 kullanıyor. PyAV 19.0.2’nin DLL’i Windows Uygulama Denetimi tarafından engellendiği için bu makinede 16.1.0 kuruldu. Kurulum kapsamı `.venv` ile sınırlı. Model ve çıktı klasörleri ile taşınabilir Python çalışma ortamı Git dışında.

V2, derlenmiş arayüzü, API’yi ve yerel model ısıtmasını tek sunucuda çalıştırır. Sentetik GLB ve metadata, Git dışındaki `runs/synth/` dizinindedir. [Uygulama](http://127.0.0.1:8001/) · [Sentetik düzenleyici](http://127.0.0.1:8001/?run=synth) · [API belgeleri](http://127.0.0.1:8001/docs)

~~~powershell
# V2 repo kökünde, frontend değiştiğinde
npm.cmd --prefix frontend run build

# Yerel sunucu. Terminalde Ctrl+C ile durdur.
.\.venv\Scripts\python.exe -m uvicorn backend.server:app --host 127.0.0.1 --port 8001
~~~

## Yol haritası

1. Ana dal entegrasyonu, kopyalanan modeller ve 8001 sentetik fotoğraf/video akışı doğrulandı. Sonuçlar durum panosunda.
2. Mevcut altı aracı gerçek araç alanlarıyla test et. Yön/açı, mm etiketlerinin anlamı, karşılıklı simetri, maske sınırları, üçgen kalitesi, UV kopyaları ve donanım performansını ölç. Normalizasyon ihtiyacına bu sonuçlarla karar ver.
3. Aynı `meta.tools` ve viewer akışıyla altı ek aracı tamamla. Bunlar burun kökü, uzunluk, kolumella, kanat açıklığı, eğrilik düzeltme ve supratip.
4. Ana dala alınan K4 ölçüm ve fark haritasını mevcut arayüzde doğrula ve iyileştir. `root/nasion`, alar ve açı ankrajlarının semantiğini doğrula. Boy tahmini yerine bilinen metre ölçeğini kullan. UV kopyaları ölçüm istatistiklerini şişirmemeli.
5. Gönüllü verisiyle kabul kontrolünü izinli yerel uygulamada yürüt. Dosyaları ve çıktılarını yerelde tut.

`docs/references/kaynaklar.md` yarışma referanslarının yerel kaydıdır. Kök `AGENTS.md` çalışma kurallarını, durum panosu test sonuçlarını içerir. Batuhan manuel kontrolleri ve Git yazma işlemlerini onaylar. [Durum panosu](K3_DURUM.md) · [Çalışma kuralları](../AGENTS.md)
