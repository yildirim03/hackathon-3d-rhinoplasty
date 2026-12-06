# Hackathon — 3D Rhinoplasty Simulation

Marmara Bölgesi Yapay Zekâ Hackathonu | 5–6 Aralık 2026 | Sakarya Üniversitesi

## Proje amacı

Üç farklı açıdan çekilmiş yüz fotoğrafından kişiye özgü, dokulu ve düzenlenebilir bir 3D kafa modeli üretmek; burun geometrisini interaktif olarak değiştirmek ve öncesi/sonrası görünümlerini karşılaştırmak.

> Bu uygulama görsel simülasyon amaçlıdır; cerrahi sonuç garantisi vermez.

## Mimari

```mermaid
flowchart LR
    A[Vite + Three.js] -->|3 fotoğraf| B[FastAPI]
    B --> C[MediaPipe yüz noktaları + segmentasyon + SAM 2.1 kafa sınırı]
    C --> D[Çok açılı FLAME oturtma]
    D --> E[Silüetle burun ince ayarı + çene oturtma]
    E --> N[Kendi eğittiğimiz burun ağı + profil hattı oturtma, fotoğrafla doğrulama]
    N --> F[UV doku + GLB]
    F -->|GLB + araç ağırlıkları| A
```

| Adım | Ne yapılıyor | Kod |
| --- | --- | --- |
| Kalite kontrolü | Yüz var mı, bulanıklık, ışık, yüz büyüklüğü, baş açısı (yaw); teknik olmayan uyarılar | `backend/landmarks.py` |
| Segmentasyon | MediaPipe selfie multiclass: saç / ten / kıyafet / arka plan | `backend/landmarks.py` |
| Keskin kafa sınırı | SAM 2.1 small: kafa çevresinden kırpılmış görüntüde yüz noktalarıyla işaretlenir; burun kenarı MediaPipe'ın 256 px maskesinden daha hassas, arkadaki koyu giysi önündeki yüz kenarı da ayrılır (~0,7 sn) | `backend/sam.py` |
| Çok açılı oturtma | FLAME şekil, ifade, çene ve görünüm başına kamera; 105 yüz noktası + kayan yanak/çene konturu | `backend/fit.py` |
| Burun ince ayarı | Model silüeti ile fotoğraftaki SAM sınırı iki yönlü eşleştirilir (ICP; ters yön burun altı gibi içbükey yerleri yakalar); burun bölgesine Laplace düzgünleştirmeli yerel ofset | `backend/fit.py` |
| Yoğun burun ipuçları (Pixel3DMM) | Her görünümde piksel başına yüzey normali (FLAME çerçevesi) modelin normaliyle karşılaştırılır; burun sırtındaki kemer/çukur gibi silüette görünmeyen iç şekli verir. 45° görünümlerde burun pikselleri için FLAME UV eşleşmesi, MediaPipe'ın çaprazda zayıf kalan burun noktalarını tamamlar (sentetik yer gerçeğinde burun hatası: MediaPipe 4,2 mm, UV 3,2–4,4 mm). Gölgeli sentetik test: 0,87 → 0,81 mm. Ağırlıklar yoksa adım atlanır | `backend/p3dmm.py`, `backend/fit.py` |
| 45° burun iç kenarı (Depth Anything V2 Small) | Çapraz görünümde burnun yanağa bakan iç kenarı dış silüette görünmez; tek görüntüden göreli derinlik haritası bu kenarı bulur ve burun ince ayarına ek hedef olarak verilir. **Deneysel, varsayılan kapalı** (`fit.DEPTH_CUE`): sentetik katkısı küçük (2,75 → 2,72 mm), gerçek fotoğraflarla doğrulanmadı | `backend/depth_cue.py`, `backend/fit.py` |
| Profil (±90°, isteğe bağlı) | Tam profilde yüz noktaları güvenilmediği için yalnız silüet kullanılır: kamera, ön kameranın başın dikey ekseni etrafında 90° döndürülmesiyle başlar, burun ucu silüetin uç noktasına taşınır ve silüete hizalanır (ICP). Hizalama tutmazsa ya da MediaPipe fotoğrafı profilden az dönük ölçerse fotoğraf atlanır. Geometriye 1,5 ağırlıkla katılır (sentetik ölçümle seçildi), dokuya katılmaz; modelin profil uyumu (mm) bilgi panelinde gösterilir | `backend/fit.py` |
| Video (5–10 sn, isteğe bağlı) | Eksik açılar videodan tamamlanır. Ön ve çapraz yuvalar anahtar karelerden seçilir (açıya yakınlık, sonra netlik; açı iki anahtar karenin arasında kaldıysa ara kare çözülür). Profil yuvaları için CUDA varsa video NVDEC ile baştan sona çözülür, saniyede 15 karede baş açısı ölçülür; MediaPipe'ın yüzü kaybettiği dizinin ortası ya da açının doyduğu platonun ortası profil anı sayılır ve yalnız o kare 2048 px çıkarılır (GPU yoksa anahtar karelerden silüetle seçilir). Profiller, yüklenen çapraz fotoğraflarla aynı yöne bakacak şekilde yuvalanır. Geliştirme verisinde burun profil silüet hatası yalnız fotoğrafla 1,1–1,3 mm, video profilleriyle 0,6–0,75 mm (aynı kareler üzerinde ölçüldü) | `backend/video.py`, `backend/autopose.py` |
| Yanak, çene ve baş arkası | En az iki görünümdeki ten sınırına göre yanak genişliği ve çene yüksekliği yerel olarak ayarlanır (en çok 5 mm). Hizalanmış profilde arka ten sınırı görünüyorsa baş derinliği en çok 7 mm değişir. Görünmüyorsa yüz genişliğine ölçeklenen şablon, düz kalan arkayı tamamlar. | `backend/head_contour.py` |
| Çene oturtma | Çene ucunun öne çıkıklığı, eğimi ve yüksekliği için üç yerel alan; dudak altından boyuna sönümlenir, dudak/burun/göz/kulak sabit. Ön ve profil silüetine en küçük kareler + adım yarılama; kenar farkını kötüleştiren adım reddedilir (en çok 4–6 mm) | `backend/chin_fit.py` |
| **Kendi eğittiğimiz burun ağı** | `NoseRegressorV3` (304.591 parametre): fotoğraflardan alınan 96×96, 9 kanallı burun kırpımlarından (parlaklık, gradyan, yüzey normali, görünürlük, UV) 15 yerel anatomik düzeltme (sırt, uç, kolumella, kanatlar, oluklar) tahmin eder, köşe başına en çok 6 mm. FLAME 2023 Open'dan üretilen 640 sentetik kimlik × 6 varyantla ön eğitim + üretim oturtmasından gelen çiftlerle uyarlama (Colab Pro T4). Sentetik testte burun hatası 1,88 → 0,79 mm. Test sırasında kişiye özel eğitim yok. Ayrıntı: [`docs/BURUN_EGITIMI.md`](docs/BURUN_EGITIMI.md) | `backend/learned_nose.py`, `assets/learned_nose/nose-v3.pt` |
| Fotoğrafla doğrulama | Ağın düzeltmesi sabit kameralarda %25/50/75/100 kuvvetle denenir; görünür burun kenarını ve profili bozmayan aday seçilir, iyileştirmiyorsa FLAME sonucu korunur (`meta.json` → `nose_refinement`) | `backend/nose_validation.py` |
| Profil hattı oturtma | Kabul edilen ±90° profillerde burun orta hattı ve alt yüz (dudak/çene) fotoğraf kenarına B-spline ile oturtulur (en çok 4 mm, ön silüeti kötüleştirirse geri alınır); ardından profil korumalı burun yüzeyi yumuşatma | `backend/profile_carve.py` |
| Saç ve kulak | Saç fotoğraftan modellenmez: herkese aynı üslupta kısa saç başlığı. Kulak şablon FLAME kulağıdır (ten renginde, 2,5 mm önde); fotoğraftan kulak oturtma kulak kökünde taşma yaptığı için kapalı | `backend/pipeline.py`, `backend/texture.py` |
| Doku | Fotoğraflar UV atlasına izdüşürülür; görünürlük (z-buffer), açı ağırlığı, segmentasyon maskesi, yüz bölgesinde saç pikseli reddi, görünümler arası renk eşitleme. İki bantlı harmanlama: renk/ışık görünümler arasında yumuşak geçer, ince ayrıntı (kaş, gözenek) en dik bakan görünümden gelir. Görülmeyen bölge saç/ten rengiyle dolar; ada kenarları normalize bulanıklık ve kenar taşırmayla dikişsiz kalır | `backend/texture.py` |
| UV atlası | FLAME paketinde UV olmadığı için üretilir: yüz + burun + dudak tek parça harita (mean-value gömme + gerilme azaltma, burunda dikiş yok, atlasın ~%84'ü), kalan parçalar xatlas ile sağ şeride paketlenir. Ölçüm: `scripts/uv_stats.py` | `backend/uvmap.py` |
| Burun araçları | Kişiye uyarlanmış köşe ağırlık alanları; tarayıcıda anlık uygulanır, sınırda yumuşak sönümlenir | `backend/tools.py`, `frontend/src/viewer.js` |
| Arayüz | Yükleme + kontrol, süre sayacı, 6 standart görünüm, araca göre kamera, geri al/sıfırla, yan yana ve perde karşılaştırma, GLB/JSON dışa aktarma | `frontend/` |

Model üretimi GPU'da (RTX 4070 Laptop, 8 GB) yerel olarak çalışır; burun düzenleme tamamen tarayıcıda yapılır. Gerçek fotoğraflarla yüklemeden düzenlenebilir modele süre sıcak sunucuda 3 fotoğrafla ~25–35 sn'dir (videodan/profilden ek açılarla ~50 sn). Art arda üç kişide tüm GPU belleği en çok 3,2 GB kullanıldı.

## MVP durumu

- [x] Ön, sağ çapraz ve sol çapraz fotoğraf yükleme ve kalite kontrolü
- [x] Kişiye özgü 3D kafa ve fotoğraf tabanlı doku
- [x] Döndürme, yakınlaştırma ve altı standart kamera açısı
- [x] Altı temel burun düzenleme aracı
- [x] Araca göre kamera açısı, geri alma ve sıfırlama
- [x] Yan yana ve perde tipi öncesi/sonrası karşılaştırma
- [x] Orijinal dokulu GLB, düzenlenmiş GLB ve değişiklik JSON dosyası dışa aktarma
- [x] 10 dakika sınırının çok altında model üretimi (RTX 4070 Laptop 8 GB, sıcak sunucu: 3 fotoğrafla ~25–35 sn, profil/video ile ~50 sn)
- [x] Profil (±90°) fotoğraflarının silüet için kullanılması
- [x] Video girdisi (bonus): videodan profil kareleri
- [x] Ek 6 burun aracı, ölçüm çizgileri (F15), fark haritası (F16), 6 görünüm pafta (F17)

### Burun araçları

| Araç | Aralık | Referans görünüm |
| --- | --- | --- |
| Burun sırtı kemeri | −4 / +2 mm (belirgin kemerde alt sınır kemer yüksekliğine göre −8 mm'ye kadar genişler) | Profil |
| Burun ucu çıkıklığı | −5 / +4 mm | Profil |
| Burun ucu kalkıklığı | −15° / +20° | Profil |
| Burun ucu genişliği | −3 / +2 mm | Ön |
| Kanat tabanı genişliği | −4 / +2 mm | Alt |
| Burun sırtı genişliği | −3 / +2 mm | Ön |
| *Ek:* Burun kökü | ±3 mm | Profil |
| *Ek:* Burun uzunluğu | ±5 mm | Profil |
| *Ek:* Delikler arası köprü | ±3 mm | Profil |
| *Ek:* Kanat açıklığı | ±2 mm | Alt |
| *Ek:* Eğrilik düzeltme | %0–100 | Ön |
| *Ek:* Uç üstü çukurluğu | ±2 mm | Profil |

Aralıklar şartnamedeki önerilen aralıkları kapsar. FLAME metre ölçeğindedir; mm değerleri modelin kendi ölçeğinde uygulanır. Fiziksel doğruluk ölçek kalibrasyonuna (kamera odak tahmini) bağlıdır.

**Birim doğrulaması:** `scripts/check_tools_mm.py`, tarayıcının formülüyle her aracı uç değerlerinde uygulayıp ölçer. 3 kişi, 12 araç, 68 ölçümde en büyük birim hatası 0,06 mm. Göz küresi, göz kapağı ve dudaktaki hareket ≤ 0,07 mm. Ayrıntı: [`docs/ARAC_DOGRULAMA.md`](docs/ARAC_DOGRULAMA.md).

## Klasör yapısı

```text
backend/            FastAPI sunucusu ve rekonstrüksiyon akışı
  server.py         API: /api/check, /api/jobs, /api/runs/{id}/...
  pipeline.py       uçtan uca akış
  landmarks.py      fotoğraf yükleme, MediaPipe, kalite kontrolü, segmentasyon
  flame.py          FLAME katmanı (PyTorch)
  fit.py            çok açılı oturtma + silüet aşaması
  texture.py        doku pişirme ve GLB dışa aktarma
  uvmap.py          UV atlası
  raster.py         numpy rasterleştirici
  tools.py          burun aracı ağırlıkları
  sam.py            SAM 2.1 ile keskin kafa sınırı
  p3dmm.py          Pixel3DMM normal + UV tahmini (CC BY-NC)
  depth_cue.py      Depth Anything V2 Small ile 45° burun iç kenarı
frontend/           Vite + Three.js arayüzü
scripts/            kurulum, test ve hata ayıklama betikleri
assets/             FLAME (repoda); MediaPipe/SAM modelleri ve önbellek (git dışı, kurulumda iner)
```

## Kurulum

Gereken: Python 3.12, Node.js 20+, Git, NVIDIA GPU + güncel sürücü (CPU'da da çalışır, daha yavaş).

Tek komut (ortam, PyTorch, SAM 2, modeller, UV atlası, arayüz derlemesi):

```powershell
powershell -ExecutionPolicy Bypass -File setup.ps1
```

Ardından `.venv\Scripts\python -m uvicorn backend.server:app --host 127.0.0.1 --port 8000` → http://localhost:8000. Elle kurulum adımları:

```powershell
uv venv --python 3.12 .venv
uv pip install --python .venv\Scripts\python.exe torch torchvision --index-url https://download.pytorch.org/whl/cu124
uv pip install --python .venv\Scripts\python.exe -r requirements.txt
$env:SAM2_BUILD_CUDA = "0"; uv pip install --python .venv\Scripts\python.exe --no-deps git+https://github.com/facebookresearch/sam2.git
```

FLAME 2023 Open (CC-BY-4.0), FLAME maskeleri ve MediaPipe gömmesi repoda `assets/flame/` altında gelir (atıf: `assets/flame/LICENSE.md`). MediaPipe ve SAM 2 modelleri indirilir, UV atlası önceden hesaplanır. Pixel3DMM kaynak kodu (8 MB) ve ağırlıkları (3,7 GB, yazarların Google Drive bağlantıları) da indirilir; inmezse akış bu adım olmadan çalışır, atlamak için `--no-pixel3dmm`:

```powershell
.venv\Scripts\python scripts\download_models.py
```

Çalıştırma (iki terminal):

```powershell
.venv\Scripts\python -m uvicorn backend.server:app --host 127.0.0.1 --port 8000
```

```powershell
cd frontend; npm install; npm run dev
```

Tarayıcıda http://localhost:5173 açılır. Tek sunucu için `npm run build` yapılırsa FastAPI `frontend/dist` klasörünü de sunar (http://localhost:8000).

Komut satırından: `.venv\Scripts\python scripts\run_dir.py <klasör> [run_id] [--debug]` (klasörde `front.jpg`, `right45.jpg`, `left45.jpg`). `--debug` silüet bindirmelerini `runs/<id>/` altına yazar, `--nosam` SAM'i kapatır. `scripts/sil_eval.py <klasör> <run_id>...` çalıştırmaların burun silüet hatasını (px) karşılaştırır. `scripts/synth_profile.py <run_id> [--deform=uc_cikiklik:3,kemer:2]` bir modeli 0°, ±45°, ±90°'den render edip 3 ve 5 fotoğrafla burun şekil hatasını (mm) ölçer.

## Bilinen sınırlar

- Odak uzaklığı sabit varsayılır (uzun kenarın 0,9 katı). 2x/3x portre lensiyle çekimde perspektif ve dolayısıyla mm ölçeği biraz kayabilir.
- Sol/sağ çaprazda üst dudak silüeti burun düzeltmesinin etki alanı (10 mm) dışında kaldığından birkaç mm önde kalabiliyor; bu alanı tüm yüze açmak burnu kötüleştirdi.
- Profil fotoğrafı yüz noktası olmadan hizalandığından kamerası kusursuz değil; bu yüzden geometriye düşük ağırlıkla katılır. Sentetik testte burun şekil hatası 3 ve 5 fotoğrafla aynıdır (0,43 mm); gerçek profil fotoğraflarıyla henüz ölçülmedi.
- Süreler makinenin anlık yüküne duyarlıdır: rasterleştirme GPU'da, dokunun bir kısmı CPU'da. Tarayıcı WebGL ile aynı GPU'yu paylaşınca süre uzar.
- Sunucu açıldıktan sonraki ilk üretim, GPU çekirdekleri ısınmadığı için ~10 sn daha uzun sürer (RTX 4060 Laptop, 5 fotoğraf: ilk 58 sn, sonraki 44 sn). Zamanlı kullanımdan önce bir deneme üretimi yapın.
- Burun altı ve burun deliği içi fotoğraflarda az görünür; bazı yüzlerde kolumella çevresinde hafif doku lekesi kalabilir.
- Saç ve kulak kişiye özgü değildir (bkz. Mimari → Saç ve kulak).
- Burun sırtı genişliği aracının etkisi önden gölgesiz görüntüde zor seçilir; fark haritasıyla (F16) görülür.
- Burun ayırt ediciliği: MediaPipe burun noktaları çapraz (45°) açıda ortalama bir buruna doğru kayar (sentetik testte uzun burunda 13–23 px); bu yüzden çapraz görünümde burun ucu/kanat noktaları kullanılmaz, burun şekli silüetten gelir. Ölçüm: `scripts/nose_bench.py`, `scripts/nose_absurd.py`.

## Git çalışma akışı

`main` entegre ve çalışan sürümdür. Değişiklikler kısa ömürlü dallarda yapılıp main'e birleştirilir.

## Veri güvenliği

- Gönüllü fotoğrafları, videoları ve bunlardan üretilen yüz modelleri repoya eklenmez veya internete yüklenmez (`foto/`, `data/`, `runs/` git dışındadır).
- Tüm işlem yerel makinede yapılır; bulut servisi kullanılmaz.
- Arayüzdeki "Verileri sil" düğmesi o kişiye ait modeli ve dokuyu sunucudan siler.
- Ücretli, kapalı 3D rekonstrüksiyon API'leri kullanılmaz.

## Kullanılan modeller ve lisanslar

| Bileşen | Kullanım | Lisans |
| --- | --- | --- |
| FLAME 2023 Open | Parametrik kafa modeli | CC-BY-4.0 (ticari kullanım serbest) |
| FLAME vertex masks, MediaPipe landmark embedding | Bölge maskeleri, yüz noktası eşlemesi | MPI FLAME sitesi (herkese açık indirme) |
| MediaPipe Face Landmarker | 478 yüz noktası, baş pozu | Apache 2.0 |
| MediaPipe Selfie Multiclass Segmenter | Saç/ten/arka plan maskesi | Apache 2.0 |
| SAM 2.1 hiera-small (Meta) | Keskin kafa/yüz sınırı | Apache 2.0 |
| ⚠️ Pixel3DMM (Giebenhain ve ark., kod ve ağırlıklar) | Piksel başına yüzey normali ve FLAME UV tahmini | **CC BY-NC 4.0 — ticari kullanıma kapalı** |
| timm, PyTorch Lightning, einops | Pixel3DMM ağının çalıştırılması | Apache 2.0 / Apache 2.0 / MIT |
| Depth Anything V2 Small (`depth-anything/Depth-Anything-V2-Small-hf`) | 45° görünümde burun iç kenarı için göreli derinlik (deneysel, varsayılan kapalı) | Apache 2.0 (yalnız Small; Base/Large CC BY-NC) |
| Hugging Face transformers, safetensors, huggingface-hub | Depth Anything modelinin yüklenmesi ve çalıştırılması | Apache 2.0 |
| NoseRegressorV3 (takımımızın eğittiği ağ, `assets/learned_nose/nose-v3.pt`) | Burun düzeltmesi | Kendi çalışmamız; eğitim verisi FLAME 2023 Open'dan sentetik üretildi (CC-BY-4.0), gönüllü fotoğrafı kullanılmadı |
| PyTorch | Optimizasyon | BSD-3 |
| xatlas (python-xatlas) | UV atlası | MIT |
| PyAV (`av`, FFmpeg) | Video kare çözümleme (NVDEC donanım hızlandırma) | BSD-3; birlikte gelen FFmpeg kütüphaneleri LGPL/GPL |
| OpenCV, NumPy, SciPy, trimesh, Pillow | Görüntü/geometri işlemleri | Apache 2.0 / BSD / MIT / HPND |
| FastAPI, Uvicorn | Sunucu | MIT / BSD |
| three.js, Vite | Arayüz | MIT |

**Ticari kullanıma izin vermeyen bileşen:** Pixel3DMM (https://github.com/SimonGiebenhain/pixel3dmm, commit `fcd1fa9`) CC BY-NC 4.0 lisanslıdır; yalnız araştırma/yarışma amaçlı kullanılır, repoya eklenmez (kurulumda indirilir, lisans metni `assets/pixel3dmm_src/repo/LICENSE`). Ticari bir kullanımda `backend/pipeline.py` içinde `USE_P3D = False` yapılmalı ya da ağırlıklar kaldırılmalıdır; akış bu adım olmadan çalışır.

FLAME'in doku uzayı (texture space) ticari kullanıma kapalı olduğu için **kullanılmamaktadır**; doku tamamen kişinin kendi fotoğraflarından gelir. Yarışmanın kullanım hakkı koşulları ve üçüncü taraf lisansları geçerlidir.
