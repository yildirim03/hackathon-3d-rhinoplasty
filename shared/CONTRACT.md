# Ortak sözleşme

Herkes bu dosyaya uyar. Değişiklik gerekiyorsa önce ekibe söyle, sonra burayı ve kodu **aynı commit'te** güncelle.

## Koordinatlar ve birimler
- GLB içinde birim **metre**. Arayüzde gösterilen değerler mm.
- Eksenler: **Y yukarı, +Z ön** (burun ucu en büyük z değerinde), +X kişinin solu (glTF standardı).
- Baş dik ve karşıya bakar: göz çizgisi yatay, yüzün orta çizgisi x = 0.
- Burun aracının mm değeri: aracın en çok oynattığı vertex'in yer değiştirmesi.
- Ölçek kalibrasyonu: iris çapı 11,7 mm kabul edilir (MediaPipe iris noktaları).

## API

### `GET /api/health`
`{"status": "ok", "gpu": "NVIDIA GeForce RTX 4070" | null, "pipeline": "v0"}`

### `POST /api/reconstruct` (multipart/form-data)
| Alan | Zorunlu | Not |
|---|---|---|
| `images` | evet, en az 3 | Sıra önemsiz; poz (ön, sağ, sol, profil) otomatik bulunur |
| `video` | hayır | 5–10 sn dönme videosu |
| `person` | hayır | `p1`, `p2`, `p3` (çıktı klasörü adı) |
| `pipeline` | hayır | `v0` / `v1` / `v2` / `v3` (yedeğe düşmek için) |

Cevap (200):
```json
{
  "job_id": "p1-20261206-124110",
  "model_url": "/outputs/p1-20261206-124110/head.glb",
  "landmarks_url": "/outputs/p1-20261206-124110/landmarks.json",
  "regions_url": "/shared/nose_regions.json",
  "timings": {"preprocess": 0.8, "fit": 6.2, "texture": 3.1, "export": 0.4, "total": 10.5},
  "similarity": {"front": 0.93, "left45": 0.88, "right45": 0.89},
  "poses": {"front": "IMG_01.jpg", "left45": "IMG_02.jpg", "right45": "IMG_03.jpg"},
  "used_video_frames": 12,
  "pipeline": "v2",
  "placeholder": false,
  "warnings": [{"code": "blurry", "file": "IMG_02.jpg", "message": "Fotoğraf bulanık görünüyor, daha net bir kare deneyin."}]
}
```
Hata (422): `{"detail": [{"code": "no_face", "file": "x.jpg", "message": "Bu fotoğrafta yüz bulunamadı."}]}`

Uyarı kodları: `no_face`, `blurry`, `wrong_pose`, `missing_pose`, `multiple_faces`, `low_light`, `unreadable`, `too_many`, `too_large` (`glasses` henüz yok).

## Backend iç arayüzleri (`backend/app/pipeline.py` bunları sırayla çağırır)
| Modül | Fonksiyon | Girdi → Çıktı | Sahibi |
|---|---|---|---|
| `preprocessing` | `analyze(images, video)` | → `Preprocessed` (görüntüler, 478 landmark, yaw/pitch, uyarılar) | backend |
| `reconstruction` | `fit(pre)` | → `FitResult` (vertices, faces, uv, kameralar) | reconstruction |
| `texture` | `bake(pre, fit)` | → RGB doku (H×W×3 uint8) | backend |
| `export` | `to_glb(fit, texture, path)` | → GLB dosyası | backend |

### Kamera formatı (`FitResult.cameras`, reconstruction üretir, texture tüketir)
`cameras[view.name] = {"K": 3×3, "R": 3×3, "t": [3]}` (numpy ya da liste)
- Dünya: metre, Y yukarı, +Z ön. Kamera: OpenCV (x sağ, y aşağı, z ileri).
- `x_cam = R @ X_world + t`, piksel `u,v = (K @ x_cam)[:2] / z`.
- K, `preprocessing.load_image` sonrası görüntünün (uzun kenar ≤ 1600 px) piksel koordinatlarındadır.
- Örnek: yüze tam önden 0,6 m'den bakan kamera: `R = diag(1, -1, -1)`, `t = [0, 0, 0.6]`.

### Poz açıları (`View.yaw`, `View.pitch`, derece)
- `yaw > 0`: kişi başını **kendi sağına** çevirmiş. Kameraya sol yanağı yaklaşır, sağ yanağı ise görünmez olur.
- Pozlar: `|yaw| < 15` → front; `25–60` → right45 (yaw>0) / left45 (yaw<0); `> 65` → right90 / left90.
- `pitch > 0`: baş yukarı kalkık.

## Dosyalar
- `shared/nose_tools.json`: 12 aracın tek kaynağı (anahtar, etiket, aralık, referans görünüm).
- `shared/nose_regions.json`: sabit topolojide burun bölgelerinin vertex indeksleri ve ağırlıkları. Sahibi deformation; FLAME şablonu gelince üretilir.
- `outputs/<job_id>/`: `head.glb`, `landmarks.json`, `meta.json`. Bu klasör **git'e girmez**.

## changes.json (dışa aktarma)
```json
{
  "person": "p1",
  "source_model": "head.glb",
  "units": {"length": "mm", "angle": "deg"},
  "tools": {"dorsal_hump_mm": -2.0, "tip_rotation_deg": 5.0, "...": 0},
  "created": "2026-12-06T12:41:10+03:00"
}
```
`tools` anahtarları `shared/nose_tools.json` içindeki `key` alanlarıyla birebir aynıdır. Sıfır olanlar da yazılır.
