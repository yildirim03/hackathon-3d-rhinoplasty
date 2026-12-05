# Hackathon — 3D Rhinoplasty Simulation

Marmara Bölgesi Yapay Zekâ Hackathonu | 5–6 Aralık 2026 | Sakarya Üniversitesi

## Proje amacı

Üç farklı açıdan çekilmiş yüz fotoğrafından kişiye özgü, dokulu ve düzenlenebilir bir 3D kafa modeli üretmek; burun geometrisini interaktif olarak değiştirmek ve öncesi/sonrası görünümlerini karşılaştırmak.

> Geliştirme aşamasındadır. Bu uygulama görsel simülasyon amaçlıdır; cerrahi sonuç garantisi vermez.

## Planlanan mimari

```mermaid
flowchart LR
    A[ Vite + Three.js ] -->|Fotoğraflar| B[ FastAPI ]
    B --> C[ OpenCV + MediaPipe ]
    C --> D[ FLAME fitting ]
    D --> E[ Burun ince ayarı ]
    E --> F[ UV doku ve GLB export ]
    F -->|GLB + metadata| A
```

| Katman | Planlanan teknoloji |
| --- | --- |
| Frontend | Vite, Three.js |
| Backend | FastAPI, Python |
| Görüntü işleme | OpenCV, MediaPipe |
| Rekonstrüksiyon | PyTorch, CUDA, FLAME 2023 Open |
| Model aktarımı | GLB, JSON |

Model üretimi RTX 4070 bulunan ekip bilgisayarında, interaktif burun düzenleme ise tarayıcıda gerçekleştirilecek şekilde planlanmaktadır. Model ve bağımlılık seçimleri fizibilite testlerinden sonra kesinleşecektir.

## MVP hedefleri

- [ ] Ön, sağ çapraz ve sol çapraz fotoğraf yükleme ve kalite kontrolü
- [ ] Kişiye özgü 3D kafa ve fotoğraf tabanlı doku
- [ ] Döndürme, yakınlaştırma ve altı standart kamera açısı
- [ ] Altı temel burun düzenleme aracı
- [ ] Araca göre kamera açısı, geri alma ve sıfırlama
- [ ] Yan yana ve perde tipi öncesi/sonrası karşılaştırma
- [ ] Orijinal dokulu GLB ve değişiklik JSON dosyası dışa aktarma
- [ ] Gizli test verisinde 10 dakikanın altında model üretimi (hedef: 1 dakikanın altında)

### Burun araçları

| Araç | Önerilen aralık |
| --- | --- |
| Burun sırtı kemeri | −4 / +2 mm |
| Burun ucu çıkıklığı | ±4 mm |
| Burun ucu kalkıklığı | ±15° |
| Burun ucu genişliği | −3 / +1 mm |
| Kanat tabanı genişliği | −4 / +2 mm |
| Burun sırtı genişliği | ±2 mm |

Fiziksel ölçülerin doğruluğu ölçek kalibrasyonuna bağlıdır.

## Planlanan klasör yapısı

```text
frontend/
  src/
    viewer/
    deformation/
    components/
    api/
backend/
  preprocessing/
  reconstruction/
  texture/
  export/
shared/
docs/
README.md
```

## Ekip ve Git çalışma akışı

| Rol | Branch | Sorumluluk | Makine |
| --- | --- | --- | --- |
| K1 · Geometri | `feature/reconstruction` | MediaPipe → FLAME uydurma, burun ince ayarı, iris ile ölçek | RTX 4070 + i7-13620H (test günü sunucu) |
| K2 · Doku ve girdi | `feature/backend` | Fotoğraf analizi, poz sınıflama, uyarılar, video kareleri, UV doku, GLB | RTX 4060 (yedek sunucu) |
| K3 · Burun araçları | `feature/deformation` | 12 burun aracı, bölge maskeleri, ölçüm çizgileri, fark haritası | RTX 3050 Ti + i7 11. nesil |
| K4 · Arayüz ve teslim | `feature/frontend` | Arayüz, görünümler, karşılaştırma, export, README, sunum | MacBook Air M2 |

- `main`: her zaman çalışan, entegre sürüm. Herkes kendi branch'inde çalışır, PR ile main'e birleştirir.
- Ortak format: **[shared/CONTRACT.md](shared/CONTRACT.md)**. Araç tanımları tek kaynaktan gelir: `shared/nose_tools.json`.
- Kod dondurma: **6 Aralık 12.30**, `git tag v1.0-test`.

## Kurulum

### Backend (Python 3.11 / 3.12)
```bash
cd backend
python -m venv .venv
# Windows: .venv\Scripts\activate    macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt            # çekirdek (Mac dahil her makine)
# CUDA makineleri ek olarak:
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements-ml.txt
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```
Kontrol: `http://localhost:8000/api/health`, `http://localhost:8000/docs`

### Frontend (Node 20+)
```bash
cd frontend
npm install
npm run dev                                         # http://localhost:5173
# Backend başka makinedeyse (örn. 4070):
API_URL=http://<4070-ip>:8000 npm run dev           # Windows PowerShell: $env:API_URL="http://<ip>:8000"; npm run dev
```
Açılışta şablon kafa yüklenir (`/api/template`). Böylece fotoğraf olmadan da araçlar ve görünümler geliştirilebilir.

### Lisanslı model dosyaları (repoya girmez)
- FLAME 2023 Open: https://flame.is.tue.mpg.de adresinden kayıt olup indirin, `backend/assets/flame/` altına koyun.
- MediaPipe FaceLandmarker modeli: `backend/assets/face_landmarker.task`

## Şu anki durum (iskelet, v0)
- Uçtan uca akış çalışıyor: upload → `/api/reconstruct` → GLB → görüntüleyici, 6 görünüm, animasyonlu kamera, 12 slider, geri al/sıfırla, sayaç, changes.json.
- Geometri, doku ve burun araçları şimdilik **yer tutucu**. Her modülün başında `TODO(...)` listesi var.

## Veri güvenliği ve lisans

- Gönüllü fotoğrafları, videoları ve bunlardan üretilen yüz modelleri repoya eklenmez veya internete yüklenmez.
- Kişisel veriler yerel olarak işlenir ve etkinlik sonunda silinir.
- Ücretli, kapalı 3D rekonstrüksiyon API'leri kullanılmaz.
- Kullanılan üçüncü taraf modellerin ve kütüphanelerin lisansları, seçilen sürümler doğrulandıktan sonra burada listelenecektir.
- Yarışmanın kullanım hakkı koşulları ve üçüncü taraf lisansları geçerlidir.
