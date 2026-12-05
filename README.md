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

| Branch | Sorumluluk |
| --- | --- |
| main | Entegre, çalışan sürüm |
| feature/frontend | Arayüz ve 3D görüntüleme |
| feature/reconstruction | Yapay zekâ ve 3D geometri |
| feature/deformation | Burun deformasyon araçları |
| feature/backend | API, fotoğraf analizi, doku ve GLB |

Her üye kendi branch'inde çalışır. Değişiklikler pull request ile main'e birleştirilir. Branch'ler ve klasörler henüz oluşturulmamıştır.

## Kurulum

Kurulum komutları, bağımlılık sürümleri ve çalıştırma talimatları ilk çalışan prototip tamamlandığında eklenecektir.

## Veri güvenliği ve lisans

- Gönüllü fotoğrafları, videoları ve bunlardan üretilen yüz modelleri repoya eklenmez veya internete yüklenmez.
- Kişisel veriler yerel olarak işlenir ve etkinlik sonunda silinir.
- Ücretli, kapalı 3D rekonstrüksiyon API'leri kullanılmaz.
- Kullanılan üçüncü taraf modellerin ve kütüphanelerin lisansları, seçilen sürümler doğrulandıktan sonra burada listelenecektir.
- Yarışmanın kullanım hakkı koşulları ve üçüncü taraf lisansları geçerlidir.
