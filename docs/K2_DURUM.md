# K2 · Doku, girdi ve backend: durum panosu

> Bu dosyayı Claude her adımdan sonra günceller. **Son güncelleme:** 5 Aralık 2026, ~16.30
> Rol: K2 · branch `feature/backend` · makine: RTX 4060 (gizli test günü yedek sunucu)

## Şu an neredeyiz?

**Bölüm 3'ü bekliyoruz, bu arada Bölüm 4–5 hazırlanıyor.** Ön işleme ve doku hazır ve main'de. Gerçek kafada dokuyu görmek için K1'in FLAME uydurmasının vereceği kamera bilgileri gerekiyor.

## Senden şimdi istenenler (sırasıyla)

1. **Dosyaları WhatsApp'tan sıkıştırmadan aktar.** Gelen video 478×850 piksele, fotoğraflar 150 KB'a düşürülmüş; bu doku kalitesini doğrudan bozar. WhatsApp'ta **"Belge" olarak** gönder, ya da USB, Drive veya AirDrop kullan. Aynı video ve fotoğrafların orijinallerini `data/` klasörüne koy.
2. **Videoyu tekrar çek, bu sefer tam profile kadar dön.** Şu anki video −58° ile +44° arasında kalıyor; burun profili için ±90° lazım. Kişi önce sağ omzuna bakana kadar, sonra sol omzuna bakana kadar yavaşça dönsün. Arka planda başka kimse olmasın (şu anki videoda arkada bir kişi var).
3. **Sağ ve sol profil fotoğrafı (90°)** çek. Aynı kurallar: telefon dikey, yüz kadrajı doldursun, yüz aydınlık.
4. **İkinci gönüllünün seti:** ön, sağ çapraz, sol çapraz ve video. Ayrı bir klasöre koy (`data/kisi2/`).
5. **K1'e sor:** FLAME indirildi mi, ilk uydurma ne zaman çalışır, çıktıda `cameras` alanı sözleşmedeki formatta (K, R, t) olacak mı?

## Bölümler

| # | Bölüm | Durum | Kullanılan araçlar | Çıktı |
|---|---|---|---|---|
| 0 | Kurulum ve iskelet | ✅ bitti | Python venv, FastAPI, Vite, Three.js | Uçtan uca akış (yer tutucu kafa) |
| 1 | Fotoğraf analizi | ✅ bitti, main'de | MediaPipe FaceLandmarker, OpenCV | 478 nokta, yaw ile otomatik poz, uyarılar. Gerçek sette doğrulandı (ön 0°, sağ +38,8°, sol −38,8°) |
| 2 | Doku | ✅ bitti, main'de | NumPy, OpenCV (torch'suz, Mac'te de çalışır) | UV izdüşüm, renk eşitleme, dikişsiz harman. Sentetik testte hata 0,85/255 |
| 3 | K1 ile birleşme | ⏳ **K1'i bekliyor** | FLAME kameraları + Bölüm 2 | Gerçek kişinin dokulu kafası (hedef G2, ~20.30) |
| 4 | Video (+5) | ✅ gerçek videoda çalışıyor | OpenCV, MediaPipe | 12 kare seçildi, açı −58° ile +44° arası. **Tam profile kadar dönen video lazım (madde 2)** |
| 5 | Benzerlik skoru, hız, yedek sunucu | 🟡 başladı | PyTorch 2.11 + CUDA 12.8 ✅ kurulu, RTX 4060'ı görüyor, FLAME (K1'den) | Fotoğraf ile render yan yana, % skor, toplam < 60 sn, 4060'ta yedek sunucu |
| 6 | Gerçek veriyle sağlamlaştırma | ⏳ sabah 08.00–10.00 | Tüm pipeline | Her gönüllüde çalışıyor |
| 7 | Prova ve gizli test | ⏳ 10.30 prova, 12.30 test | Ekran kaydı (OBS), sayaç | 3 kişi × < 1 dk |

## Ölçülen süreler (bu makine)

| Adım | Süre |
|---|---|
| Model yükleme (sunucu açılışında bir kez) | 0,8 sn |
| 3 fotoğraf analizi | 0,06–0,2 sn |
| Video analizi (10 sn, 1080p) | ~1 sn |
| Gerçek video (7 sn, 433 kare, 478×850) | 12 kare seçildi |
| Doku (1024², 3 görünüm) | 1,5–1,8 sn (yük altındayken 3,5 sn) |

## Ekip için not

- PyTorch kurulum dosyaları bu makinede `heketon/wheels/` altında (2,7 GB). Başka bir Windows + Python 3.12 makinesine USB ile taşınıp `pip install torch-*.whl torchvision-*.whl` ile internetsiz kurulabilir. Okul ağı büyük indirmeleri kesiyor.

## Bilinen açıklar

- Çapraz fotoğraflar 45° değil ~39° çekilmiş. Sınıflama sorunsuz, ama **K1 kamera açısını sabit 45° varsaymamalı**, bizim ölçtüğümüz `yaw` değerini kullanmalı.
- Tam profilde (90°) MediaPipe yüzü bulamayabilir. Bulamazsa o fotoğraf uyarıyla atlanır, akış bozulmaz.
- Doku kafa üstü/arkası eşikleri insan boyutlu bir kafaya göre ayarlı; FLAME ile denenmedi.
- Gözlük tespiti yok.

## Komutlar

```bash
cd backend
.venv/Scripts/python -m preprocessing.report ../data   # GÖRSEL RAPOR -> outputs/rapor/index.html (tarayıcıda aç)
.venv/Scripts/python -m preprocessing.cli ../data      # fotoğrafları kontrol et (poz, uyarılar)
.venv/Scripts/python texture/selftest.py               # doku testi (sentetik)
.venv/Scripts/python -m uvicorn app.main:app --host 0.0.0.0 --port 8000   # sunucu
```
