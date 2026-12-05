# K2 · Doku, girdi ve backend: durum panosu

> Bu dosyayı Claude her adımdan sonra günceller. **Son güncelleme:** 5 Aralık 2026, ~16.00
> Rol: K2 · branch `feature/backend` · makine: RTX 4060 (gizli test günü yedek sunucu)

## Şu an neredeyiz?

**Bölüm 3'ü bekliyoruz, bu arada Bölüm 4–5 hazırlanıyor.** Ön işleme ve doku hazır ve main'de. Gerçek kafada dokuyu görmek için K1'in FLAME uydurmasının vereceği kamera bilgileri gerekiyor.

## Senden şimdi istenenler (sırasıyla)

1. **Video çek (Bölüm 4, +5 puan).** Fotoğraflardaki aynı kişi olsun.
   - Telefon dikey tutulsun, yüz kadrajın büyük kısmını kaplasın, alın açık, gözlük yok.
   - Işık iyi ve eşit olsun: pencereye ya da lambaya karşı değil, yüz aydınlık.
   - Kişi yerinde durur. Önce **sağ profile** (90°) döner, sonra yavaşça **önden geçip sol profile** kadar döner.
   - 6–10 saniye sürsün, kamera sabit kalsın (kişi dönsün, kamera değil).
   - Dosyayı `repo/data/` klasörüne koy (git'e girmez).
2. **Profil fotoğrafları çek** (sağ 90° ve sol 90°). İsteğe bağlı ama burun profilini netleştirir, jüri de profili puanlıyor (A3).
3. **İkinci bir gönüllü seti hazırla** (ön, sağ 45°, sol 45° ve video). Testte Kişi 2 ve 3 ayrı ayrı +5 puan; algoritmanın başka yüzde de çalıştığını görmemiz gerekiyor. Organizasyonun geliştirme seti varsa onu da `data/` altına koy.
4. **K1'e sor:** FLAME indirildi mi? İlk uydurma ne zaman çalışır? Çıktıda `cameras` alanını `shared/CONTRACT.md`'deki formatta (K, R, t) verecek mi?

## Bölümler

| # | Bölüm | Durum | Kullanılan araçlar | Çıktı |
|---|---|---|---|---|
| 0 | Kurulum ve iskelet | ✅ bitti | Python venv, FastAPI, Vite, Three.js | Uçtan uca akış (yer tutucu kafa) |
| 1 | Fotoğraf analizi | ✅ bitti, main'de | MediaPipe FaceLandmarker, OpenCV | 478 nokta, yaw ile otomatik poz, uyarılar. Gerçek sette doğrulandı (ön 0°, sağ +38,8°, sol −38,8°) |
| 2 | Doku | ✅ bitti, main'de | NumPy, OpenCV (torch'suz, Mac'te de çalışır) | UV izdüşüm, renk eşitleme, dikişsiz harman. Sentetik testte hata 0,85/255 |
| 3 | K1 ile birleşme | ⏳ **K1'i bekliyor** | FLAME kameraları + Bölüm 2 | Gerçek kişinin dokulu kafası (hedef G2, ~20.30) |
| 4 | Video (+5) | 🟡 kod hazır, gerçek video yok | OpenCV, MediaPipe | 8–15 kare seçimi (sentetikte 1 sn). **Gerçek video lazım (madde 1)** |
| 5 | Benzerlik skoru, hız, yedek sunucu | 🟡 başladı | PyTorch CUDA (kuruluyor), FLAME (K1'den) | Fotoğraf ile render yan yana, % skor, toplam < 60 sn, 4060'ta yedek sunucu |
| 6 | Gerçek veriyle sağlamlaştırma | ⏳ sabah 08.00–10.00 | Tüm pipeline | Her gönüllüde çalışıyor |
| 7 | Prova ve gizli test | ⏳ 10.30 prova, 12.30 test | Ekran kaydı (OBS), sayaç | 3 kişi × < 1 dk |

## Ölçülen süreler (bu makine)

| Adım | Süre |
|---|---|
| Model yükleme (sunucu açılışında bir kez) | 0,8 sn |
| 3 fotoğraf analizi | 0,06–0,2 sn |
| Video analizi (10 sn, 1080p) | ~1 sn |
| Doku (1024², 3 görünüm) | 1,5–1,8 sn (yük altındayken 3,5 sn) |

## Bilinen açıklar

- Çapraz fotoğraflar 45° değil ~39° çekilmiş. Sınıflama sorunsuz, ama **K1 kamera açısını sabit 45° varsaymamalı**, bizim ölçtüğümüz `yaw` değerini kullanmalı.
- Tam profilde (90°) MediaPipe yüzü bulamayabilir. Bulamazsa o fotoğraf uyarıyla atlanır, akış bozulmaz.
- Doku kafa üstü/arkası eşikleri insan boyutlu bir kafaya göre ayarlı; FLAME ile denenmedi.
- Gözlük tespiti yok.

## Komutlar

```bash
cd backend
.venv/Scripts/python -m preprocessing.cli ../data      # fotoğrafları kontrol et (poz, uyarılar)
.venv/Scripts/python texture/selftest.py               # doku testi (sentetik)
.venv/Scripts/python -m uvicorn app.main:app --host 0.0.0.0 --port 8000   # sunucu
```
