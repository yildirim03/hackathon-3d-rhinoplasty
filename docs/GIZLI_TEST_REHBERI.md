# Gizli Test (12.30–13.00) ve Teslim Operasyon Rehberi

> Güncel `main` mimarisine (`backend/server.py` + `FLAME 2023 Open` + `SAM 2.1` + `Vite/Three.js`) göre hazırlanmıştır.

## 1. Kod Dondurma ve Isıtma (12.15–12.30)

1. **Tek sunucu veya iki terminal ile başlatın** (GPU makinesinde — ör. RTX 4070 Laptop 8 GB):
   ```powershell
   # Seçenek A (Önerilen: tek sunucu, frontend/dist build sonrası)
   cd frontend && npm run build && cd ..
   .venv\Scripts\python -m uvicorn backend.server:app --host 127.0.0.1 --port 8000
   # Tarayıcı: http://127.0.0.1:8000

   # Seçenek B (İki terminal, geliştirme modu)
   .venv\Scripts\python -m uvicorn backend.server:app --host 127.0.0.1 --port 8000
   cd frontend && npm run dev
   # Tarayıcı: http://localhost:5173
   ```
2. **Soğuk başlangıç olmaması için sunucuyu önceden açın:** `backend/server.py` açılış `lifespan` aşamasında arka planda `pipeline.warmup()` çalıştırır (`FLAME`, `MediaPipe`, `SAM 2.1`). İlk istekten önce terminalde ısınmanın bittiğinden emin olun; sıcak sunucuda üretim süresi **~18–20 sn**'dir.
3. **Ekran kaydını hazırlayın:** OBS veya Windows/macOS ekran kaydı aracında **görev çubuğu / menü çubuğu saatinin net göründüğünden** emin olun. Uygulamanın sağ üstündeki sayaç (`#timer`) yükleme anından düzenlenebilir model açılana kadar süreyi otomatik gösterir.
4. `git tag v1.0-test` ile 12.30 kod dondurma sürümünü etiketleyin (`data/`, `foto/`, `runs/` ve `assets/` git dışındadır).

---

## 2. Gizli Test Akışı (12.30–13.00)

> **Puan Şartı:** Kişi 1 zorunludur ve modeli en fazla **10 dakikada** çıkmalıdır (**< 1 dk ise +20 hız bonusu**). Kişi 2 ve Kişi 3 isteğe bağlıdır ve her biri **+5 bonus** getirir.

1. **Ekran kaydını başlatın** (saat görünür).
2. **Önce Kişi 1:**
   - **Ön**, **Sağ çapraz (~45°)** ve **Sol çapraz (~45°)** zorunlu alanlarına fotoğrafları seçin veya sürükleyip bırakın.
   - Gizli sette varsa **Sağ profil (+90°)** ve **Sol profil (-90°)** fotoğraflarını *"İsteğe bağlı: profil fotoğrafları"* bölümüne ekleyin.
   - Her kutuda `/api/check` yanıtının `✓ Uygun` (ve çapraz/profil yön tutarlılığının hatasız) olduğunu kontrol edin.
   - **"3D modeli oluştur"** düğmesine basın. İlerleme çubuğu ve canlı kronometre (`~18–20 sn`) tamamlanınca editör otomatik açılır.
   - Editörde **Yan yana** / **Perde**, **Ölçüm (F15)**, **Fark (F16)** ve **Fotoğrafla karşılaştır** ile modeli hızlıca doğrulayıp sağ panelden dışa aktarın:
     - **Düzenlenmemiş model (GLB)** → `model_oncesi.glb` (Kişi 1 için adlandırıp saklayın: ör. `kisi1_model_oncesi.glb`)
     - **Düzenlenmiş model (GLB)** → `model_sonrasi.glb`
     - **Değişiklik listesi (JSON)** → `degisiklikler.json`
     - **6 görünüm pafta (PNG · F17)** → `burun_6_gorunum_pafta.png`
3. **Ardından Kişi 2 ve Kişi 3 (+5'er Bonus):**
   - **"Yeni fotoğraflar"** düğmesine basıp aynı akışı sırayla Kişi 2 ve Kişi 3 için tekrarlayın, çıktı dosyalarını kişi adıyla kaydedin (`kisi2_...`, `kisi3_...`).
   - Herhangi bir modeli sonradan doğrudan tarayıcıda açmak için URL'ye `?run=<run_id>` parametresini ekleyebilirsiniz (çıktılar `runs/<run_id>/` altındadır).
4. **Acil Durum Yedekleri (Bir Kişide Sorun Çıkarsa):**
   - Profil fotoğrafı hizalamayı bozarsa profil slotlarını boş bırakıp yalnızca **3 zorunlu fotoğrafla (Ön, Sağ çapraz, Sol çapraz)** tekrar üretin.
   - SAM 2.1 adımında sorun veya gecikme yaşanırsa CLI yedeğiyle SAM'siz çalıştırın:
     ```powershell
     .venv\Scripts\python scripts\run_dir.py <klasor> kisi1_yedek --nosam
     ```
     Ardından tarayıcıda `?run=kisi1_yedek` ile modeli açıp GLB/Pafta dışa aktarın.

---

## 3. Saat 13.00 Yükleme Kontrol Listesi (`hackathon.prosicht.com`)

Organizasyonun verdiği 6 karakterlik takım koduyla giriş yapıp aşağıdaki dosyaları yükleyin (dosya başı ≤ 2 GB, toplam ≤ 6 GB):

- [ ] **Kaynak kod linki:** GitHub repo bağlantısı (`README.md` eksiksiz; gönüllü fotoğrafı ve `runs/` yok)
- [ ] **Üretim ekran kaydı:** Baştan sona saat görünür ekran kaydı (Kişi 1 + Kişi 2 + Kişi 3 üretimleri)
- [ ] **Üretilen modeller ve JSON:** `kisi1_model_oncesi.glb` (ve Kişi 2/3 GLB'leri) + `degisiklikler.json` + (isteğe bağlı) `burun_6_gorunum_pafta.png`
- [ ] **Sunum dosyası:** `docs/sunum.html` üzerinden `PDF Olarak Kaydet / Yazdır` ile alınan 6 slaytlık PDF
- [ ] **Demo ekran kaydı (önerilen 2–3 dk):** Yükleme, `< 1 dk` üretim, 6 görünüm, araçlar, perde/yan yana, ölçüm, fark haritası ve GLB/JSON/Pafta dışa aktarma akışı

## 3.1. Prova sonucu (6 Aralık 01.50) ve hız uyarısı

Jürinin vereceği biçimde ham klasörler (fotoğraf + video) arayüze art arda yüklendi, ekran kaydı alındı:

| Kişi | Girdi | Kontrol | Yüklemeden modele | Profil |
|---|---|---:|---:|---|
| A | 6 fotoğraf + video | 3,5 sn | 85 sn | iki profil videodan, 0,34 / 0,54 mm |
| B | 3 fotoğraf + video | 2,3 sn | 81 sn | iki profil videodan, 0,33 / 0,61 mm |
| C | 5 fotoğraf | 2,2 sn | 68 sn | iki profil fotoğraftan, 0,30 / 0,30 mm |

Üç kişide de model çıktı, açılar otomatik yerleşti, GLB ve JSON indirildi, tarayıcıda hata yok.

**Süre uyarısı:** Aynı kod birkaç saat önce aynı bilgisayarda 28–33 sn sürüyordu. Provada CPU'daki adımlar dahil her aşama yaklaşık 2 kat yavaşladı (ör. MediaPipe 1,6 → 4,5 sn). Yani kod değil, makinenin güç/ısı durumu yavaşlamış. +20 hız bonusu (< 1 dk) için test üretiminden önce:

- [ ] Şarj aleti takılı, Windows güç modu **En iyi performans**, OMEN Gaming Hub / Command Center'da **Performans** modu.
- [ ] Başka GPU kullanan uygulama yok; eski `python` süreçleri kapalı (Görev Yöneticisi).
- [ ] Sunucu ısınmış (`isinma tamam` satırı) ve bir deneme üretimi yapılmış.
- [ ] Bir deneme üretiminde süre < 40 sn görülmeden gerçek teste geçmeyin.

---

## 4. Etkinlik Sonu KVKK Temizliği

- Yarışma ve jüri değerlendirmesi tamamlandıktan sonra arayüzdeki **"Verileri sil"** (`DELETE /api/runs/{rid}`) düğmesiyle veya sunucudaki `runs/` ve `data/` klasörlerini silerek tüm gönüllü fotoğraflarını ve üretilen 3D yüz modellerini kalıcı olarak temizleyin.
