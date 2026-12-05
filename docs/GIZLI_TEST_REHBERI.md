# Gizli Test (12:30–13:00) ve Teslim Operasyon Rehberi

## 1. Kod Dondurma Öncesi (12:15–12:30)
1. `./start.sh` ile backend + frontend sunucularını çalıştırın (`POST /warmup` otomatik çalışır, soğuk başlangıç olmaz).
2. Ekran kaydı aracını (**OBS** veya macOS `Cmd+Shift+5`) açın ve **sistem saatinin menü çubuğunda net göründüğünden** emin olun.
3. Uygulamada bir kez **"Örnek Kişi ile Hızlı Demo Aç"** deyip sahnenin hızlı açıldığını doğrulayın, sonra **"Yeni Kişi"** butonuna dönün.
4. `git tag v1.0-test` ile 12:30 sürümünü etiketleyin (`data/` ve `outputs/` repoda olmamalı!).

---

## 2. Gizli Test Akışı (12:30–13:00)
> Kural: Kişi 1 zorunludur ve modeli en fazla 10 dakikada çıkmalıdır (< 1 dk ise **+20 hız bonusu**).

1. **Ekran kaydını başlatın** (saat görünür).
2. **Önce Kişi 1 (`p1`)**:
   - Test Kişisi açılır menüsünden **Kişi 1**'i seçin.
   - Klasördeki tüm fotoğraf ve videoyu tek hamlede toplu sürükle-bırak alanına atın (veya Ön / Sağ Çapraz / Sol Çapraz kartlarına seçin).
   - **"3D Kafa ve Doku Üret"** butonuna basın; sayaç `< 60 sn` altında durduğunda model açılır.
   - Kısaca **Perde**, **Ölçüm**, **Fark Haritası** kontrolü yapıp **Dışa Aktar** menüsünden:
     - `Orijinal Model (.glb)`
     - `Değişiklik Listesi (changes.json)`
     - `6 Görünüm PNG Pafta` dosyalarını indirin.
3. **Ardından Kişi 2 (`p2`, +5 Bonus) ve Kişi 3 (`p3`, +5 Bonus)**:
   - **"Yeni Kişi"** → Kişi 2 seç → yükle → üret → Orijinal GLB + JSON indir.
   - **"Yeni Kişi"** → Kişi 3 seç → yükle → üret → Orijinal GLB + JSON indir.
4. **Acil Durum Geri Düşüşü**:
   - Eğer K1/K2 entegreli `v3` veya `v2` bir kişide sorun çıkarırsa Pipeline seçiciden `v1` veya `v0` seçin; yerleşik fallback `< 2 sn` içinde dokulu modeli çıkarır.

---

## 3. Saat 13:00 Yükleme Kontrol Listesi (`hackathon.prosicht.com`)
Takım kodu (6 karakter) ile giriş yapıp aşağıdakileri yükleyin:
- [ ] **Kaynak kod linki** (GitHub/GitLab, `README.md` eksiksiz, fotoğraf/model yok)
- [ ] **Üretim ekran kaydı** (saat görünür, başlangıçtan 3 kişinin modeline kadar)
- [ ] **Üretilen modeller** (`p1_original_head.glb`, `p1_changes.json` ve varsa `p2`, `p3`)
- [ ] **Sunum dosyası** (`docs/sunum.html` üzerinden `PDF Olarak Kaydet` ile üretilen 6 slaytlık PDF)
- [ ] **Demo kaydı (önerilen 2–3 dk)**: Araçlar, perde, ölçüm çizgileri, fark haritası ve pafta gösterimi
