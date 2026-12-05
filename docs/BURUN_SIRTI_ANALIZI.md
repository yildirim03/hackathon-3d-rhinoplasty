# Üç fotoğraftan rekonstrüksiyonda yapay burun kemeri

5 Aralık 2026 · İncelenen sürüm [9ca4195](https://github.com/yildirim03/hackathon-3d-rhinoplasty/tree/9ca4195)

Aynı sentetik yüzün biri düzleştirilmiş, diğeri özgün iki burun geometrisini üç açıdan yeniden ürettik. Sırt yüksekliği hedeflerde 0,00 ve 1,45 mm iken sonuçlarda 0,80 ve 0,79 mm çıktı. Fark, model tarayıcıya yüklenmeden önce oluştu. Bu örnekte genel burun konumu iyileşirken kişiye özgü sırt biçimi kaybolabiliyor.

## Deney ve sonuç

Ön, sağ 45° ve sol 45° görüntülerinde ışık, kamera, yüz rengi ve JPEG kalitesi sabit tutuldu. Hedefte burun kökünden uca uzanan eksenin %20–75 aralığında ve orta hattın 4 mm yakınında kalan 16 köşe seçildi. Tablodaki tepe, bu köşelerin modelin kendi kök–uç çizgisine göre en yüksek öne çıkıklığıdır. Genel hata, burun maskesindeki eş köşelerin kanonik koordinatlardaki ortalama 3B uzaklığıdır. Ölçüler model ölçeğinde mm cinsindendir.

| Oturtma | Düz hedefte tepe | Özgün hedefte tepe | Düz hedefte genel hata | Özgün hedefte genel hata |
|---|---:|---:|---:|---:|
| Hedef geometri | 0,00 | 1,45 | — | — |
| Yüz noktaları ve yüz ovali | 1,77 | 1,82 | 6,54 | 6,54 |
| Silüetle ince ayar | 0,65 | 0,65 | 4,51 | 4,36 |
| Silüet ve çapraz burun kenarı eşleştirmesi | 0,80 | 0,79 | 4,04 | 3,86 |

Deney Apple Silicon CPU üzerinde, SAM kapalı ve ±90° profil olmadan yürütüldü. Silüetler MediaPipe segmentasyonundan geldi. Tek kafanın iki varyantı aynı kimliği, ışığı ve pozu koruyarak şekil farkını sınamaya yarar. Gerçek kişilerde görülme sıklığı ve belirli bir kullanıcı modelinin hata nedeni ayrıca ölçülmelidir.

## Koddaki olası nedenler

- **İlk oturtma.** FLAME 105 yüz noktasını kullanır. 13 burun noktası özel ağırlık alır ve bunlardan dördü sırt grubundadır. Üç görüntüye yakın izdüşümler veren farklı derinlikler mümkündür. Düz hedefte 1,77 mm çıkıntı bu ilk aşamada oluştu. [Yüz noktaları ve ağırlıklar](../backend/fit.py)
- **Çapraz açı.** Bazı satırlarda yüzün döndüğü yöndeki en dış ten sınırı burun üçgenine eşlenir. Yanak ve burun üst üste geldiğinde sınırın hangi yüzeye ait olduğu belirsizdir. Bu eşleştirme etkinleştiğinde ilgili sırt noktalarının ağırlığı 0,4'ten 0,15'e iner. Deneyde adım genel hatayı azalttı, düz hedefteki yapay tepeyi 0,15 mm artırdı. Bir gerçek fotoğrafta yanlış piksel seçildiğini doğrulamak için eşleşmeler görüntüye bindirilmelidir. [Çapraz burun eşleştirmesi](../backend/fit.py)
- **Profil ağırlığı.** İncelenen sürümün README'si 0,3 bildirirken çalışan kodda profil ağırlığı 0,9'dur. Kamera da tahmin edilir. Bu fark, profil içeren çalıştırmalarda ayrı denenmelidir. Üç fotoğraflı ölçüm profil kullanmaz. [README](../README.md) · [Profil oturtması](../backend/fit.py)
- **Delik ve kanat ayrıntıları.** Dış silüet, burun deliğinin iç kenarı ve kanat oluğu için sınırlı bilgi sağlar. Fotoğraftaki renk ayrıntıları UV dokusuna taşınır. Görüntüleyici bu dokunun parlaklık farklarından bir kabartma haritası üretir ve kameraya bağlı ışıklar uygular. Profilden dış çizgiyi bozan bir çıkıntı ile yüzeyde ışıkla beliren bir çizgiyi ayırt etmek için aynı GLB mat gri ve dokulu görünümde karşılaştırılmalıdır. [Doku üretimi](../backend/texture.py) · [Görüntüleyici](../frontend/src/viewer.js)

## UI'da arka kafa karşılaştırması

Önce ve Sonra aynı GLB geometrisinden başlar. Sonra görünümüne kullanıcının burun düzenlemeleri uygulanır. Arka kafa güncellemesini değerlendirmek için aynı fotoğraflardan eski ve yeni backend ile ayrı modeller üretilip aynı kameradan karşılaştırılmalıdır. Profilsiz üretimde arka derinlik, yüz genişliğine ölçeklenmiş şablonun altına düştüğünde tamamlanır. Özgün sentetik örneğin üretim kaydında arka düzeltme 0,00 mm oldu. [Arka hacim hesabı](../backend/head_contour.py) · [UI'da GLB yükleme](../frontend/src/viewer.js)

## Önerilen düzeltme sırası

1. Düz, hafif ve belirgin kemerli hedeflerde sırt yüksekliği, tepenin yeri ve kök–uç eğrisini ayrı izleyin. Genel konum hatasını da kaydedin.
2. Çapraz eşleşmenin buruna ait olduğunu sınayan bir görünürlük kontrolü deneyin. Sağ ve sol çapraz çeliştiğinde etkiyi azaltın. Aynı hedefleri yeniden ölçün.
3. Aynı girişlerle profil ağırlığını 0, 0,3 ve 0,9 için karşılaştırın. Her iki profil boyunca yerel hatayı ölçün. Tüm kenarın medyanı kısa bir tepeyi gizleyebilir.
4. Aynı kameralı fotoğraf bindirmesi ve mat gri önizleme ekleyerek doku, ışık ve geometri hatalarını ayırt edin.

## Yeniden çalıştırma

Projenin Python bağımlılıkları ile MediaPipe yüz noktası ve segmentasyon modelleri kurulduktan sonra depo kökünde çalıştırın.

```sh
python scripts/eval_nose_ridge.py
```

Betik sentetik fotoğrafları bellekte üretir. Her hedef ve aşama için sırt tepesini ve ortalama 3B burun hatasını yazdırır. Donanım ve bağımlılık sürümleri sayısal sonuçları etkileyebilir.

## İyileştirme ve Ablasyon Sonuçları

Ayrıntılı kök neden ablasyonu için [`scripts/ablate_nose.py`](../scripts/ablate_nose.py) betiği eklendi (2 sentetik kişi × 5 burun tipi: düz, özgün, kemerli, kalkık, geniş).

### Kök neden bulguları
1. **3 fotoğraflı (0° + ±45°) modda sırt bilgisi eksiktir:** Ön ve ±45° görüntülerinde mükemmel (yer gerçeği) yüz noktaları ve silüet verilse bile burun farkı aktarımı (`(fit_özgün - fit_düz)·(gt_özgün - gt_düz) / |gt_özgün - gt_düz|²`) yalnızca `0,09` düzeyinde kalmıştır. MediaPipe burun noktaları 45°'de ortalama `5,5–7,2 mm` hata yapmaktadır.
2. **90° profil fotoğrafı asıl geometriyi taşır, ancak eski eşik profilleri reddediyordu:** `PROFILE_ACCEPT = 0,06` eşiği sentetik profili bile reddedip sıfırlamaktaydı; ayrıca SAM kapalıyken tüm profiller atlanıyordu.
3. **Ara açılarda (30°–45°) iç burun-yanak sınırı:** Burun karşı yanağın önüne düşerken dış arka plan silüeti burnu yakalayamaz. Bu durumlar için [`backend/depth_cue.py`](../backend/depth_cue.py) içinde Apache-2.0 lisanslı `Depth Anything V2 Small` ile sıkı yüz kırpıntısı üzerinden iç burun kenarı yedeği (`_nose_overhang_corr` başarısız olduğunda) eklendi.

### Önce / Sonra karşılaştırması (5 varyant × 2 kişi)

| Yapılandırma | Hizalı 3B hata | Sırt tepesi: düz / özgün / kemerli / kalkık (hedef: 0 / 1,40 / 2,79 / −1,96 mm) | Aktarım (düz→özgün / düz→kemerli) | Kabul edilen profil |
|---|---:|---|---:|---|
| Eski 3 foto (0° + ±45°) | 2,75 mm | 0,82 / 0,81 / 0,74 / +1,15 | 0,00 / 0,05 | — |
| Yeni 3 foto (+45° derinlik yedeği) | **2,72 mm** | 0,48 / 0,45 / 0,45 / +0,80 | 0,06 / 0,11 | — |
| Eski 5 foto (+±90°) | 2,65 mm | 0,72 / 0,99 / 1,14 / −0,26 | 0,09 / 0,17 | `[]` (reddedildi) |
| **Yeni 5 foto (+±90° profil iyileştirmesi)** | 3,25 mm | **0,13 / 0,99 / 1,98 / −1,41** | **0,58 / 0,58** | `right90`, `left90` |

*Üç gerçek fotoğraflı doğrulama (SAM kapalı, CPU + Apple Silicon MPS):* toplam süre `12,46 sn` (`derinlik: 1,04 sn`); sağ çaprazda dış silüet burnu görmediği noktada derinlik kenarı otomatik devreye girerek `47` iç sırt noktası eşlemiştir.

### Düzeltme: profilde düzgünlük ve ağırlık

Gevşetilmiş profil Laplace'ı (6/60) ve `PROFILE_WEIGHT = 3,0` profil silüetine çok sıkı oturuyor ama gerçek 5'li fotoğraf setlerinde (kisi1–4) burun yüzeyini buruşturuyordu: sırtta yumrular, yamuk köprü, kolumella ve üst dudakta bozulma. Sentetik abartılı burun testinde (`scripts/nose_absurd.py`, profilli ortalama) de hata yükseliyordu. Düzgünlük baz değere (60/600), ağırlık 1,5'e alındı:

| Ayar | dev kemer | çok geniş | eğri | sarkık uç | kalkık uç | ort. |
|---|---:|---:|---:|---:|---:|---:|
| Önceki main (ağ. 0,9, eşik 0,08) | 2,34 | 4,79 | 3,92 | 3,75 | 1,75 | 3,31 |
| PR #11 (lap 6/60, ağ. 3,0) | 2,81 | 4,79 | 4,07 | 4,85 | 1,76 | 3,66 |
| **Şimdi (lap 60/600, ağ. 1,5)** | 2,33 | 4,81 | 4,10 | 3,67 | 1,57 | **3,30** |

Gevşek profil kabulü (0,14) korundu. Gerçek setlerde yüzey temiz kalırken profil burun silüeti hatası önceki main'e göre düşük ya da eşit (ör. kisi1 net: 0,63 → 0,28 mm).
