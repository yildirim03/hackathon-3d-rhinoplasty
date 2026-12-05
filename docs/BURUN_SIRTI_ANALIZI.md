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
