# Burun detayında sınır ağda mı, veride mi? (6 Aralık deneyi)

Soru: Fotoğraftaki kanat oluğu, keskin uç gibi detayların modelde yumuşak kalmasının sebebi FLAME ağının kaba
olması mı (burunda 379 köşe, köşeler arası medyan 3.1 mm), yoksa akışın bu detayı fotoğraflardan çıkaramaması mı?

## Deney 1: Ağ kapasitesi (`scripts/mesh_capacity.py`)

Gerçek bir kişinin (kisi5) oturtulmuş kafasında burun 16 kat sıklaştırıldı ve üzerine bilinen genişlikte 1.5 mm
derin detay oyuldu. FLAME köşeleri fotoğrafsız, doğrudan bu 3D hedefe oturtuldu (düzgünleştirme yok; "dik" satırında
köşeler yalnız yüzeye dik hareket eder, yana kayarak oluğa toplanamaz). Değer: detay bölgesinde kalan medyan uzaklık.

| Detay | FLAME (dik) | 4 kat alt bölünmüş FLAME |
|---|---:|---:|
| Kanat oluğu 1.5 mm genişlik | 1.35 → 0.25 mm (%81) | 0.14 mm (%90) |
| Kanat oluğu 3 mm | 1.15 → 0.09 mm (%92) | 0.07 mm (%94) |
| Kanat oluğu 5 mm | 1.21 → 0.08 mm (%93) | 0.04 mm (%96) |
| Kanat oluğu 8 mm | 1.12 → 0.06 mm (%94) | 0.03 mm (%97) |
| Keskin uç 3 mm | 1.02 → 0.19 mm (%81) | 0.14 mm (%86) |
| Keskin uç 6 mm | 1.02 → 0.11 mm (%89) | 0.05 mm (%95) |

Sonuç: FLAME'in burun ağı 3 mm ve daha geniş detayların %90'ından fazlasını 0.1 mm hatayla taşır. Alt bölme
yalnızca 0.05–0.1 mm kazandırır. Ağ çözünürlüğü sınır değil.

## Deney 2: Akış bu detayı fotoğraflardan çıkarabiliyor mu? (`scripts/data_vs_mesh.py`, `data_vs_mesh_eval.py`)

Aynı sıklaştırılmış kafa, detaylı ve detaysız olarak 5 açıdan (0°, ±40°, ±90°) sentetik fotoğraf olarak çizildi.
Tam akış çalıştırıldı (MediaPipe, SAM, Pixel3DMM, profil hizalama, oturtma); 5 görünümün hepsi kullanıldı.
Sonuçlar gerçek kafaya ölçekli olarak hizalandı. Detaysız çalıştırmada burun hatası medyan 0.76 mm.

| Detay | Ağ kapasitesi | Akışın yakaladığı |
|---|---:|---:|
| Kanat oluğu 5 mm, 2 mm derin (yalnız iç yüzeyde) | %93 | %23 |
| Uç çıkıntısı 6 mm, 2 mm | %89 | %15 |
| Sarkık uç, 3 mm aşağı | %92 | yakalanmadı (%-22) |

Sonuç: Ağ bu detayların %90'ını taşıyabiliyor, akış ise %15–23'ünü buluyor. Sınır ağda değil, veri ve oturtma
tarafında: silüet burnun iç yüzeyini görmez, Pixel3DMM normallerinin ağırlığı düşük, düzgünleştirme küçük detayı bastırır.

Çekince: sentetik fotoğraflar dokusuz ve tek ışıklı. Gerçek fotoğrafta Pixel3DMM'in daha çok ipucu bulması beklenir,
bu yüzden akış sütunu gerçek fotoğraflar için alt sınır sayılmalı. Gerçek kisi5 profillerinde silüet farkı
0.44–0.49 mm.

Doğru yön: ağı sıklaştırmak değil, iç yüzeyi gören sinyali güçlendirmek. Seçenekler: Pixel3DMM normal ağırlığı,
normallerin profil fotoğraflarında da kullanılması, gölgelendirme kaybı. Her değişiklik bu iki betikle ve kisi1–4
üzerinde ölçülmeli.

## Deney 3: Daha doğal fotoğraf ve daha yüksek Pixel3DMM ağırlığı yardımcı olur mu?

Sentetik fotoğraflar kişinin gerçek cilt dokusuyla ve gündelik ışıkla (geniş ortam ışığı, odaya sabit pencere
ışığı, dolgu ışığı, gri duvar, sensör gürültüsü) yeniden çizildi (`data_vs_mesh.py --texture --soft`).
Akışın yakaladığı oran:

| Ayar | Kanat oluğu | Uç çıkıntısı | Sarkık uç | Detaysız burun hatası |
|---|---:|---:|---:|---:|
| Gri, tek ışık (Deney 2) | %23 | %15 | %-22 | 0.76 mm |
| Dokulu, gündelik ışık, P3D_NORMAL_W 0.15 | %1 | %16 | %6 | 1.05 mm |
| Dokulu, gündelik ışık, P3D_NORMAL_W 0.6 | %0 | %18 | %8 | 0.89 mm |
| Dokulu, gündelik ışık, P3D_NORMAL_W 1.5 | %3 | %15 | %6 | 1.11 mm |

Ne doğal fotoğraf ne de normal ağırlığı akışın iç detayı yakalamasını belirgin artırmıyor.

## Deney 4: Pixel3DMM oluğu görüyor mu? (`scripts/p3dmm_sees_detail.py`)

Aynı dokulu kafanın oluklu ve oluksuz çiziminde, oluk bölgesindeki piksellerde (medyan) ölçüldü:

| Oluk | Açı | Gerçek normal değişimi | Pixel3DMM'in gördüğü değişim | Pixel3DMM'in kendi hatası |
|---|---:|---:|---:|---:|
| 2 mm derin | 0° | 24.1° | 9.0° | 9.7° |
| 2 mm derin | 40° | 21.1° | 4.9° | 7.5° |
| 2 mm derin | 70° | 22.8° | 6.6° | 8.3° |
| 4 mm derin | 0° | 41.1° | 14.4° | 9.6° |
| 4 mm derin | 40° | 34.5° | 12.7° | 7.3° |

Tam profilde (90°) MediaPipe yüz noktalarını bulamadığı için Pixel3DMM kırpması da yapılamıyor.

Sonuç: Pixel3DMM, gerçek normal değişiminin yalnızca %25–37'sini görüyor ve bu değişim kendi hatasıyla aynı
büyüklükte (sinyal ≈ gürültü). Ağırlığı artırmak sinyalle birlikte gürültüyü de büyütür. Normalleri profilde de
kullanmak sonucu değiştirmez: 70°'de aynı tablo var, 90°'de ise çalıştırılamıyor. Bu yüzden kodda değişiklik
yapılmadı (P3D_NORMAL_W = 0.15 kaldı).

Burun iç detayının asıl sınırı, kullandığımız hazır ağın (Pixel3DMM) çözünürlüğü ve doğruluğu. Aşmak için gereken
şeyler bu yarışmanın süresini aşar: daha ince normal tahmini yapan bir ağ ya da gölgelendirmeden şekil çıkaran
(fotometrik) bir oturtma.
