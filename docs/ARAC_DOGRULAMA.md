# Burun araçlarının birim doğrulaması

Soru: kaydırıcıda yazan mm / derece / % değeri modelde gerçekten o kadar mı uygulanıyor?

`scripts/check_tools_mm.py`, üretilmiş modelin `meta.json` dosyasındaki araç ağırlıklarını tarayıcının kullandığı formülle (`frontend/src/viewer.js` → `apply`) FLAME köşelerine uygular, her aracın en küçük ve en büyük değerinde ölçer:

- **Ölçülen:** öteleme araçlarında en ağırlıklı köşenin araç yönündeki hareketi; genişlik araçlarında sağ ve sol en ağırlıklı köşe arasındaki genişlik değişimi; kalkıklıkta en ağırlıklı köşenin pivot etrafındaki açısı; eğrilikte ölçülen sapmanın düzeltilen yüzdesi.
- **Korunan bölge:** göz küresi, göz kapağı (küreye 4 mm'den yakın köşeler) ve dudakların en büyük hareketi.
- **Geçiş eğimi:** komşu köşeler arasındaki hareket farkının kenar uzunluğuna oranı (en büyük). 1'in altı, basamak ya da yırtılma olmadan yumuşak geçiş demektir.
- **Simetri:** genişlik araçlarında sol ve sağ taraftaki toplam hareketin oranı (1 = tam simetrik).

## Sonuç (3 kişi, 12 araç, 68 ölçüm)

- Birim hatası en fazla **0,06 mm**. Genişlik araçlarında iki yanın en ağırlıklı köşesi tam 1 ağırlıkta olmadığından küçük bir pay kalıyor; öteleme ve döndürme araçlarında hata 0.
- Göz küresi, göz kapağı ve dudak: **0 mm**. Tek istisna kanat tabanı aracı: dudak köşesine en çok 0,07 mm.
- Geçiş eğimi en fazla 0,73 (kemer aracı −4 mm'de). Tüm araçlarda basamaksız geçiş.
- Genişlik araçlarında sol/sağ simetri 0,85–0,99. Fark, kişinin yüzündeki gerçek asimetriden geliyor; ağırlıklar her kişinin kendi burnuna uyarlanıyor.
- Burun kökü aracı göz çevresi maskesindeki 20 köşeyi hareket ettiriyor. Bunların hepsi orta hatta 9 mm'den yakın, yani gözler arasındaki kök bölgesi; göz kapakları hareket etmiyor.

Yeniden üretmek için: `python scripts/check_tools_mm.py runs/<id> [runs/<id> ...] --md çıktı.md`

## Tüm ölçümler

Modeller: `tool_n1`, `tool_n2` = 5 fotoğraflı geliştirme setleri; `tool_n3_3foto` = 3 fotoğraflı set.

| Model | Araç | Tür | Kaydırıcı | Ölçülen | Fark | Korunan bölge (mm) | Geçiş eğimi | Simetri |
|---|---|---|---:|---:|---:|---:|---:|---:|
| tool_n1 | Burun sırtı kemeri | translate | -4 mm | -4.00 mm | +0.000 | 0.000 | 0.73 |  |
| tool_n1 | Burun sırtı kemeri | translate | +2 mm | +2.00 mm | +0.000 | 0.000 | 0.36 |  |
| tool_n1 | Burun ucu çıkıklığı | translate | -5 mm | -5.00 mm | -0.000 | 0.000 | 0.47 |  |
| tool_n1 | Burun ucu çıkıklığı | translate | +4 mm | +4.00 mm | +0.000 | 0.000 | 0.38 |  |
| tool_n1 | Burun ucu kalkıklığı | rotate | -15 ° | -15.00 ° | -0.000 | 0.000 | 0.50 |  |
| tool_n1 | Burun ucu kalkıklığı | rotate | +20 ° | +20.00 ° | -0.000 | 0.000 | 0.66 |  |
| tool_n1 | Burun ucu genişliği | lateral | -3 mm | -2.98 mm | +0.024 | 0.000 | 0.38 | 0.93 |
| tool_n1 | Burun ucu genişliği | lateral | +2 mm | +1.98 mm | -0.016 | 0.000 | 0.25 | 0.93 |
| tool_n1 | Kanat tabanı genişliği | lateral | -4 mm | -4.00 mm | +0.004 | 0.034 | 0.16 | 0.98 |
| tool_n1 | Kanat tabanı genişliği | lateral | +2 mm | +2.00 mm | -0.002 | 0.017 | 0.08 | 0.98 |
| tool_n1 | Burun sırtı genişliği | lateral | -3 mm | -2.98 mm | +0.017 | 0.000 | 0.37 | 0.92 |
| tool_n1 | Burun sırtı genişliği | lateral | +2 mm | +1.99 mm | -0.011 | 0.000 | 0.25 | 0.92 |
| tool_n1 | Burun kökü | translate | -3 mm | -3.00 mm | -0.000 | 0.000 | 0.36 |  |
| tool_n1 | Burun kökü | translate | +3 mm | +3.00 mm | +0.000 | 0.000 | 0.36 |  |
| tool_n1 | Burun uzunluğu | translate | -5 mm | -5.00 mm | +0.000 | 0.000 | 0.53 |  |
| tool_n1 | Burun uzunluğu | translate | +5 mm | +5.00 mm | -0.000 | 0.000 | 0.53 |  |
| tool_n1 | Delikler arası köprü | translate | -3 mm | -3.00 mm | +0.000 | 0.000 | 0.49 |  |
| tool_n1 | Delikler arası köprü | translate | +3 mm | +3.00 mm | -0.000 | 0.000 | 0.49 |  |
| tool_n1 | Kanat açıklığı | lateral | -2 mm | -1.99 mm | +0.009 | 0.000 | 0.17 | 0.97 |
| tool_n1 | Kanat açıklığı | lateral | +2 mm | +1.99 mm | -0.009 | 0.000 | 0.17 | 0.97 |
| tool_n1 | Eğrilik düzeltme | translate | +100 % | +100.00 % | -0.000 | 0.000 | 0.18 |  |
| tool_n1 | Uç üstü çukurluğu | translate | -2 mm | -2.00 mm | -0.000 | 0.000 | 0.23 |  |
| tool_n1 | Uç üstü çukurluğu | translate | +2 mm | +2.00 mm | +0.000 | 0.000 | 0.23 |  |
| tool_n2 | Burun sırtı kemeri | translate | -4 mm | -4.00 mm | +0.000 | 0.000 | 0.70 |  |
| tool_n2 | Burun sırtı kemeri | translate | +2 mm | +2.00 mm | +0.000 | 0.000 | 0.35 |  |
| tool_n2 | Burun ucu çıkıklığı | translate | -5 mm | -5.00 mm | -0.000 | 0.000 | 0.45 |  |
| tool_n2 | Burun ucu çıkıklığı | translate | +4 mm | +4.00 mm | +0.000 | 0.000 | 0.36 |  |
| tool_n2 | Burun ucu kalkıklığı | rotate | -15 ° | -15.00 ° | +0.000 | 0.000 | 0.47 |  |
| tool_n2 | Burun ucu kalkıklığı | rotate | +20 ° | +20.00 ° | -0.000 | 0.000 | 0.62 |  |
| tool_n2 | Burun ucu genişliği | lateral | -3 mm | -2.97 mm | +0.030 | 0.000 | 0.35 | 0.89 |
| tool_n2 | Burun ucu genişliği | lateral | +2 mm | +1.98 mm | -0.020 | 0.000 | 0.23 | 0.89 |
| tool_n2 | Kanat tabanı genişliği | lateral | -4 mm | -4.00 mm | +0.001 | 0.068 | 0.15 | 0.99 |
| tool_n2 | Kanat tabanı genişliği | lateral | +2 mm | +2.00 mm | -0.001 | 0.034 | 0.08 | 0.99 |
| tool_n2 | Burun sırtı genişliği | lateral | -3 mm | -2.94 mm | +0.060 | 0.000 | 0.37 | 0.85 |
| tool_n2 | Burun sırtı genişliği | lateral | +2 mm | +1.96 mm | -0.040 | 0.000 | 0.24 | 0.85 |
| tool_n2 | Burun kökü | translate | -3 mm | -3.00 mm | -0.000 | 0.000 | 0.37 |  |
| tool_n2 | Burun kökü | translate | +3 mm | +3.00 mm | +0.000 | 0.000 | 0.37 |  |
| tool_n2 | Burun uzunluğu | translate | -5 mm | -5.00 mm | -0.000 | 0.000 | 0.47 |  |
| tool_n2 | Burun uzunluğu | translate | +5 mm | +5.00 mm | +0.000 | 0.000 | 0.47 |  |
| tool_n2 | Delikler arası köprü | translate | -3 mm | -3.00 mm | +0.000 | 0.000 | 0.52 |  |
| tool_n2 | Delikler arası köprü | translate | +3 mm | +3.00 mm | -0.000 | 0.000 | 0.52 |  |
| tool_n2 | Kanat açıklığı | lateral | -2 mm | -1.99 mm | +0.005 | 0.000 | 0.21 | 0.99 |
| tool_n2 | Kanat açıklığı | lateral | +2 mm | +1.99 mm | -0.006 | 0.000 | 0.21 | 0.99 |
| tool_n2 | Uç üstü çukurluğu | translate | -2 mm | -2.00 mm | -0.000 | 0.000 | 0.25 |  |
| tool_n2 | Uç üstü çukurluğu | translate | +2 mm | +2.00 mm | +0.000 | 0.000 | 0.25 |  |
| tool_n3_3foto | Burun sırtı kemeri | translate | -4 mm | -4.00 mm | -0.000 | 0.000 | 0.72 |  |
| tool_n3_3foto | Burun sırtı kemeri | translate | +2 mm | +2.00 mm | +0.000 | 0.000 | 0.36 |  |
| tool_n3_3foto | Burun ucu çıkıklığı | translate | -5 mm | -5.00 mm | -0.000 | 0.000 | 0.40 |  |
| tool_n3_3foto | Burun ucu çıkıklığı | translate | +4 mm | +4.00 mm | +0.000 | 0.000 | 0.32 |  |
| tool_n3_3foto | Burun ucu kalkıklığı | rotate | -15 ° | -15.00 ° | +0.000 | 0.000 | 0.49 |  |
| tool_n3_3foto | Burun ucu kalkıklığı | rotate | +20 ° | +20.00 ° | +0.000 | 0.000 | 0.65 |  |
| tool_n3_3foto | Burun ucu genişliği | lateral | -3 mm | -2.98 mm | +0.021 | 0.000 | 0.37 | 0.95 |
| tool_n3_3foto | Burun ucu genişliği | lateral | +2 mm | +1.99 mm | -0.014 | 0.000 | 0.25 | 0.95 |
| tool_n3_3foto | Kanat tabanı genişliği | lateral | -4 mm | -4.00 mm | +0.004 | 0.054 | 0.16 | 0.98 |
| tool_n3_3foto | Kanat tabanı genişliği | lateral | +2 mm | +2.00 mm | -0.002 | 0.027 | 0.08 | 0.98 |
| tool_n3_3foto | Burun sırtı genişliği | lateral | -3 mm | -2.99 mm | +0.006 | 0.000 | 0.39 | 0.92 |
| tool_n3_3foto | Burun sırtı genişliği | lateral | +2 mm | +2.00 mm | -0.004 | 0.000 | 0.26 | 0.92 |
| tool_n3_3foto | Burun kökü | translate | -3 mm | -3.00 mm | -0.000 | 0.000 | 0.33 |  |
| tool_n3_3foto | Burun kökü | translate | +3 mm | +3.00 mm | +0.000 | 0.000 | 0.33 |  |
| tool_n3_3foto | Burun uzunluğu | translate | -5 mm | -5.00 mm | +0.000 | 0.000 | 0.44 |  |
| tool_n3_3foto | Burun uzunluğu | translate | +5 mm | +5.00 mm | -0.000 | 0.000 | 0.44 |  |
| tool_n3_3foto | Delikler arası köprü | translate | -3 mm | -3.00 mm | +0.000 | 0.000 | 0.50 |  |
| tool_n3_3foto | Delikler arası köprü | translate | +3 mm | +3.00 mm | -0.000 | 0.000 | 0.50 |  |
| tool_n3_3foto | Kanat açıklığı | lateral | -2 mm | -1.99 mm | +0.010 | 0.000 | 0.16 | 0.96 |
| tool_n3_3foto | Kanat açıklığı | lateral | +2 mm | +1.99 mm | -0.010 | 0.000 | 0.16 | 0.96 |
| tool_n3_3foto | Eğrilik düzeltme | translate | +100 % | +100.00 % | +0.000 | 0.000 | 0.30 |  |
| tool_n3_3foto | Uç üstü çukurluğu | translate | -2 mm | -2.00 mm | -0.000 | 0.000 | 0.22 |  |
| tool_n3_3foto | Uç üstü çukurluğu | translate | +2 mm | +2.00 mm | +0.000 | 0.000 | 0.22 |  |

En büyük birim hatası: 0.0600 (68 ölçüm).
