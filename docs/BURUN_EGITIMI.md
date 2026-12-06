# Üç aşamalı burun rekonstrüksiyonu

1. **Kafa oturtması.** Mevcut fotoğraf akışı FLAME geometrisini ve her fotoğrafın kamerasını oluşturur.
2. **Öğrenilmiş burun düzeltmesi.** Varsayılan `assets/learned_nose/nose-v3.pt` (`NoseRegressorV3`, 304.591 parametre), girdi fotoğraflarının `96×96` boyutlu 9 kanallı burun kırpımlarından (parlaklık, yatay/dikey gradyan, kamera uzayı yüzey normalleri, geçerlilik/burun görünürlüğü ve kanonik `(u, v)` koordinatları) sırtın dört bölgesi, eksen uzunluğu, uç konumları (`z/y/x`), kolumella, sağ/sol kanat ve oluklar ile görünür delik kenarı için toplam 15 yerel anatomik katsayı çıkarır. Düzeltme burun maskesi içinde sönümlenir ve köşe başına en fazla 6 mm ile sınırlıdır. Geriye dönük uyumluluk için `assets/learned_nose/nose-v2.pt` (55.827 parametre, 7 katsayı, maks 5 mm) desteklenmeye devam eder.
3. **Fotoğrafla doğrulama.** Sabit kameralarda sagital (orta hat sırt/uç/uzunluk) ve koronal (sağ/sol kanat ve oluk) düzeltme bileşenleri ayrı katmanlarda %25, %50, %75 ve %100 oranlarında denenir. Görünür burun kenarını ve profilleri bozmayan, üçgen normallerini ters çevirmeyen aday seçilir; yeterli kanıt yoksa ya da aday iyileştirmiyorsa FLAME çıktısı korunur.

Paketlenen ağırlık `assets/learned_nose/nose-v3.pt` bulunduğunda bu aşamalar normal uygulama yüklemesinde çalışır. Üç veya beş fotoğrafla kullanılabilir. `meta.json` içindeki `nose_refinement`, seçilen kuvveti (`fraction`, `sagittal_fraction`, `alar_fraction`), gözlenen kenar hatasını ve karar nedenini kaydeder. Ölçü değerleri model ölçeğindedir.

## Eğitimi yeniden üretme

Aşağıdaki eğitim ve uyarlama GPU'da çalışabilir. Apple Silicon için `--device mps`, NVIDIA için `--device cuda`, diğer ortamlar için `--device cpu` kullanın. Fotoğraf hazırlama ve 3B oturtma adımları ayrıca CPU kullanır.

```sh
python scripts/train_nose_residual.py --identities 320 --variants 6 --epochs 40 --out runs/nose-v2/pretrained.pt
python scripts/build_nose_fit_pairs.py --out runs/nose-fit-pairs
python scripts/train_nose_residual.py --manifest runs/nose-fit-pairs/manifest.json \
  --resume runs/nose-v2/pretrained.pt --epochs 28 --lr 0.00035 --out runs/nose-v2/fitted.pt
python scripts/eval_nose_fit_pairs.py runs/nose-fit-pairs/manifest.json \
  runs/nose-v2/pretrained.pt runs/nose-v2/fitted.pt --split val --out runs/nose-v2/validation.json
python scripts/eval_trained_nose.py assets/learned_nose/nose-v2.pt --out runs/nose-v2-ab --no-sam
```

Yayınlanan ön eğitim, PR #12'nin sentetik ağırlıklarından başlatıldı. Aynı başlangıç dosyası eldeyse ilk komuta `--resume DOSYA` eklenebilir. Sentetik veri üretiminde 320 eğitim, 12 doğrulama ve 20 test kimliği birbirinden ayrılır. Uyarlama verileri üretim oturtmasından gelen geometrileri ve bilinen hedefleri eşler. Doğrulama ağırlık seçiminde kullanılır. Test kimlikleri eğitimden ve ağırlık seçiminden ayrı tutulur.

Mevcut uygulama ile bir fotoğraf setini karşılaştırmak için:

```sh
python scripts/run_dir.py /foto/klasoru nose-v3 --debug
python scripts/run_dir.py /foto/klasoru nose-v2 --nose-checkpoint assets/learned_nose/nose-v2.pt --debug
python scripts/run_dir.py /foto/klasoru nose-baseline --no-learned-nose --debug
```

Başka bir ağırlık denemek için `--nose-checkpoint DOSYA` kullanılabilir (ör. önceki sürüm `assets/learned_nose/nose-v2.pt`). Ölçüm ve komut bilgileri için [v3 ağırlık kaydına](../assets/learned_nose/nose-v3.json) ve [v2 ağırlık kaydına](../assets/learned_nose/nose-v2.json) bakın.

## Gerçek tarama verisi

Sentetik deneyler görünür dış şekli ve yerel yüzey hatasını ölçer. Deliğin görünmeyen içi ve gerçek fotoğraflarda milimetrik benzerlik için eşleşmiş tarama gerekir. [FaceScape](https://nju-3dv.github.io/projects/FaceScape/#data-access), çok açılı fotoğraf, kamera parametresi ve 3B tarama sunar. Erişim için sağlayıcının lisans başvurusu gerekir.

İzinli veride taramayı, burun çevresindeki ayrıntıyı koruyarak FLAME topolojisine kaydedin. Fotoğraflardan mevcut backend ile çıkan ilk modeli ve taramadan gelen hedefi aynı koordinat sistemine alın. Manifest bir JSON dizisidir. Her öğede `subject`, `split`, `base`, `target` ve `views` alanları bulunur. `split` değerleri `train`, `val` ve `test` olarak kimliğe göre ayrılır. `base` ve `target`, metre cinsinden `(5023, 3)` NumPy dosyalarıdır. `views` içinde her görünüm için `image` yolu ve backend `meta.json` biçiminde `camera` nesnesi bulunur. Fotoğraf çözünürlüğü kamera parametreleriyle aynı olmalıdır.

Temel sentetik geometri FLAME 2023 Open'dan gelir. [FLAME atfı ve lisansı](../assets/flame/LICENSE.md)
