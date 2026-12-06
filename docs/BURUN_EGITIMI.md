# Buruna özel geometri düzeltmesi

Bu deneyde 55.827 parametreli bir ağ, mevcut 3B oturtmanın ardından burun sırtı, uç ve iki kanat için yedi yerel katsayı tahmin eder. Girdiler, burnun fotoğraf kırpımları ile mevcut modelin aynı kameralara yansıtılan yüzey normalleridir. Eksik profil görünümleri için ağın girdisi maskelenir. Düzeltme burun çevresinde sönümlenir ve köşe başına en fazla 5 mm hareket eder. Önceden kabul edilen bir yan profilin uyumu 0,25 mm'den fazla bozulursa düzeltme atlanır.

## Yerelde eğitme ve çalıştırma

Repo bağımlılıkları ve mevcut FLAME modeliyle sentetik eğitim yapılabilir. Betik 112 eğitim, 12 doğrulama ve 20 test kimliği üretir. Kimlikler ayrıdır ve her birine beş farklı burun varyasyonu örneklenir. Her örnekte kamera ve ışık değişir. Herhangi bir fotoğraftan elde edilmiş kişisel veri kullanılmaz.

```sh
python scripts/train_nose_residual.py --out assets/models/nose-local.pt
python scripts/run_dir.py /foto/klasoru nose-deneme --nose-checkpoint assets/models/nose-local.pt --debug
python scripts/eval_trained_nose.py assets/models/nose-local.pt --out runs/nose-ab
```

Apple Silicon için eğitimde `--device mps`, CUDA için `--device cuda` kullanılabilir. Ağırlıklar yanında doğrulama ve test ölçümleri içeren JSON yazılır. `run_dir.py` çıktısındaki `model.glb` dokulu, düzenlenebilir modeldir. `meta.json` içindeki `nose_refinement` düzeltmenin uygulanıp uygulanmadığını ve atlanmasına yol açan profil karelerini gösterir. Model deneyseldir ve açıkça bir ağırlık dosyası verilerek etkinleştirilir.

`eval_trained_nose.py` farklı dört kimliğin bilinen geometrilerini üç ve beş açıdan JPEG'e çevirir. Doğrudan fotoğraftan GLB üretir. Mevcut oturtmanın ve eğitimli adayın çıktısını, burun bölgesi dışındaki yüz köşeleriyle katı hizalamadan sonra 3B hedefle karşılaştırır.

## Eşleşmiş taramalarla devam etme

[FaceScape](https://nju-3dv.github.io/projects/FaceScape/#data-access) çok açılı fotoğraf, kamera parametresi ve 3B yüz verisi sunar. Erişim için sağlayıcının lisans başvurusu gerekir. Kullanım koşulları ticari olmayan araştırma içindir. Bu aşamada gerçek fotoğraf ve tarama çiftiyle eğitim yapılmadı.

İzinli veride önce taramayı, burun çevresindeki ayrıntıyı koruyarak FLAME topolojisine kaydedin. Fotoğraflardan mevcut backend ile çıkan ilk modeli ve taramadan gelen hedefi aynı koordinat sistemine alın. Eğitime verilen her kayıt aynı kişiye ait bu iki model ile fotoğrafların kamera bilgilerini içerir. Kimliğe göre ayrılmış `train`, `val` ve `test` kayıtları gerekir.

Manifest bir JSON dizisidir. Her öğede `subject`, `split`, `base`, `target` ve `views` alanları bulunur. `base` ve `target` metre biriminde `(5023, 3)` boyutlu NumPy dosyalarıdır. `views` içinde `front`, `right45`, `left45` ve varsa `right90`, `left90` yer alır. Her görünümde manifest klasörüne göre `image` yolu ve backend `meta.json` biçiminde `camera` nesnesi bulunur (`R`, `t`, `f`, `cx`, `cy`, `W`, `H`). Fotoğraflar bu kameranın piksel koordinatlarıyla uyumlu olmalıdır.

```sh
python scripts/train_nose_residual.py --manifest data/registered-noses.json \
  --resume assets/models/nose-local.pt --out assets/models/nose-scans.pt
```

Eğitimde kullanılan sentetik temel geometri FLAME 2023 Open'dan gelir. [FLAME atfı ve lisansı](../assets/flame/LICENSE.md)
