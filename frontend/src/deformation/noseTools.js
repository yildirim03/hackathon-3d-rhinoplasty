// Sahibi: feature/deformation (K3)
// Kural: her değişimde ORİJİNAL pozisyonlardan yeniden hesapla, sonra normalleri güncelle.
// Her araç = birim yer değiştirme alanı (en büyük yer değiştirme 1 mm olacak şekilde normalize) × slider değeri.
//
// TODO(K3):
//  - shared/nose_regions.json (FLAME topolojisinde bölge indeksleri + ağırlıklar) üret ve kullan
//  - 12 aracın alanlarını şablonda bir kez hesapla (Gauss/RBF düşüş, simetrik)
//  - tip_rotation_deg: uç bölgesini burun tabanı ekseni etrafında döndür
//  - ölçüm çizgileri (measurements.js) ve fark haritası (diffMap.js)
//
// Şu an: FLAME bölgeleri gelene kadar en öndeki vertex'i (burun ucu) bulan basit bir yer tutucu.
// Sadece slider -> geometri hattının uçtan uca çalıştığını göstermek içindir.
import * as THREE from 'three';

const MM = 0.001; // GLB metre

export function createDeformer(mesh) {
  const geo = mesh.geometry;
  const pos = geo.attributes.position;
  const base = Float32Array.from(pos.array);

  // burun ucu = en büyük z
  let tip = 0;
  for (let i = 0; i < pos.count; i++) if (base[i * 3 + 2] > base[tip * 3 + 2]) tip = i;
  const T = new THREE.Vector3().fromArray(base, tip * 3);

  // yer tutucu alanlar: uç etrafında Gauss ağırlık
  const w = new Float32Array(pos.count);
  const sigma = 0.012;
  for (let i = 0; i < pos.count; i++) {
    const dx = base[i * 3] - T.x, dy = base[i * 3 + 1] - T.y, dz = base[i * 3 + 2] - T.z;
    w[i] = base[i * 3 + 2] > 0 ? Math.exp(-(dx * dx + dy * dy + dz * dz) / (2 * sigma * sigma)) : 0;
  }

  function apply(values) {
    const a = pos.array;
    a.set(base);
    const proj = (values.tip_projection_mm || 0) * MM;
    const hump = (values.dorsal_hump_mm || 0) * MM;
    const width = (values.tip_width_mm || 0) * MM;
    for (let i = 0; i < pos.count; i++) {
      if (!w[i]) continue;
      const x = base[i * 3], y = base[i * 3 + 1];
      a[i * 3 + 2] += w[i] * proj;
      // kemer: ucun üstündeki sırt bölgesi (yer tutucu)
      const up = Math.max(0, Math.min(1, (y - T.y) / 0.03));
      a[i * 3 + 2] += Math.exp(-((x / 0.01) ** 2)) * up * (1 - up) * 4 * hump * (base[i * 3 + 2] > 0 ? 1 : 0);
      a[i * 3] += Math.sign(x) * w[i] * width * 0.5;
    }
    pos.needsUpdate = true;
    geo.computeVertexNormals();
  }

  return { apply };
}
