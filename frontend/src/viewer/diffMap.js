// F16: Öncesi ile sonrası arasındaki mm farkını hesaplar ve vertex renkleriyle görselleştirir.
import * as THREE from 'three';

export function detectUnitToMm(positions) {
  let minY = Infinity;
  let maxY = -Infinity;
  for (let i = 1; i < positions.length; i += 3) {
    if (positions[i] < minY) minY = positions[i];
    if (positions[i] > maxY) maxY = positions[i];
  }
  const h = maxY - minY;
  if (h < 1.0) return 1000.0; // metre
  if (h < 10.0) return 100.0; // desimetre
  return 1.0; // mm
}

export function applyDiffMapOverlay(beforeMesh, afterMesh, enabled) {
  if (!beforeMesh || !afterMesh) return { maxAbsMm: 0, changedVertices: 0 };

  const basePos = beforeMesh.geometry.attributes.position.array;
  const baseNorm = beforeMesh.geometry.attributes.normal?.array;
  const afterGeo = afterMesh.geometry;
  const afterPos = afterGeo.attributes.position.array;
  const count = Math.min(basePos.length, afterPos.length) / 3;
  const unitToMm = detectUnitToMm(basePos);

  let colorAttr = afterGeo.getAttribute('color');
  if (!colorAttr) {
    colorAttr = new THREE.BufferAttribute(new Float32Array(count * 3), 3);
    afterGeo.setAttribute('color', colorAttr);
  }
  const colors = colorAttr.array;

  let maxAbsMm = 0;
  let changedVertices = 0;
  const rangeMm = 4.0;

  for (let i = 0; i < count; i++) {
    const ix = i * 3;
    const dx = afterPos[ix] - basePos[ix];
    const dy = afterPos[ix + 1] - basePos[ix + 1];
    const dz = afterPos[ix + 2] - basePos[ix + 2];
    const distMm = Math.hypot(dx, dy, dz) * unitToMm;

    if (distMm > 0.04) changedVertices++;
    if (distMm > maxAbsMm) maxAbsMm = distMm;

    if (!enabled) {
      colors[ix] = 1;
      colors[ix + 1] = 1;
      colors[ix + 2] = 1;
      continue;
    }

    let signedMm = distMm;
    if (baseNorm) {
      const dot = dx * baseNorm[ix] + dy * baseNorm[ix + 1] + dz * baseNorm[ix + 2];
      signedMm = dot >= 0 ? distMm : -distMm;
    }

    if (distMm < 0.03) {
      colors[ix] = 0.88;
      colors[ix + 1] = 0.9;
      colors[ix + 2] = 0.93;
    } else if (signedMm >= 0) {
      const t = Math.min(1, signedMm / rangeMm);
      colors[ix] = 1.0;
      colors[ix + 1] = 0.88 - 0.68 * t;
      colors[ix + 2] = 0.85 - 0.72 * t;
    } else {
      const t = Math.min(1, Math.abs(signedMm) / rangeMm);
      colors[ix] = 0.88 - 0.75 * t;
      colors[ix + 1] = 0.9 - 0.38 * t;
      colors[ix + 2] = 1.0;
    }
  }

  colorAttr.needsUpdate = true;
  if (afterMesh.material && afterMesh.material.vertexColors !== enabled) {
    afterMesh.material.vertexColors = enabled;
    afterMesh.material.needsUpdate = true;
  }

  return {
    maxAbsMm: Number(maxAbsMm.toFixed(2)),
    changedVertices,
  };
}
