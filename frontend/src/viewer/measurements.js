// F15: Canlı klinik burun ölçüm çizgileri (alın-burun, burun-dudak açısı, çıkıklık, uzunluk, kanat tabanı)
import * as THREE from 'three';
import { detectUnitToMm } from './diffMap.js';

function closestVertexIndex(positions, target) {
  let bestIdx = 0;
  let bestD2 = Infinity;
  for (let i = 0; i < positions.length; i += 3) {
    const dx = positions[i] - target.x;
    const dy = positions[i + 1] - target.y;
    const dz = positions[i + 2] - target.z;
    const d2 = dx * dx + dy * dy + dz * dz;
    if (d2 < bestD2) {
      bestD2 = d2;
      bestIdx = i / 3;
    }
  }
  return bestIdx;
}

export function buildAnchorIndices(positions, landmarks) {
  const unitToMm = detectUnitToMm(positions);
  const mm = 1.0 / unitToMm;

  if (landmarks?.points) {
    const p = landmarks.points;
    const toVec = (a) => new THREE.Vector3(a[0], a[1], a[2]);
    const pick = (key, fallback) => closestVertexIndex(positions, p[key] ? toVec(p[key]) : fallback);
    const tipFallback = new THREE.Vector3(0, 0, 0.1 * unitToMm);
    return {
      unitToMm,
      idx: {
        glabella: pick('glabella', tipFallback),
        nasion: pick('nasion', tipFallback),
        rhinion: pick('rhinion', tipFallback),
        pronasale: pick('pronasale', tipFallback),
        columella: pick('columella', tipFallback),
        subnasale: pick('subnasale', tipFallback),
        labialeSuperius: pick('labiale_superius', tipFallback),
        alarLeft: pick('alar_left', tipFallback),
        alarRight: pick('alar_right', tipFallback),
      },
    };
  }

  // landmarks.json yoksa en öndeki burun ucu vertex'inden anatomik kilit noktaları kestir
  let tipIdx = 0;
  let maxZ = -Infinity;
  for (let i = 0; i < positions.length; i += 3) {
    if (positions[i + 2] > maxZ && Math.abs(positions[i]) < 25 * mm) {
      maxZ = positions[i + 2];
      tipIdx = i / 3;
    }
  }
  const tip = new THREE.Vector3(positions[tipIdx * 3], positions[tipIdx * 3 + 1], positions[tipIdx * 3 + 2]);
  return {
    unitToMm,
    idx: {
      glabella: closestVertexIndex(positions, new THREE.Vector3(tip.x, tip.y + 44 * mm, tip.z - 25 * mm)),
      nasion: closestVertexIndex(positions, new THREE.Vector3(tip.x, tip.y + 30 * mm, tip.z - 28 * mm)),
      rhinion: closestVertexIndex(positions, new THREE.Vector3(tip.x, tip.y + 16 * mm, tip.z - 13 * mm)),
      pronasale: tipIdx,
      columella: closestVertexIndex(positions, new THREE.Vector3(tip.x, tip.y - 9 * mm, tip.z - 12 * mm)),
      subnasale: closestVertexIndex(positions, new THREE.Vector3(tip.x, tip.y - 16 * mm, tip.z - 22 * mm)),
      labialeSuperius: closestVertexIndex(positions, new THREE.Vector3(tip.x, tip.y - 29 * mm, tip.z - 20 * mm)),
      alarLeft: closestVertexIndex(positions, new THREE.Vector3(tip.x + 15 * mm, tip.y - 7 * mm, tip.z - 17 * mm)),
      alarRight: closestVertexIndex(positions, new THREE.Vector3(tip.x - 15 * mm, tip.y - 7 * mm, tip.z - 17 * mm)),
    },
  };
}

function readVec(positions, i) {
  return new THREE.Vector3(positions[i * 3], positions[i * 3 + 1], positions[i * 3 + 2]);
}

function angleDegYZ(a, v, b) {
  const v1 = new THREE.Vector3(0, a.y - v.y, a.z - v.z).normalize();
  const v2 = new THREE.Vector3(0, b.y - v.y, b.z - v.z).normalize();
  const dot = THREE.MathUtils.clamp(v1.dot(v2), -1, 1);
  return (Math.acos(dot) * 180) / Math.PI;
}

export function computeMetricsFromMesh(mesh, anchorInfo) {
  if (!mesh || !anchorInfo) return null;
  const pos = mesh.geometry.attributes.position.array;
  const { idx, unitToMm } = anchorInfo;

  const glabella = readVec(pos, idx.glabella);
  const nasion = readVec(pos, idx.nasion);
  const rhinion = readVec(pos, idx.rhinion);
  const pronasale = readVec(pos, idx.pronasale);
  const columella = readVec(pos, idx.columella);
  const subnasale = readVec(pos, idx.subnasale);
  const labialeSuperius = readVec(pos, idx.labialeSuperius);
  const alarLeft = readVec(pos, idx.alarLeft);
  const alarRight = readVec(pos, idx.alarRight);

  return {
    points: { glabella, nasion, rhinion, pronasale, columella, subnasale, labialeSuperius, alarLeft, alarRight },
    metrics: {
      nasofrontalDeg: Number(angleDegYZ(glabella, nasion, rhinion).toFixed(1)),
      nasolabialDeg: Number(angleDegYZ(columella, subnasale, labialeSuperius).toFixed(1)),
      tipProjectionMm: Number(Math.max(0, (pronasale.z - subnasale.z) * unitToMm).toFixed(1)),
      noseLengthMm: Number((nasion.distanceTo(pronasale) * unitToMm).toFixed(1)),
      alarWidthMm: Number((alarLeft.distanceTo(alarRight) * unitToMm).toFixed(1)),
    },
  };
}

export function projectPoint2D(vec, camera, width, height) {
  const v = vec.clone().project(camera);
  return [(v.x * 0.5 + 0.5) * width, (-v.y * 0.5 + 0.5) * height];
}
