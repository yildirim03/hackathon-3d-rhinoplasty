// F15: Canlı klinik ölçüm çizgileri (alın-burun açısı, burun-dudak açısı, çıkıklık, uzunluk, kanat tabanı)
import * as THREE from "three";

function detectUnitToMm(positions) {
  let minY = Infinity, maxY = -Infinity;
  for (let i = 1; i < positions.length; i += 3) {
    if (positions[i] < minY) minY = positions[i];
    if (positions[i] > maxY) maxY = positions[i];
  }
  const h = maxY - minY;
  return h < 1.0 ? 1000.0 : h < 10.0 ? 100.0 : 1.0;
}

function closestIdx(positions, target) {
  let best = 0, bestD2 = Infinity;
  for (let i = 0; i < positions.length; i += 3) {
    const dx = positions[i] - target.x, dy = positions[i + 1] - target.y, dz = positions[i + 2] - target.z;
    const d2 = dx * dx + dy * dy + dz * dz;
    if (d2 < bestD2) { bestD2 = d2; best = i / 3; }
  }
  return best;
}

export function buildAnchorIndices(positions, keypoints) {
  const unitToMm = detectUnitToMm(positions);
  const mm = 1.0 / unitToMm;
  const kpTip = keypoints?.tip ? new THREE.Vector3(...keypoints.tip) : null;

  let tipIdx = 0, maxZ = -Infinity;
  if (kpTip) {
    tipIdx = closestIdx(positions, kpTip);
  } else {
    for (let i = 0; i < positions.length; i += 3) {
      if (positions[i + 2] > maxZ && Math.abs(positions[i]) < 25 * mm) {
        maxZ = positions[i + 2];
        tipIdx = i / 3;
      }
    }
  }
  const tip = new THREE.Vector3(positions[tipIdx * 3], positions[tipIdx * 3 + 1], positions[tipIdx * 3 + 2]);
  const pick = (arr, fallback) => closestIdx(positions, arr ? new THREE.Vector3(...arr) : fallback);

  return {
    unitToMm,
    idx: {
      glabella: pick(keypoints?.glabella, new THREE.Vector3(tip.x, tip.y + 44 * mm, tip.z - 25 * mm)),
      nasion: pick(keypoints?.nasion || keypoints?.root, new THREE.Vector3(tip.x, tip.y + 30 * mm, tip.z - 28 * mm)),
      rhinion: pick(keypoints?.rhinion, new THREE.Vector3(tip.x, tip.y + 16 * mm, tip.z - 13 * mm)),
      pronasale: tipIdx,
      columella: pick(keypoints?.columella, new THREE.Vector3(tip.x, tip.y - 9 * mm, tip.z - 12 * mm)),
      subnasale: pick(keypoints?.subnasale, new THREE.Vector3(tip.x, tip.y - 16 * mm, tip.z - 22 * mm)),
      labialeSuperius: pick(keypoints?.upper_lip, new THREE.Vector3(tip.x, tip.y - 29 * mm, tip.z - 20 * mm)),
      alarLeft: pick(keypoints?.alar_left, new THREE.Vector3(tip.x + 15 * mm, tip.y - 7 * mm, tip.z - 17 * mm)),
      alarRight: pick(keypoints?.alar_right, new THREE.Vector3(tip.x - 15 * mm, tip.y - 7 * mm, tip.z - 17 * mm)),
    },
  };
}

function readV(pos, i) {
  return new THREE.Vector3(pos[i * 3], pos[i * 3 + 1], pos[i * 3 + 2]);
}

function angleDegYZ(a, v, b) {
  const v1 = new THREE.Vector3(0, a.y - v.y, a.z - v.z).normalize();
  const v2 = new THREE.Vector3(0, b.y - v.y, b.z - v.z).normalize();
  return (Math.acos(THREE.MathUtils.clamp(v1.dot(v2), -1, 1)) * 180) / Math.PI;
}

export function computeMetrics(mesh, anchors) {
  if (!mesh || !anchors) return null;
  const pos = mesh.geometry.attributes.position.array;
  const { idx, unitToMm } = anchors;
  const pts = {
    glabella: readV(pos, idx.glabella),
    nasion: readV(pos, idx.nasion),
    rhinion: readV(pos, idx.rhinion),
    pronasale: readV(pos, idx.pronasale),
    columella: readV(pos, idx.columella),
    subnasale: readV(pos, idx.subnasale),
    labialeSuperius: readV(pos, idx.labialeSuperius),
    alarLeft: readV(pos, idx.alarLeft),
    alarRight: readV(pos, idx.alarRight),
  };
  return {
    pts,
    metrics: {
      nasofrontalDeg: Number(angleDegYZ(pts.glabella, pts.nasion, pts.rhinion).toFixed(1)),
      nasolabialDeg: Number(angleDegYZ(pts.columella, pts.subnasale, pts.labialeSuperius).toFixed(1)),
      tipProjectionMm: Number(Math.max(0, (pts.pronasale.z - pts.subnasale.z) * unitToMm).toFixed(1)),
      noseLengthMm: Number((pts.nasion.distanceTo(pts.pronasale) * unitToMm).toFixed(1)),
      alarWidthMm: Number((pts.alarLeft.distanceTo(pts.alarRight) * unitToMm).toFixed(1)),
    },
  };
}

export function renderMeasurements(svgEl, cardEl, viewer, anchors) {
  if (!viewer.before || !viewer.after || !anchors || !viewer.w || !viewer.h) return;
  const beforeData = computeMetrics(viewer.before, anchors);
  const afterData = computeMetrics(viewer.after, anchors);
  if (!afterData) return;

  const projW = viewer.mode === "side" ? Math.floor(viewer.w / 2) : viewer.w;
  const h = viewer.h;
  const proj = (v) => {
    const p = v.clone().project(viewer.camera);
    return [(p.x * 0.5 + 0.5) * projW, (-p.y * 0.5 + 0.5) * h];
  };

  const p = {
    glabella: proj(afterData.pts.glabella),
    nasion: proj(afterData.pts.nasion),
    rhinion: proj(afterData.pts.rhinion),
    pronasale: proj(afterData.pts.pronasale),
    columella: proj(afterData.pts.columella),
    subnasale: proj(afterData.pts.subnasale),
    labialeSuperius: proj(afterData.pts.labialeSuperius),
    alarLeft: proj(afterData.pts.alarLeft),
    alarRight: proj(afterData.pts.alarRight),
  };

  svgEl.setAttribute("viewBox", `0 0 ${projW} ${h}`);
  svgEl.style.width = `${projW}px`;
  svgEl.style.left = viewer.mode === "side" ? `${projW}px` : "0px";

  const vid = viewer.viewId || "front";
  let lines = "";
  if (vid === "right90" || vid === "left90" || vid === "right45" || vid === "left45") {
    lines += `<polyline points="${p.glabella[0]},${p.glabella[1]} ${p.nasion[0]},${p.nasion[1]} ${p.rhinion[0]},${p.rhinion[1]}" fill="none" stroke="#0284c7" stroke-width="2" stroke-dasharray="5 4"/>`;
    lines += `<line x1="${p.nasion[0]}" y1="${p.nasion[1]}" x2="${p.pronasale[0]}" y2="${p.pronasale[1]}" stroke="#0284c7" stroke-width="1.8" opacity="0.7"/>`;
    lines += `<polyline points="${p.columella[0]},${p.columella[1]} ${p.subnasale[0]},${p.subnasale[1]} ${p.labialeSuperius[0]},${p.labialeSuperius[1]}" fill="none" stroke="#0f6e73" stroke-width="2.2"/>`;
    lines += `<line x1="${p.subnasale[0]}" y1="${p.subnasale[1]}" x2="${p.pronasale[0]}" y2="${p.pronasale[1]}" stroke="#d97706" stroke-width="2" stroke-dasharray="3 3"/>`;
  } else {
    lines += `<line x1="${p.glabella[0]}" y1="${p.glabella[1] - 12}" x2="${p.labialeSuperius[0]}" y2="${p.labialeSuperius[1] + 16}" stroke="#0284c7" stroke-width="1.6" stroke-dasharray="5 5"/>`;
    lines += `<line x1="${p.alarLeft[0]}" y1="${p.alarLeft[1]}" x2="${p.alarRight[0]}" y2="${p.alarRight[1]}" stroke="#0f6e73" stroke-width="2.4"/>`;
  }
  for (const pt of Object.values(p)) {
    lines += `<circle cx="${pt[0]}" cy="${pt[1]}" r="3.4" fill="#fff" stroke="#0f6e73" stroke-width="1.6"/>`;
  }
  svgEl.innerHTML = lines;

  const b = beforeData?.metrics;
  const a = afterData.metrics;
  const delta = (k, u) => {
    if (!b) return "";
    const d = Number((a[k] - b[k]).toFixed(1));
    return Math.abs(d) < 0.05 ? `<small>0.0${u}</small>` : `<small>${d > 0 ? "+" : ""}${d.toFixed(1)}${u}</small>`;
  };
  cardEl.innerHTML = `
    <div class="mc-title">Canlı Ölçümler (F15)</div>
    <div class="mc-row"><span>Alın–Burun Açısı</span><b>${a.nasofrontalDeg}° ${delta("nasofrontalDeg", "°")}</b></div>
    <div class="mc-row"><span>Burun–Dudak Açısı</span><b>${a.nasolabialDeg}° ${delta("nasolabialDeg", "°")}</b></div>
    <div class="mc-row"><span>Uç Öne Çıkıklığı</span><b>${a.tipProjectionMm} mm ${delta("tipProjectionMm", " mm")}</b></div>
    <div class="mc-row"><span>Burun Uzunluğu</span><b>${a.noseLengthMm} mm ${delta("noseLengthMm", " mm")}</b></div>
    <div class="mc-row"><span>Kanat Tabanı</span><b>${a.alarWidthMm} mm ${delta("alarWidthMm", " mm")}</b></div>`;
}
