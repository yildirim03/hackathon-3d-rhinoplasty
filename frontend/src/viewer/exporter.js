// F12 (GLB + changes.json) ve F17 (6 görünüm öncesi/sonrası tek sayfa PNG / PDF pafta)
import * as THREE from 'three';
import { GLTFExporter } from 'three/addons/exporters/GLTFExporter.js';

function triggerDownload(blob, filename) {
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 1500);
}

function toIsoWithOffset(date) {
  const pad = (n) => String(Math.floor(Math.abs(n))).padStart(2, '0');
  const off = -date.getTimezoneOffset();
  const sign = off >= 0 ? '+' : '-';
  return `${date.getFullYear()}-${pad(date.getMonth() + 1)}-${pad(date.getDate())}T${pad(date.getHours())}:${pad(date.getMinutes())}:${pad(date.getSeconds())}${sign}${pad(off / 60)}:${pad(off % 60)}`;
}

export function downloadChangesJson(person, sourceModel, values) {
  const payload = {
    person,
    source_model: sourceModel || 'head.glb',
    units: { length: 'mm', angle: 'deg' },
    tools: { ...values },
    created: toIsoWithOffset(new Date()),
  };
  const blob = new Blob([JSON.stringify(payload, null, 2)], { type: 'application/json' });
  triggerDownload(blob, `${person}_changes.json`);
}

export async function downloadOriginalGlb(modelUrl, person) {
  if (!modelUrl) throw new Error('Önce bir model yüklenmelidir.');
  const res = await fetch(modelUrl);
  if (!res.ok) throw new Error('Orijinal GLB indirilemedi.');
  const blob = await res.blob();
  triggerDownload(blob, `${person}_original_head.glb`);
}

export async function downloadEditedGlb(editedMesh, person) {
  if (!editedMesh) throw new Error('Düzenlenecek 3D model hazır değil.');
  const cleanGeo = editedMesh.geometry.clone();
  cleanGeo.deleteAttribute('color');

  const srcMat = editedMesh.material;
  const cleanMat = new THREE.MeshStandardMaterial({
    map: srcMat?.map ?? null,
    color: srcMat?.color ? srcMat.color.clone() : new THREE.Color(0xffffff),
    roughness: srcMat?.roughness ?? 0.68,
    metalness: srcMat?.metalness ?? 0.0,
    vertexColors: false,
  });

  const cleanMesh = new THREE.Mesh(cleanGeo, cleanMat);
  cleanMesh.name = 'HeadMeshEdited';

  const exporter = new GLTFExporter();
  const glbBuffer = await new Promise((resolve, reject) => {
    exporter.parse(
      cleanMesh,
      (out) => (out instanceof ArrayBuffer ? resolve(out) : reject(new Error('İkili GLB çıktısı alınamadı.'))),
      reject,
      { binary: true },
    );
  });

  cleanGeo.dispose();
  cleanMat.dispose();
  triggerDownload(new Blob([glbBuffer], { type: 'model/gltf-binary' }), `${person}_edited_head.glb`);
}

function loadImg(src) {
  return new Promise((resolve, reject) => {
    const im = new Image();
    im.onload = () => resolve(im);
    im.onerror = reject;
    im.src = src;
  });
}

export async function exportSixViewPafta(viewer, { person, meta, values, toolDefs, asPdf = false }) {
  const W = 2400;
  const H = 1760;
  const canvas = document.createElement('canvas');
  canvas.width = W;
  canvas.height = H;
  const ctx = canvas.getContext('2d');

  ctx.fillStyle = '#0e131b';
  ctx.fillRect(0, 0, W, H);
  ctx.fillStyle = '#141b26';
  ctx.fillRect(0, 0, W, 138);
  ctx.fillStyle = '#14b8a6';
  ctx.fillRect(0, 134, W, 4);

  ctx.fillStyle = '#f1f5f9';
  ctx.font = 'bold 40px Inter, system-ui, sans-serif';
  ctx.fillText(`Pro Sicht · 3D Burun Simülasyonu Klinik Paftası (${person.toUpperCase()})`, 52, 60);

  const totalSec = meta?.timings?.total ? `${meta.timings.total} sn` : 'Şablon';
  const pipe = meta?.pipeline || 'v0';
  const sim = meta?.similarity
    ? ` · Uyum %${Math.round(((meta.similarity.front + meta.similarity.left45 + meta.similarity.right45) / 3) * 100)}`
    : '';
  ctx.fillStyle = '#94a3b8';
  ctx.font = '500 22px Inter, system-ui, sans-serif';
  ctx.fillText(`Üretim Süresi: ${totalSec} · Pipeline: ${pipe}${sim} · Tarih: ${new Date().toLocaleString('tr-TR')}`, 52, 104);

  const viewsEntries = Object.entries(toolDefs.views);
  const gridLeft = 48;
  const gridTop = 170;
  const cellW = 556;
  const cellH = 496;
  const gap = 22;

  for (let i = 0; i < viewsEntries.length; i++) {
    const [, view] = viewsEntries[i];
    const col = i % 3;
    const row = Math.floor(i / 3);
    const x = gridLeft + col * (cellW + gap);
    const y = gridTop + row * (cellH + gap);

    ctx.fillStyle = '#151d29';
    ctx.strokeStyle = '#263244';
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.roundRect(x, y, cellW, cellH, 14);
    ctx.fill();
    ctx.stroke();

    ctx.fillStyle = '#e2e8f0';
    ctx.font = 'bold 24px Inter, system-ui, sans-serif';
    ctx.fillText(`${view.label} (${view.yaw}°)`, x + 18, y + 36);

    const { beforeUrl, afterUrl } = viewer.capturePairForView(view, 380, 440);
    const [imgB, imgA] = await Promise.all([loadImg(beforeUrl), loadImg(afterUrl)]);

    const imgW = (cellW - 36) / 2;
    const imgH = cellH - 86;
    ctx.drawImage(imgB, x + 14, y + 52, imgW, imgH);
    ctx.drawImage(imgA, x + 22 + imgW, y + 52, imgW, imgH);

    ctx.fillStyle = 'rgba(15, 23, 42, 0.8)';
    ctx.fillRect(x + 22, y + 60, 106, 28);
    ctx.fillRect(x + 30 + imgW, y + 60, 112, 28);
    ctx.fillStyle = '#cbd5e1';
    ctx.font = 'bold 16px Inter, system-ui, sans-serif';
    ctx.fillText('ÖNCESİ', x + 36, y + 80);
    ctx.fillStyle = '#2dd4bf';
    ctx.fillText('SONRASI', x + 44 + imgW, y + 80);
  }

  // Sağ panel: uygulanan değişiklikler
  const sideX = gridLeft + 3 * (cellW + gap) + 12;
  const sideY = gridTop;
  const sideW = W - sideX - 48;
  const sideH = 2 * cellH + gap;

  ctx.fillStyle = '#151d29';
  ctx.strokeStyle = '#263244';
  ctx.beginPath();
  ctx.roundRect(sideX, sideY, sideW, sideH, 14);
  ctx.fill();
  ctx.stroke();

  ctx.fillStyle = '#f8fafc';
  ctx.font = 'bold 28px Inter, system-ui, sans-serif';
  ctx.fillText('Uygulanan Değişiklikler', sideX + 24, sideY + 48);

  let rowY = sideY + 114;
  for (const t of toolDefs.tools) {
    const val = Number(values[t.key] ?? 0);
    const active = Math.abs(val) > 0.04;
    ctx.fillStyle = active ? 'rgba(20, 184, 166, 0.14)' : 'rgba(255,255,255,0.03)';
    ctx.beginPath();
    ctx.roundRect(sideX + 20, rowY - 30, sideW - 40, 56, 8);
    ctx.fill();

    ctx.fillStyle = active ? '#f1f5f9' : '#94a3b8';
    ctx.font = active ? '600 20px Inter, system-ui, sans-serif' : '500 19px Inter, system-ui, sans-serif';
    ctx.fillText(t.label, sideX + 34, rowY + 4);

    const unit = t.unit === 'deg' ? '°' : t.unit === '%' ? '%' : ' mm';
    const sign = val > 0 ? '+' : '';
    const txt = `${sign}${t.step < 1 ? val.toFixed(1) : Math.round(val)}${unit}`;
    ctx.fillStyle = active ? '#2dd4bf' : '#64748b';
    ctx.font = 'bold 22px Inter, system-ui, sans-serif';
    const tw = ctx.measureText(txt).width;
    ctx.fillText(txt, sideX + sideW - 36 - tw, rowY + 4);
    rowY += 69;
  }

  ctx.fillStyle = '#64748b';
  ctx.font = '500 20px Inter, system-ui, sans-serif';
  ctx.fillText('Ön görüşme görselleştirmesi içindir; tıbbi tanı veya cerrahi garanti niteliği taşımaz.', 52, H - 40);

  const dataUrl = canvas.toDataURL('image/png');
  if (asPdf) {
    const win = window.open('', '_blank');
    if (!win) throw new Error('Açılır pencere engellendi; PNG paftayı indirebilirsiniz.');
    win.document.write(`<!doctype html><html lang="tr"><head><meta charset="utf-8"><title>Pafta · ${person}</title>
      <style>@page{size:landscape;margin:8mm}body{margin:0;background:#0e131b;display:grid;place-items:center;min-height:100vh}img{max-width:100%;max-height:98vh;object-fit:contain}</style>
      </head><body><img src="${dataUrl}" alt="Klinik Pafta"><script>window.onload=()=>setTimeout(()=>window.print(),250)</script></body></html>`);
    win.document.close();
    return;
  }

  const res = await fetch(dataUrl);
  triggerDownload(await res.blob(), `${person}_6_gorunum_pafta.png`);
}
