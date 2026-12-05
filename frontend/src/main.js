import toolDefs from '../../shared/nose_tools.json';
import { fetchLandmarks, health, reconstruct, template } from './api/client.js';
import { createPhotoCompareModal } from './components/photoCompare.js';
import { createToolPanel } from './components/toolPanel.js';
import { createDeformer } from './deformation/noseTools.js';
import {
  downloadChangesJson,
  downloadEditedGlb,
  downloadOriginalGlb,
  exportSixViewPafta,
} from './viewer/exporter.js';
import { createViewer } from './viewer/viewer.js';

const $ = (id) => document.getElementById(id);
const esc = (v) => String(v ?? '–').replace(/[&<>"']/g, (c) => `&#${c.charCodeAt(0)};`);

let deformer = null;
let current = null; // son /api/reconstruct cevabı
let picked = [];
let photoObjectUrls = {}; // { front, left45, right45 }
let compareMode = 'curtain';
let showMeasurements = false;
let showDiffMap = false;
let activeViewKey = 'front';

const viewer = createViewer($('viewer'), {
  onDiffStats(stats) {
    $('diffMax').textContent = `Max Δ: ${stats.maxAbsMm.toFixed(2)} mm`;
    $('btnDiff').textContent = showDiffMap ? `Fark (${stats.maxAbsMm.toFixed(1)} mm)` : 'Fark (F16)';
  },
  onMeasurementFrame(frame) {
    renderMeasurementOverlay(frame);
  },
});

const photoModal = createPhotoCompareModal({ viewer, toolDefs });

// --- F10: 6 standart görünüm ---
const views = toolDefs.views;
$('views').innerHTML = Object.entries(views)
  .map(([k, v]) => `<button type="button" data-view="${k}">${v.label} <small>${v.yaw}°</small></button>`)
  .join('');

function goView(name, instant = false) {
  if (!views[name]) return;
  activeViewKey = name;
  viewer.setActiveViewKey(name);
  viewer.setView(views[name], instant);
  for (const b of $('views').children) {
    b.classList.toggle('active', b.dataset.view === name);
  }
}

$('views').addEventListener('click', (e) => {
  const btn = e.target.closest('[data-view]');
  if (btn) goView(btn.dataset.view);
});

// --- F6, F7, F11, F14: 12 burun aracı ---
const panel = createToolPanel($('sliders'), toolDefs.tools, {
  onChange(values) {
    deformer?.apply(values);
    viewer.refreshOverlays();
    const activeCount = toolDefs.tools.filter((t) => Math.abs(values[t.key] ?? 0) > 0.04).length;
    $('activeToolCount').textContent = activeCount ? `${activeCount} araç aktif` : 'Değişiklik yok';
  },
  onSelect(tool) {
    if ($('autoCam').checked && tool?.view) {
      goView(tool.view);
    }
  },
});

$('undo').onclick = () => panel.undo();
$('redo').onclick = () => panel.redo();
$('reset').onclick = () => panel.reset();

window.addEventListener('keydown', (e) => {
  if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === 'z') {
    e.preventDefault();
    if (e.shiftKey) panel.redo();
    else panel.undo();
  } else if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === 'y') {
    e.preventDefault();
    panel.redo();
  } else if (e.code === 'Space' && !['INPUT', 'SELECT', 'TEXTAREA'].includes(document.activeElement?.tagName)) {
    e.preventDefault();
    viewer.setSpacePeek(true);
    updateModeTags(true);
  }
});

window.addEventListener('keyup', (e) => {
  if (e.code === 'Space') {
    viewer.setSpacePeek(false);
    updateModeTags(false);
  }
});

// --- F8 / F9: Karşılaştırma modları ve sürüklenebilir perde ---
function updateModeTags(isSpacePeek = false) {
  const tagB = $('tagBefore');
  const tagA = $('tagAfter');
  const seam = $('sideSeam');
  const handle = $('curtainHandle');

  if (compareMode === 'single') {
    tagB.hidden = !isSpacePeek;
    tagA.hidden = isSpacePeek;
    tagB.style.left = '12px';
    tagA.style.left = '12px';
    tagA.style.right = 'auto';
    seam.hidden = true;
    handle.hidden = true;
  } else if (compareMode === 'side-by-side') {
    tagB.hidden = false;
    tagA.hidden = false;
    tagB.style.left = '12px';
    tagA.style.left = 'calc(50% + 12px)';
    tagA.style.right = 'auto';
    seam.hidden = false;
    handle.hidden = true;
  } else {
    tagB.hidden = false;
    tagA.hidden = false;
    tagB.style.left = '12px';
    tagA.style.left = 'auto';
    tagA.style.right = '12px';
    seam.hidden = true;
    handle.hidden = false;
  }
}

$('modeSwitch').addEventListener('click', (e) => {
  const btn = e.target.closest('[data-mode]');
  if (!btn) return;
  compareMode = btn.dataset.mode;
  $('modeSwitch').querySelectorAll('button').forEach((b) => b.classList.toggle('active', b === btn));
  viewer.setCompareMode(compareMode);
  updateModeTags();
});

let draggingCurtain = false;
function updateCurtainFromX(clientX) {
  const rect = $('viewer').getBoundingClientRect();
  if (!rect.width) return;
  const r = Math.max(0.06, Math.min(0.94, (clientX - rect.left) / rect.width));
  viewer.setCurtainRatio(r);
  $('curtainHandle').style.left = `${r * 100}%`;
  $('curtainHandle').setAttribute('aria-valuenow', String(Math.round(r * 100)));
}
$('curtainHandle').addEventListener('pointerdown', (e) => {
  e.stopPropagation();
  draggingCurtain = true;
});
window.addEventListener('pointermove', (e) => {
  if (draggingCurtain) updateCurtainFromX(e.clientX);
});
window.addEventListener('pointerup', () => {
  draggingCurtain = false;
});

updateModeTags();

// --- F15: Ölçüm Çizgileri ve Canlı Metrikler ---
function renderMeasurementOverlay(frame) {
  const svg = $('measureSvg');
  const card = $('measureCard');
  if (!showMeasurements || !frame) {
    svg.hidden = true;
    card.hidden = true;
    return;
  }

  svg.hidden = false;
  card.hidden = false;
  svg.setAttribute('viewBox', `0 0 ${frame.width} ${frame.height}`);
  svg.style.width = `${frame.width}px`;

  const p = frame.projected;
  const v = frame.activeViewKey;
  let lines = '';
  if (v === 'right90' || v === 'left90' || v === 'right45' || v === 'left45') {
    lines += `<polyline points="${p.glabella[0]},${p.glabella[1]} ${p.nasion[0]},${p.nasion[1]} ${p.pronasale[0]},${p.pronasale[1]}" fill="none" stroke="#38bdf8" stroke-width="2" stroke-dasharray="5 4"/>`;
    lines += `<polyline points="${p.pronasale[0]},${p.pronasale[1]} ${p.subnasale[0]},${p.subnasale[1]} ${p.labialeSuperius[0]},${p.labialeSuperius[1]}" fill="none" stroke="#2dd4bf" stroke-width="2"/>`;
    lines += `<line x1="${p.subnasale[0]}" y1="${p.subnasale[1]}" x2="${p.pronasale[0]}" y2="${p.pronasale[1]}" stroke="#fbbf24" stroke-width="2" stroke-dasharray="3 3"/>`;
  } else {
    lines += `<line x1="${p.glabella[0]}" y1="${p.glabella[1] - 14}" x2="${p.labialeSuperius[0]}" y2="${p.labialeSuperius[1] + 18}" stroke="#38bdf8" stroke-width="1.6" stroke-dasharray="5 5"/>`;
    lines += `<line x1="${p.alarLeft[0]}" y1="${p.alarLeft[1]}" x2="${p.alarRight[0]}" y2="${p.alarRight[1]}" stroke="#2dd4bf" stroke-width="2.4"/>`;
  }
  for (const pt of Object.values(p)) {
    lines += `<circle cx="${pt[0]}" cy="${pt[1]}" r="3.2" fill="#fff" stroke="#0f172a" stroke-width="1.4"/>`;
  }
  svg.innerHTML = lines;

  const b = frame.before;
  const a = frame.after;
  const fmtD = (k, unit) => {
    if (!b) return '';
    const d = Number((a[k] - b[k]).toFixed(1));
    if (Math.abs(d) < 0.05) return `<small>0.0${unit}</small>`;
    return `<small>${d > 0 ? '+' : ''}${d.toFixed(1)}${unit}</small>`;
  };
  card.innerHTML = `
    <div class="mc-title">Canlı Klinik Ölçümler (F15)</div>
    <div class="mc-row"><span>Alın–Burun Açısı</span><b>${a.nasofrontalDeg}° ${fmtD('nasofrontalDeg', '°')}</b></div>
    <div class="mc-row"><span>Burun–Dudak Açısı</span><b>${a.nasolabialDeg}° ${fmtD('nasolabialDeg', '°')}</b></div>
    <div class="mc-row"><span>Uç Öne Çıkıklığı</span><b>${a.tipProjectionMm} mm ${fmtD('tipProjectionMm', ' mm')}</b></div>
    <div class="mc-row"><span>Burun Uzunluğu</span><b>${a.noseLengthMm} mm ${fmtD('noseLengthMm', ' mm')}</b></div>
    <div class="mc-row"><span>Kanat Tabanı</span><b>${a.alarWidthMm} mm ${fmtD('alarWidthMm', ' mm')}</b></div>
  `;
}

$('btnMeasure').onclick = () => {
  showMeasurements = !showMeasurements;
  $('btnMeasure').classList.toggle('active', showMeasurements);
  viewer.setShowMeasurements(showMeasurements);
  if (!showMeasurements) {
    $('measureSvg').hidden = true;
    $('measureCard').hidden = true;
  }
};

$('btnDiff').onclick = () => {
  showDiffMap = !showDiffMap;
  $('btnDiff').classList.toggle('active', showDiffMap);
  $('diffLegend').hidden = !showDiffMap;
  viewer.setShowDiffMap(showDiffMap);
};

// --- Fotoğrafla Karşılaştır ---
function buildPhotoUrlMap(res) {
  const map = {};
  const byName = Object.fromEntries(picked.map((f) => [f.name, f]));
  const poses = res?.poses || {};
  for (const key of ['front', 'left45', 'right45']) {
    const fname = poses[key];
    if (fname && byName[fname]) {
      map[key] = URL.createObjectURL(byName[fname]);
    }
  }
  // Poz eşleşmesi yoksa sıralı görüntüleri yedek olarak kullan
  const imgs = picked.filter((f) => f.type.startsWith('image/'));
  if (!map.front && imgs[0]) map.front = URL.createObjectURL(imgs[0]);
  if (!map.right45 && imgs[1]) map.right45 = URL.createObjectURL(imgs[1]);
  if (!map.left45 && imgs[2]) map.left45 = URL.createObjectURL(imgs[2]);
  return map;
}

$('btnPhotoCompare').onclick = () => {
  if (!Object.keys(photoObjectUrls).length && picked.length) {
    photoObjectUrls = buildPhotoUrlMap(current);
  }
  photoModal.open(photoObjectUrls, current);
};

// --- Dışa Aktarma (F12 + F17) ---
$('btnExportMenu').onclick = (e) => {
  e.stopPropagation();
  $('exportMenu').hidden = !$('exportMenu').hidden;
};
window.addEventListener('click', () => {
  $('exportMenu').hidden = true;
});

async function runExport(kind) {
  $('exportMenu').hidden = true;
  const person = $('person').value;
  try {
    if (kind === 'json') {
      downloadChangesJson(person, current?.model_url ?? null, panel.values);
    } else if (kind === 'orig-glb') {
      await downloadOriginalGlb(current?.model_url || '/api/template', person);
    } else if (kind === 'edited-glb') {
      await downloadEditedGlb(viewer.mesh, person);
    } else if (kind === 'png-pafta') {
      $('status').textContent = '6 görünümlü PNG pafta hazırlanıyor...';
      await exportSixViewPafta(viewer, { person, meta: current, values: panel.values, toolDefs, asPdf: false });
      $('status').textContent = '6 Görünüm PNG Paftası indirildi.';
    } else if (kind === 'pdf-pafta') {
      await exportSixViewPafta(viewer, { person, meta: current, values: panel.values, toolDefs, asPdf: true });
    }
  } catch (err) {
    $('status').textContent = err?.message || 'Dışa aktarma başarısız.';
  }
}

$('exportMenu').addEventListener('click', (e) => {
  const k = e.target.dataset?.exp;
  if (k) runExport(k);
});
$('exportJson').onclick = () => runExport('json');
$('exportGlb').onclick = () => runExport('edited-glb');
$('exportPafta').onclick = () => runExport('png-pafta');

// --- Model yükleme & bilgi panosu ---
async function showModel(url, landmarksUrl = null) {
  const lm = await fetchLandmarks(landmarksUrl);
  const mesh = await viewer.load(url, lm);
  deformer = createDeformer(mesh);
  panel.reset();
  goView('front', true);
}

function showMeta(res) {
  const t = res.timings || {};
  const under1m = typeof t.total === 'number' && t.total < 60;
  const rows = [
    ['Kişi', res.job_id],
    ['Pipeline', res.pipeline + (res.placeholder ? ' (yer tutucu)' : '')],
    ['Ön işleme', `${t.preprocess ?? '–'} sn`],
    ['Uydurma', `${t.fit ?? '–'} sn`],
    ['Doku', `${t.texture ?? '–'} sn`],
    ['Toplam', `${t.total ?? '–'} sn ${under1m ? '⚡ +20 Hız' : ''}`],
    ['Video karesi', res.used_video_frames ?? 0],
  ];
  $('meta').innerHTML = rows.map(([k, v]) => `<dt>${k}</dt><dd>${esc(v)}</dd>`).join('');

  const sim = res.similarity || {};
  $('sim').innerHTML = [
    ['Ön (0°)', sim.front != null ? `%${Math.round(sim.front * 100)}` : '–'],
    ['Sağ (+45°)', sim.right45 != null ? `%${Math.round(sim.right45 * 100)}` : '–'],
    ['Sol (-45°)', sim.left45 != null ? `%${Math.round(sim.left45 * 100)}` : '–'],
  ]
    .map(([k, v]) => `<dt>${k}</dt><dd>${esc(v)}</dd>`)
    .join('');

  const w = res.warnings || [];
  $('warnings').innerHTML = w.length
    ? w.map((x) => `<li>${esc(x.message || x)}${x.file ? ` <small>(${esc(x.file)})</small>` : ''}</li>`).join('')
    : '<li>Yok</li>';
}

// --- F18 Sayaç ---
let t0 = 0;
let raf = 0;
const fmtTime = (ms) => {
  const s = ms / 1000;
  return `${String(Math.floor(s / 60)).padStart(2, '0')}:${(s % 60).toFixed(1).padStart(4, '0')}`;
};
const tick = () => {
  $('timer').textContent = fmtTime(performance.now() - t0);
  raf = requestAnimationFrame(tick);
};

// --- F1 / F2 Yükleme ---
function setPicked(files) {
  picked = [...files];
  Object.values(photoObjectUrls).forEach((u) => URL.revokeObjectURL(u));
  photoObjectUrls = {};

  const imgs = picked.filter((f) => f.type.startsWith('image/'));
  const vid = picked.length - imgs.length;
  $('dropText').textContent = `${imgs.length} fotoğraf${vid ? `, ${vid} video` : ''} seçildi`;

  $('thumbs').innerHTML = imgs
    .slice(0, 5)
    .map((f) => {
      const u = URL.createObjectURL(f);
      return `<img src="${u}" alt="${esc(f.name)}" title="${esc(f.name)}">`;
    })
    .join('');
}

$('files').addEventListener('change', (e) => setPicked(e.target.files));
const drop = document.querySelector('.drop');
drop.addEventListener('dragover', (e) => {
  e.preventDefault();
  drop.classList.add('over');
});
drop.addEventListener('dragleave', () => drop.classList.remove('over'));
drop.addEventListener('drop', (e) => {
  e.preventDefault();
  drop.classList.remove('over');
  setPicked(e.dataTransfer.files);
});

$('upload').addEventListener('submit', async (e) => {
  e.preventDefault();
  if (picked.filter((f) => f.type.startsWith('image/')).length < 3) {
    $('status').textContent = 'En az 3 fotoğraf seçin: ön, sağ çapraz ve sol çapraz.';
    return;
  }
  $('go').disabled = true;
  $('timer').classList.remove('bonus');
  $('status').textContent = 'Model oluşturuluyor…';
  t0 = performance.now();
  cancelAnimationFrame(raf);
  tick();
  try {
    current = await reconstruct(picked, $('person').value, $('pipeline').value);
    photoObjectUrls = buildPhotoUrlMap(current);
    await showModel(current.model_url, current.landmarks_url);
    cancelAnimationFrame(raf);
    const elapsedMs = performance.now() - t0;
    const elapsedStr = fmtTime(elapsedMs);
    $('timer').textContent = elapsedStr;
    if (elapsedMs < 60000) $('timer').classList.add('bonus');
    $('status').textContent = `Hazır: ${elapsedStr} (${current.pipeline})`;
    showMeta(current);
  } catch (err) {
    cancelAnimationFrame(raf);
    $('status').textContent = err.message || 'Model oluşturulamadı.';
    if (err.warnings?.length) {
      $('warnings').innerHTML = err.warnings
        .map((x) => `<li>${esc(x.message)}${x.file ? ` <small>(${esc(x.file)})</small>` : ''}</li>`)
        .join('');
    }
  } finally {
    $('go').disabled = false;
  }
});

// --- Açılışta sunucu ve şablon ---
health()
  .then(async (h) => {
    $('status').textContent = `Sunucu hazır${h.gpu ? ` · ${h.gpu}` : ' · CPU'}. Şablon kafa gösteriliyor; fotoğrafları yükleyin.`;
    const tpl = await template();
    current = { model_url: tpl.model_url, pipeline: h.pipeline || 'v0', placeholder: tpl.placeholder };
    await showModel(tpl.model_url);
  })
  .catch(() => {
    $('status').textContent = 'Sunucuya ulaşılamadı: backend çalışıyor mu? (uvicorn app.main:app --port 8000)';
  });
