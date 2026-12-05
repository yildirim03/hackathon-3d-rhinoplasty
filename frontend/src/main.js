import toolDefs from '../../shared/nose_tools.json';
import { createViewer } from './viewer/viewer.js';
import { createDeformer } from './deformation/noseTools.js';
import { createToolPanel } from './components/toolPanel.js';
import { reconstruct, health, template } from './api/client.js';

const $ = (id) => document.getElementById(id);
const esc = (v) => String(v ?? '–').replace(/[&<>"']/g, (c) => `&#${c.charCodeAt(0)};`);
const viewer = createViewer($('viewer'));
let deformer = null;
let current = null; // son /reconstruct cevabı

// --- görünüm düğmeleri (F10) ---
const views = toolDefs.views;
$('views').innerHTML = Object.entries(views)
  .map(([k, v]) => `<button type="button" data-view="${k}">${v.label}</button>`).join('');
function goView(name, instant) {
  viewer.setView(views[name], instant);
  for (const b of $('views').children) b.classList.toggle('active', b.dataset.view === name);
}
$('views').addEventListener('click', (e) => { const v = e.target.dataset?.view; if (v) goView(v); });

// --- araç paneli (F6, F7, F11) ---
const panel = createToolPanel($('sliders'), toolDefs.tools, {
  onChange: (values) => deformer?.apply(values),
  onSelect: (tool) => goView(tool.view), // araç seçilince referans görünüme dön
});
$('undo').onclick = () => panel.undo();
$('reset').onclick = () => panel.reset();

// --- model yükleme ---
async function showModel(url) {
  const mesh = await viewer.load(url);
  deformer = createDeformer(mesh);
  panel.reset();
  goView('front', true);
}

function showMeta(res) {
  const t = res.timings || {};
  const rows = [
    ['Kişi', res.job_id], ['Pipeline', res.pipeline + (res.placeholder ? ' (yer tutucu)' : '')],
    ['Ön işleme', t.preprocess + ' sn'], ['Uydurma', t.fit + ' sn'], ['Doku', t.texture + ' sn'],
    ['Dışa aktarma', t.export + ' sn'], ['Toplam', t.total + ' sn'], ['Video karesi', res.used_video_frames],
  ];
  $('meta').innerHTML = rows.map(([k, v]) => `<dt>${k}</dt><dd>${esc(v)}</dd>`).join('');
  const w = res.warnings || [];
  $('warnings').innerHTML = w.length ? w.map((x) => `<li>${esc(x.message)}${x.file ? ` <small>(${esc(x.file)})</small>` : ''}</li>`).join('') : '<li>Yok</li>';
}

// --- sayaç (F18): yükleme anından model ekranda görünene kadar ---
let t0 = 0, raf = 0;
const tick = () => { $('timer').textContent = fmtTime(performance.now() - t0); raf = requestAnimationFrame(tick); };
const fmtTime = (ms) => { const s = ms / 1000; return `${String(Math.floor(s / 60)).padStart(2, '0')}:${(s % 60).toFixed(1).padStart(4, '0')}`; };

// --- yükleme (F1, F2) ---
let picked = [];
const setPicked = (files) => {
  picked = [...files];
  const img = picked.filter((f) => f.type.startsWith('image/')).length;
  const vid = picked.length - img;
  $('dropText').textContent = `${img} fotoğraf${vid ? `, ${vid} video` : ''} seçildi`;
};
$('files').addEventListener('change', (e) => setPicked(e.target.files));
const drop = document.querySelector('.drop');
drop.addEventListener('dragover', (e) => { e.preventDefault(); drop.classList.add('over'); });
drop.addEventListener('dragleave', () => drop.classList.remove('over'));
drop.addEventListener('drop', (e) => { e.preventDefault(); drop.classList.remove('over'); setPicked(e.dataTransfer.files); });

$('upload').addEventListener('submit', async (e) => {
  e.preventDefault();
  if (picked.filter((f) => f.type.startsWith('image/')).length < 3) {
    $('status').textContent = 'En az 3 fotoğraf seçin: ön, sağ çapraz ve sol çapraz.';
    return;
  }
  $('go').disabled = true;
  $('status').textContent = 'Model oluşturuluyor…';
  t0 = performance.now(); cancelAnimationFrame(raf); tick();
  try {
    current = await reconstruct(picked, $('person').value);
    await showModel(current.model_url);
    cancelAnimationFrame(raf);
    $('status').textContent = `Hazır: ${fmtTime(performance.now() - t0)}`;
    showMeta(current);
  } catch (err) {
    cancelAnimationFrame(raf);
    $('status').textContent = err.message || 'Model oluşturulamadı.';
  } finally {
    $('go').disabled = false;
  }
});

// --- changes.json (F12) ---
$('exportJson').onclick = () => {
  const data = {
    person: $('person').value, source_model: current?.model_url ?? null,
    units: { length: 'mm', angle: 'deg' }, tools: { ...panel.values }, created: new Date().toISOString(),
  };
  const a = document.createElement('a');
  a.href = URL.createObjectURL(new Blob([JSON.stringify(data, null, 2)], { type: 'application/json' }));
  a.download = `${data.person}-changes.json`;
  a.click();
};

// --- açılış: backend'den yer tutucu kafayı iste ---
health()
  .then(async (h) => {
    $('status').textContent = `Sunucu hazır${h.gpu ? ` · ${h.gpu}` : ' · GPU yok'}. Şablon kafa gösteriliyor; fotoğrafları yükleyin.`;
    await showModel((await template()).model_url);
  })
  .catch(() => { $('status').textContent = 'Sunucuya ulaşılamadı: backend çalışıyor mu? (uvicorn app.main:app --port 8000)'; });
