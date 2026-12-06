import "./style.css";
import { Viewer, VIEWS, TOOL_VIEW } from "./viewer.js";
import { buildAnchorIndices, renderMeasurements } from "./measurements.js";
import { exportSixViewPafta, openPhotoCompareModal } from "./pafta.js";

const $ = (s) => document.querySelector(s);
const fmt = (n, d = 1) => n.toLocaleString("tr-TR", { minimumFractionDigits: d, maximumFractionDigits: d });

// ---------- Yükleme ekranı ----------
const SLOTS = [
  { id: "front", title: "Ön", hint: "Yüz kameraya dönük, nötr ifade", req: true, yaw: 0 },
  { id: "right45", title: "Sağ çapraz", hint: "Baş sağa yaklaşık 45° dönük", req: true, yaw: 45 },
  { id: "left45", title: "Sol çapraz", hint: "Baş sola yaklaşık 45° dönük", req: true, yaw: -45 },
  { id: "right90", title: "Sağ profil", hint: "Baş sağa 90° dönük", req: false, yaw: 90 },
  { id: "left90", title: "Sol profil", hint: "Baş sola 90° dönük", req: false, yaw: -90 },
];
const files = {};
const previews = {}; // slot -> önizleme URL'si (yeniden seçilince serbest bırakılır)
const yaws = {}; // slot -> MediaPipe yaw (derece); çapraz/profil yön tutarlılığı için

function poseSvg(yaw) {
  // Büst çizimi: yüz özellikleri ve kulak açıya göre kayar, ok dönüş yönünü gösterir
  const r = (yaw * Math.PI) / 180, sn = Math.sin(r), cs = Math.cos(r);
  const f = (v) => v.toFixed(1);
  const cx = 80, fx = cx + sn * 17;
  const eyeL = fx - 9 * cs, eyeR = fx + 9 * cs;
  const far = Math.abs(yaw) >= 80;
  const nearEye = sn >= 0 ? eyeR : eyeL, farEye = sn >= 0 ? eyeL : eyeR;
  const tipX = cx + sn * 27;
  const mw = Math.max(3, 7 * cs);
  const ears = Math.abs(sn) < 0.3
    ? [cx - 25, cx + 25]
    : [cx - sn * 19];
  let arrow = "";
  if (yaw !== 0) {
    const a0 = -0.15 * Math.sign(yaw), a1 = r * 0.75;
    const p = (a) => `${f(cx + 44 * Math.sin(a))} ${f(64 - 44 * Math.cos(a))}`;
    const ah = r * 0.75, hx = cx + 44 * Math.sin(ah), hy = 64 - 44 * Math.cos(ah);
    const tx = Math.cos(ah) * Math.sign(yaw), ty = Math.sin(ah) * Math.sign(yaw); // teğet
    arrow = `<path class="ps-arrow" d="M${p(a0)} A44 44 0 0 ${yaw > 0 ? 1 : 0} ${p(a1)}"/>
      <path class="ps-arrow-head" d="M${f(hx + tx * 6)} ${f(hy + ty * 6)} L${f(hx - ty * 4)} ${f(hy + tx * 4)} L${f(hx + ty * 4)} ${f(hy - tx * 4)} Z"/>`;
  }
  return `<svg class="pose" viewBox="0 0 160 140" aria-hidden="true">
    <path class="ps-body" d="M28 140 Q30 106 80 101 Q130 106 132 140 Z"/>
    <rect class="ps-body" x="70" y="86" width="20" height="20" rx="6"/>
    ${ears.length === 2 ? ears.map((x) => `<ellipse class="ps-skin" cx="${f(x)}" cy="64" rx="5" ry="8"/>`).join("") : ""}
    <ellipse class="ps-skin" cx="${cx}" cy="62" rx="${f(25 - Math.abs(sn) * 1.5)}" ry="31"/>
    ${ears.length === 1 ? `<ellipse class="ps-skin" cx="${f(ears[0])}" cy="64" rx="${f(3 + 2.5 * Math.abs(sn))}" ry="8"/><path class="ps-line" d="M${f(ears[0] + sn * 1)} 60 q${f(-sn * 2)} 4 0 8"/>` : ""}
    <path class="ps-hair" d="M${f(54 - sn * 3)} 58 Q${f(52 - sn * 3)} 29 80 29 Q${f(108 - sn * 3)} 29 ${f(106 - sn * 3)} 58 Q${f(100 - sn * 6)} 40 ${f(80 - sn * 6)} 39 Q${f(62 - sn * 6)} 40 ${f(54 - sn * 3)} 58 Z"/>
    <path class="ps-line" d="M${f(nearEye - 4)} 53.5 h8"/>
    <circle class="ps-eye" cx="${f(nearEye)}" cy="58" r="2.1"/>
    ${far ? "" : `<path class="ps-line" d="M${f(farEye - 4 * cs)} 53.5 h${f(8 * cs)}"/><circle class="ps-eye" cx="${f(farEye)}" cy="58" r="${f(2.1 * Math.max(cs, 0.5))}"/>`}
    <path class="ps-line" d="M${f(fx)} 59 L${f(tipX)} 72.5 L${f(fx + sn * 3)} 74.5"/>
    <path class="ps-line" d="M${f(fx + sn * 3 - mw)} 82 Q${f(fx + sn * 3)} 84 ${f(fx + sn * 3 + mw)} 82"/>
    ${arrow}
  </svg>`;
}

function buildSlots() {
  for (const s of SLOTS) {
    const el = document.createElement("label");
    el.className = "slot";
    el.innerHTML = `<div class="slot-head"><span class="slot-title">${s.title}</span>
      <span class="slot-badge ${s.req ? "" : "opt"}">${s.req ? "Zorunlu" : "İsteğe bağlı"}</span></div>
      <div class="slot-body" data-yaw="${s.yaw === 0 ? "0°" : `${Math.abs(s.yaw)}° ${s.yaw > 0 ? "sağ" : "sol"}`}">${poseSvg(s.yaw)}</div>
      <div class="slot-hint">${s.hint}. Tıklayın ya da sürükleyin.</div>
      <div class="slot-msg"></div>
      <input type="file" accept="image/*" hidden>`;
    el._id = s.id;
    const input = el.querySelector("input");
    input.addEventListener("change", () => input.files[0] && setFile(s, el, input.files[0]));
    el.addEventListener("dragover", (e) => e.preventDefault());
    el.addEventListener("drop", (e) => { e.preventDefault(); e.dataTransfer.files[0] && setFile(s, el, e.dataTransfer.files[0]); });
    (s.req ? $("#required-slots") : $("#optional-slots")).appendChild(el);
  }
}

async function setFile(slot, el, file) {
  files[slot.id] = file;
  el.classList.add("filled");
  el.classList.remove("ok", "bad");
  if (previews[slot.id]) URL.revokeObjectURL(previews[slot.id]);
  previews[slot.id] = URL.createObjectURL(file);
  el.querySelector(".slot-body").innerHTML = `<img src="${previews[slot.id]}" alt="${slot.title}">`;
  delete yaws[slot.id];
  el._blocked = false;
  const msg = el.querySelector(".slot-msg");
  msg.className = "slot-msg";
  msg.textContent = "Kontrol ediliyor…";
  updateBuildButton();
  try {
    const fd = new FormData();
    fd.append("file", file);
    const r = await (await fetch(`/api/check?kind=${slot.id}`, { method: "POST", body: fd })).json();
    if (files[slot.id] !== file) return;
    el._warnings = r.warnings;
    el._blocked = !!r.blocked; // burun/ağız önü kapalı: zorunlu açıda model üretilmez
    if (r.ok && r.info && typeof r.info.yaw === "number") yaws[slot.id] = r.info.yaw;
    showSlotState(el);
    updateBuildButton();
  } catch {
    msg.textContent = "Kontrol yapılamadı (sunucu kapalı olabilir).";
  }
  checkDirections();
}

function showSlotState(el) {
  const msg = el.querySelector(".slot-msg");
  const w = [...(el._warnings || []), ...(el._dirWarn ? [el._dirWarn] : [])];
  el.classList.remove("ok", "bad");
  if (w.length) {
    el.classList.add("bad");
    msg.className = "slot-msg warn";
    msg.innerHTML = w.join("<br>");
  } else {
    el.classList.add("ok");
    msg.className = "slot-msg okmsg";
    msg.textContent = "✓ Uygun";
  }
}

// Sağ ve sol çapraz zıt yönlere dönük olmalı; profil de kendi çaprazıyla aynı yöne. Hangi yönün "sağ"
// sayıldığı kişiye göre değişebildiği için mutlak işarete değil, fotoğrafların birbirine göre yönüne bakılır.
const DIR_PAIRS = [
  ["right45", "left45", false, "Sağ ve sol çapraz fotoğraflar aynı yöne dönük görünüyor. Yerlerini kontrol edin."],
  ["right45", "right90", true, "Sağ profil, sağ çaprazla aynı yöne dönük olmalı. Yerini kontrol edin."],
  ["left45", "left90", true, "Sol profil, sol çaprazla aynı yöne dönük olmalı. Yerini kontrol edin."],
];
function checkDirections() {
  const slotEl = {};
  document.querySelectorAll(".slot").forEach((el) => (slotEl[el._id] = el));
  for (const el of Object.values(slotEl)) el._dirWarn = null;
  for (const [a, b, same, text] of DIR_PAIRS) {
    if (!(a in yaws) || !(b in yaws) || Math.abs(yaws[a]) < 15 || Math.abs(yaws[b]) < 15) continue;
    if ((Math.sign(yaws[a]) === Math.sign(yaws[b])) !== same) slotEl[b]._dirWarn = text;
  }
  for (const el of Object.values(slotEl)) if (el._warnings) showSlotState(el);
}

function updateBuildButton() {
  const blocked = [...document.querySelectorAll(".slot")].some((el) => el._blocked && SLOTS.find((s) => s.id === el._id)?.req);
  $("#btn-build").disabled = blocked || !(videoFile || SLOTS.filter((s) => s.req).every((s) => files[s.id]));
}

// ---------- Toplu yükleme: açı otomatik bulunur, video eksik açıları tamamlar ----------
let videoFile = null;
const MAX_EXTRA = 6;
let extraFiles = []; // yuvaya girmeyen fazladan fotoğraflar (destekleyici görünüm)
let uploadGen = 0; // "Yeni kişi" ile artar; eski kişinin geç gelen sonuçları atılır
const esc = (t) => String(t).replace(/[&<>"']/g, (c) => `&#${c.charCodeAt(0)};`);

const isImg = (f) => f.type.startsWith("image/") || /\.(jpe?g|png|webp|bmp)$/i.test(f.name);
const isVid = (f) => f.type.startsWith("video/") || /\.(mp4|mov|webm|avi|mkv|m4v)$/i.test(f.name);

async function bulkAdd(list) {
  const gen = uploadGen;
  const msg = $("#bulk-msg");
  const imgs = [...list].filter(isImg);
  const vids = [...list].filter(isVid);
  if (vids.length) videoFile = vids[0];
  msg.textContent = imgs.length ? "Açılar bulunuyor…" : "";
  const results = await Promise.all(imgs.map(async (file) => {
    const fd = new FormData();
    fd.append("file", file);
    try {
      const r = await (await fetch("/api/check?kind=auto", { method: "POST", body: fd })).json();
      return { file, pose: r.info && r.info.pose, yaw: r.info && r.info.yaw };
    } catch {
      return { file, pose: null };
    }
  }));
  if (gen !== uploadGen) return; // bu arada yeni kişiye geçildi
  // Aynı yandaki fotoğraflar: MediaPipe tam profili az ölçtüğünden (gerçek profil -50° çıkabiliyor) açı sınırına
  // değil sıraya bakılır; en çok dönük olan profil, en az dönük olan çapraz olur. Yanda tek fotoğraf varsa ve
  // açısı ölçülebildiyse (< 60°) zorunlu çapraz boş kalmasın diye çapraza konur.
  const turn = (r) => (typeof r.yaw === "number" ? Math.abs(r.yaw) : 90);
  for (const side of ["right", "left"]) {
    const c = results.filter((r) => r.pose === `${side}45` || r.pose === `${side}90`).sort((a, b) => turn(a) - turn(b));
    if (c.length >= 2 && turn(c[c.length - 1]) >= 45) {
      c[c.length - 1].pose = `${side}90`;
      c.slice(0, -1).forEach((r) => (r.pose = `${side}45`));
    } else if (c.length >= 1 && turn(c[c.length - 1]) < 60) {
      c.forEach((r) => (r.pose = `${side}45`));
    }
  }
  // aynı açıya birden çok fotoğraf düşerse hedef açıya en yakını kalır
  const best = {};
  const target = Object.fromEntries(SLOTS.map((s) => [s.id, -s.yaw])); // MediaPipe işareti: sağ = negatif
  for (const r of results) {
    if (!r.pose) continue;
    const d = typeof r.yaw === "number" ? Math.abs(r.yaw - target[r.pose]) : 0;
    if (!best[r.pose] || d < best[r.pose].d) best[r.pose] = { ...r, d };
  }
  const slotEl = {};
  document.querySelectorAll(".slot").forEach((el) => (slotEl[el._id] = el));
  for (const s of SLOTS) if (best[s.id]) setFile(s, slotEl[s.id], best[s.id].file);
  // yuvaya girmeyen ama açısı bulunan fotoğraflar atılmaz: destekleyici ek görünüm olarak gönderilir
  const chosen = new Set(Object.values(best).map((b) => b.file));
  // aynı dosya ikinci sürüklemede ya da yuvadakiyle tekrar ek olarak gönderilmesin (ad+boyut+tarih ile)
  const fkey = (f) => `${f.name}|${f.size}|${f.lastModified}`;
  const known = new Set([...extraFiles, ...Object.values(files).filter(Boolean)].map(fkey));
  for (const r of results) {
    if (!r.pose || chosen.has(r.file) || known.has(fkey(r.file)) || extraFiles.length >= MAX_EXTRA) continue;
    extraFiles.push(r.file);
    known.add(fkey(r.file));
  }
  if (best.right90 || best.left90) document.querySelector("details.optional").open = true;
  const placed = Object.keys(best).length;
  const skipped = results.length - Object.values(best).length - results.filter((r) => extraFiles.includes(r.file)).length;
  const miss = SLOTS.filter((s) => s.req && !files[s.id]).map((s) => s.title);
  msg.innerHTML = [
    imgs.length ? `${placed} fotoğraf yerleşti` : "",
    extraFiles.length ? `${extraFiles.length} ek fotoğraf destek olarak kullanılacak` : "",
    skipped > 0 ? `${skipped} fotoğrafın açısı bulunamadı` : "",
    videoFile ? `Video: ${esc(videoFile.name)} (eksik açılar ve ek profil kareleri videodan alınacak)` : "",
    miss.length && !videoFile ? `Eksik: ${miss.join(", ")}` : "",
  ].filter(Boolean).join(" · ");
  updateBuildButton();
}

(() => {
  const bulk = $("#bulk");
  const input = bulk.querySelector("input");
  input.addEventListener("change", () => { bulkAdd(input.files); input.value = ""; });
  bulk.addEventListener("dragover", (e) => { e.preventDefault(); bulk.classList.add("over"); });
  bulk.addEventListener("dragleave", () => bulk.classList.remove("over"));
  bulk.addEventListener("drop", (e) => { e.preventDefault(); bulk.classList.remove("over"); bulkAdd(e.dataTransfer.files); });
})();

// ---------- Zamanlayıcı (yüklemeden düzenlenebilir modele) ----------
let tStart = 0, timerId = 0;
function startTimer() {
  tStart = performance.now();
  $("#timer").classList.remove("hidden");
  clearInterval(timerId);
  timerId = setInterval(() => ($("#timer").textContent = `⏱ ${fmt((performance.now() - tStart) / 1000)} sn`), 100);
}
function stopTimer() {
  clearInterval(timerId);
  const s = (performance.now() - tStart) / 1000;
  $("#timer").textContent = `Yüklemeden modele: ${fmt(s)} sn`;
  return s;
}

// ---------- Model üretimi ----------
async function safeJson(res) {
  const text = await res.text();
  if (!text) {
    throw new Error("Backend sunucusuna ulaşılamadı (:8000 kapalı olabilir). Lütfen arka uç sunucusunun çalıştığını kontrol edin.");
  }
  try {
    return JSON.parse(text);
  } catch {
    throw new Error(res.ok ? "Sunucudan geçersiz yanıt alındı." : "Backend sunucusuna ulaşılamadı (:8000 kapalı olabilir).");
  }
}

function clearRunUrlParams() {
  const url = new URL(window.location.href);
  if (!url.searchParams.has("run") && !url.searchParams.has("beforeTex")) return;
  url.searchParams.delete("run");
  url.searchParams.delete("beforeTex");
  const next = `${url.pathname}${url.search ? url.search : ""}${url.hash}`;
  window.history.replaceState(null, "", next);
}

let runId = null, meta = null, totalSec = 0;
$("#btn-build").addEventListener("click", async () => {
  clearRunUrlParams();
  $("#btn-build").disabled = true;
  $("#build-error").classList.add("hidden");
  $("#progress").classList.remove("hidden");
  startTimer();
  try {
    const fd = new FormData();
    for (const [k, f] of Object.entries(files)) fd.append(k, f);
    // yuvaya sonradan konmuş dosya ek olarak ikinci kez gitmesin
    const inSlot = new Set(Object.values(files).filter(Boolean));
    extraFiles.filter((f) => !inSlot.has(f)).forEach((f, i) => fd.append(`extra_${i + 1}`, f));
    if (videoFile) fd.append("video", videoFile);
    const res = await fetch("/api/jobs", { method: "POST", body: fd });
    const data = await safeJson(res);
    if (!res.ok) throw new Error(data.detail || "Gönderim başarısız");
    const { id } = data;
    for (;;) {
      await new Promise((r) => setTimeout(r, 300));
      const jRes = await fetch(`/api/jobs/${id}`);
      const j = await safeJson(jRes);
      if (!jRes.ok) throw new Error(j.detail || "İş durumu okunamadı");
      $("#progress-fill").style.width = `${Math.round(j.frac * 100)}%`;
      $("#progress-stage").textContent = j.stage;
      $("#progress-time").textContent = `${fmt(j.elapsed)} sn`;
      if (j.error) throw new Error(j.error);
      if (j.done) break;
    }
    runId = id;
    meta = await safeJson(await fetch(`/api/runs/${id}/meta.json`));
    await openEditor();
    totalSec = stopTimer();
    renderInfo();
  } catch (e) {
    stopTimer();
    $("#build-error").textContent = e.message;
    $("#build-error").classList.remove("hidden");
    updateBuildButton();
  }
});

// ---------- Düzenleme ekranı ----------
const viewer = new Viewer($("#c"));
window.__viewer = viewer; // hata ayıklama
let values = {}, history = [];
let anchors = null, showMeasure = false, showDiff = false;

viewer.onDiffStats = (s) => {
  $("#diff-max").textContent = `Max Δ: ${s.maxAbsMm.toFixed(2)} mm`;
  $("#btn-diff").textContent = showDiff ? `Fark (${s.maxAbsMm.toFixed(1)} mm)` : "Fark (F16)";
};
viewer.onRender = () => {
  if (showMeasure && anchors) {
    renderMeasurements($("#measure-svg"), $("#measure-card"), viewer, anchors);
  }
};

function buildViewButtons() {
  const box = $("#views");
  for (const v of VIEWS) {
    const b = document.createElement("button");
    b.textContent = v.label;
    b.dataset.view = v.id;
    b.addEventListener("click", () => goView(v.id));
    box.appendChild(b);
  }
}
function goView(id) {
  viewer.setView(id);
  document.querySelectorAll("#views button").forEach((b) => b.classList.toggle("on", b.dataset.view === id));
}

function buildTools() {
  const box = $("#tools");
  box.innerHTML = "";
  let extraHead = false;
  for (const t of meta.tools) {
    values[t.id] = 0;
    if (t.level === "ek" && !extraHead) {
      extraHead = true;
      const h = document.createElement("div");
      h.className = "tool-group";
      h.textContent = "Ek araçlar";
      box.appendChild(h);
    }
    const step = t.unit === "°" ? 0.5 : t.unit === "%" ? 1 : 0.1;
    const el = document.createElement("div");
    el.className = "tool";
    el.innerHTML = `<div class="tool-head"><span>${t.name}</span><span class="tool-val"></span></div>
      <input type="range" min="${t.min}" max="${t.max}" step="${step}" value="0">
      <div class="tool-range"><span>${t.min} ${t.unit}</span><span>${t.max > 0 && t.min < 0 ? "+" : ""}${t.max} ${t.unit}</span></div>${
        t.deviation_mm !== undefined ? `<div class="tool-range"><span>Ölçülen sapma: ${fmt(t.deviation_mm)} mm (%100 bunu sıfırlar)</span></div>` : ""}`;
    const input = el.querySelector("input");
    const val = el.querySelector(".tool-val");
    const pct = (x) => `${((x - t.min) / (t.max - t.min)) * 100}%`;
    const z = Math.min(Math.max(0, t.min), t.max);
    input.style.setProperty("--z", pct(z));
    const show = () => {
      const v = values[t.id];
      val.textContent = `${v > 0 && t.min < 0 ? "+" : ""}${fmt(v)} ${t.unit}`;
      input.style.setProperty("--a", pct(Math.min(v, z)));
      input.style.setProperty("--b", pct(Math.max(v, z)));
      el.classList.toggle("changed", v !== 0);
    };
    show();
    const focus = () => {
      document.querySelectorAll(".tool").forEach((x) => x.classList.toggle("active", x === el));
      const vid = TOOL_VIEW[t.view] || "front";
      if (viewer.viewId !== vid) goView(vid);
    };
    input.addEventListener("pointerdown", () => { pushHistory(); focus(); });
    input.addEventListener("keydown", () => { pushHistory(); focus(); });
    input.addEventListener("input", () => { values[t.id] = parseFloat(input.value); show(); viewer.apply(values); });
    el._sync = () => { input.value = values[t.id]; show(); };
    box.appendChild(el);
  }
}
function syncTools() { document.querySelectorAll(".tool").forEach((el) => el._sync()); viewer.apply(values); }
function pushHistory() {
  const snap = JSON.stringify(values);
  if (history[history.length - 1] !== snap) history.push(snap);
  if (history.length > 100) history.shift();
}
$("#btn-undo").addEventListener("click", () => { if (history.length) { values = JSON.parse(history.pop()); syncTools(); } });
$("#btn-reset").addEventListener("click", () => { pushHistory(); for (const k in values) values[k] = 0; syncTools(); });

function setCompareMode(m) {
  viewer.setMode(m);
  document.querySelectorAll("#compare-modes button").forEach((x) => x.classList.toggle("on", x.dataset.mode === m));
  $("#tag-before").classList.toggle("hidden", m === "after");
  $("#tag-after").classList.toggle("hidden", m === "after");
  $("#curtain-handle").classList.toggle("hidden", m !== "curtain");
  placeHandle();
}
document.querySelectorAll("#compare-modes button").forEach((b) =>
  b.addEventListener("click", () => setCompareMode(b.dataset.mode))
);
function placeHandle() { $("#curtain-handle").style.left = `${viewer.split * 100}%`; viewer.invalidate(); }
(() => {
  const h = $("#curtain-handle");
  let drag = false;
  h.addEventListener("pointerdown", (e) => { drag = true; h.setPointerCapture(e.pointerId); e.stopPropagation(); });
  h.addEventListener("pointermove", (e) => {
    if (!drag) return;
    const r = $("#canvas-wrap").getBoundingClientRect();
    viewer.split = Math.min(0.95, Math.max(0.05, (e.clientX - r.left) / r.width));
    placeHandle();
  });
  h.addEventListener("pointerup", () => (drag = false));
})();

async function openEditor({ fromUrlRun = false } = {}) {
  await viewer.load(`/api/runs/${runId}/model.glb`, meta, { useBeforeTex: fromUrlRun });
  anchors = buildAnchorIndices(viewer.base, meta.keypoints);
  values = {}; history = [];
  showDiff = false;
  showMeasure = false;
  $("#btn-diff").classList.remove("on");
  $("#btn-diff").textContent = "Fark (F16)";
  $("#diff-legend").classList.add("hidden");
  $("#btn-measure").classList.remove("on");
  $("#measure-svg").classList.add("hidden");
  $("#measure-card").classList.add("hidden");
  setCompareMode("after");
  buildTools();
  $("#upload-screen").classList.add("hidden");
  $("#editor-screen").classList.remove("hidden");
  window.scrollTo(0, 0);
  viewer.resize();
  goView("front");
  $("#dl-glb").href = `/api/runs/${runId}/model.glb`;
  viewer.invalidate();
}

function renderInfo() {
  const t = meta.timings;
  const warns = Object.values(meta.warnings || {}).flat();
  const used = meta.views.filter((v) => v.used !== false);
  const prof = meta.views.filter((v) => v.nose_mm !== undefined)
    .map((v) => `${v.name.startsWith("right") ? "sağ" : "sol"} profil${v.source === "video" ? " (videodan)" : ""} ${fmt(v.nose_mm, 2)} mm`);
  $("#info").innerHTML = `Yüklemeden modele: <b>${fmt(totalSec)} sn</b> (sunucu ${fmt(t.total)} sn)<br>
    Kullanılan: ${used.filter((v) => v.source !== "video").length} fotoğraf${
      used.some((v) => v.source === "video") ? ` + ${used.filter((v) => v.source === "video").length} video karesi` : ""} · Doku kapsaması: %${Math.round(meta.texture_coverage * 100)}<br>
    ${meta.nose_refinement?.applied ? "Fotoğrafa göre burun geometrisi düzeltildi.<br>" : ""}
    ${prof.length ? `Burun profil uyumu (silüet, medyan): ${prof.join(", ")}<br>` : ""}
    ${meta.video && meta.video.used ? `Video: ${meta.video.frames} kare incelendi, ${meta.video.used.length ? `videodan alınan açılar: ${meta.video.used.join(", ")}` : "fotoğraflar yeterliydi"} (${fmt(meta.video.seconds)} sn)<br>` : ""}
    ${meta.video && meta.video.error ? `<span class="warn">⚠ ${meta.video.error}</span><br>` : ""}
    ${warns.map((w) => `<span class="warn">⚠ ${w}</span>`).join("<br>")}`;
}

function download(blob, name) {
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = name;
  a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 2000);
}
$("#dl-json").addEventListener("click", () => {
  const changes = meta.tools
    .filter((t) => values[t.id])
    .map((t) => ({ arac: t.id, ad: t.name, deger: values[t.id], birim: t.unit }));
  download(new Blob([JSON.stringify({ model: runId, tarih: new Date().toISOString(), degisiklikler: changes }, null, 2)],
    { type: "application/json" }), "degisiklikler.json");
});
$("#dl-edited").addEventListener("click", async () => {
  download(new Blob([await viewer.exportEdited()], { type: "model/gltf-binary" }), "model_sonrasi.glb");
});
$("#dl-pafta").addEventListener("click", () => {
  exportSixViewPafta(viewer, { views: VIEWS, tools: meta?.tools || [], values, totalSec, asPdf: false });
});
$("#dl-pdf").addEventListener("click", () => {
  exportSixViewPafta(viewer, { views: VIEWS, tools: meta?.tools || [], values, totalSec, asPdf: true });
});
$("#btn-photo-compare").addEventListener("click", () => {
  openPhotoCompareModal({ viewer, previews });
});
$("#btn-measure").addEventListener("click", () => {
  showMeasure = !showMeasure;
  $("#btn-measure").classList.toggle("on", showMeasure);
  $("#measure-svg").classList.toggle("hidden", !showMeasure);
  $("#measure-card").classList.toggle("hidden", !showMeasure);
  if (showMeasure && anchors) renderMeasurements($("#measure-svg"), $("#measure-card"), viewer, anchors);
});
$("#btn-diff").addEventListener("click", () => {
  showDiff = !showDiff;
  $("#btn-diff").classList.toggle("on", showDiff);
  $("#diff-legend").classList.toggle("hidden", !showDiff);
  viewer.setDiffMap(showDiff);
});
let studioDark = false;
$("#btn-studio").addEventListener("click", () => {
  studioDark = !studioDark;
  $("#canvas-wrap").classList.toggle("studio-dark", studioDark);
  $("#btn-studio").classList.toggle("on", studioDark);
  $("#btn-studio").textContent = studioDark ? "Stüdyo: Koyu" : "Stüdyo: Açık";
  viewer.setStudioTheme(studioDark ? "dark" : "light");
});
window.addEventListener("keydown", (e) => {
  if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === "z" && !$("#editor-screen").classList.contains("hidden")) {
    e.preventDefault();
    if (history.length) { values = JSON.parse(history.pop()); syncTools(); }
  }
});
// Yeni kişi: önceki kişinin fotoğrafları/videosu bir sonrakine karışmasın
function resetUploads() {
  uploadGen++;
  for (const k of Object.keys(files)) delete files[k];
  for (const k of Object.keys(yaws)) delete yaws[k];
  for (const k of Object.keys(previews)) { URL.revokeObjectURL(previews[k]); delete previews[k]; }
  videoFile = null;
  extraFiles = [];
  $("#bulk-msg").textContent = "";
  document.querySelectorAll(".slot").forEach((el) => {
    const s = SLOTS.find((x) => x.id === el._id);
    el.classList.remove("filled", "ok", "bad");
    el._warnings = null;
    el._dirWarn = null;
    el._blocked = false;
    el.querySelector(".slot-body").innerHTML = poseSvg(s.yaw);
    el.querySelector(".slot-msg").className = "slot-msg";
    el.querySelector(".slot-msg").textContent = "";
    el.querySelector("input").value = "";
  });
}

$("#btn-new").addEventListener("click", () => {
  clearRunUrlParams();
  resetUploads();
  $("#editor-screen").classList.add("hidden");
  $("#upload-screen").classList.remove("hidden");
  $("#progress").classList.add("hidden");
  $("#timer").classList.add("hidden");
  updateBuildButton();
});
$("#btn-delete").addEventListener("click", async () => {
  if (!confirm("Bu kişinin fotoğraflardan üretilen modeli ve dokusu sunucudan silinsin mi?")) return;
  await fetch(`/api/runs/${runId}`, { method: "DELETE" });
  for (const k in files) delete files[k];
  location.reload();
});

buildSlots();
buildViewButtons();

// ?run=<id> ile var olan bir modeli doğrudan aç (geliştirme ve demo için)
const qRun = new URLSearchParams(location.search).get("run");
if (qRun) {
  runId = qRun;
  fetch(`/api/runs/${qRun}/meta.json`).then((r) => r.json()).then(async (m) => {
    meta = m;
    totalSec = m.timings.total;
    await openEditor({ fromUrlRun: true });
    renderInfo();
  });
}
