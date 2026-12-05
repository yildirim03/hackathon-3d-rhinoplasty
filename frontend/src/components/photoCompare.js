// Fotoğrafla Karşılaştır modalı: yüklenen gerçek fotoğraflarla 3D Öncesi/Sonrası yan yana + bindirme
export function createPhotoCompareModal({ viewer, toolDefs }) {
  let rootEl = null;
  let photoUrls = {};
  let meta = null;
  let currentAngle = 'front';
  let opacity = 0;

  function ensureModal() {
    if (rootEl) return rootEl;
    rootEl = document.createElement('div');
    rootEl.className = 'modal-backdrop';
    rootEl.hidden = true;
    rootEl.innerHTML = `
      <div class="modal-card">
        <div class="modal-head">
          <div>
            <h3>Gerçek Fotoğrafla Benzerlik ve Önce / Sonra Karşılaştırma</h3>
            <p id="pcSub">Jüri değerlendirmesindeki aynı açı yan yana kontrolü</p>
          </div>
          <button type="button" id="pcClose" class="btn-sm">✕</button>
        </div>
        <div class="modal-controls">
          <div class="seg" id="pcAngles">
            <button type="button" data-angle="front" class="active">Ön (0°)</button>
            <button type="button" data-angle="right45">Sağ Çapraz (+45°)</button>
            <button type="button" data-angle="left45">Sol Çapraz (-45°)</button>
          </div>
          <label class="pc-op">
            <span>Bindirme: <b id="pcOpVal">%0</b></span>
            <input type="range" id="pcOpacity" min="0" max="100" value="0">
          </label>
        </div>
        <div class="pc-grid">
          <div class="pc-col">
            <span class="pc-tag">GERÇEK FOTOĞRAF</span>
            <div class="pc-box" id="pcPhotoBox"></div>
          </div>
          <div class="pc-col">
            <span class="pc-tag">3D MODEL · ÖNCESİ</span>
            <div class="pc-box" id="pcBeforeBox"></div>
          </div>
          <div class="pc-col is-after">
            <span class="pc-tag">3D MODEL · SONRASI</span>
            <div class="pc-box" id="pcAfterBox"></div>
          </div>
        </div>
      </div>
    `;
    document.body.appendChild(rootEl);

    rootEl.addEventListener('click', (e) => {
      if (e.target === rootEl) close();
    });
    rootEl.querySelector('#pcClose').addEventListener('click', close);
    rootEl.querySelector('#pcAngles').addEventListener('click', (e) => {
      const a = e.target.dataset?.angle;
      if (!a) return;
      currentAngle = a;
      rootEl.querySelectorAll('#pcAngles button').forEach((b) => b.classList.toggle('active', b.dataset.angle === a));
      renderAngle();
    });
    rootEl.querySelector('#pcOpacity').addEventListener('input', (e) => {
      opacity = Number(e.target.value);
      rootEl.querySelector('#pcOpVal').textContent = `%${opacity}`;
      rootEl.querySelectorAll('.pc-overlay').forEach((img) => {
        img.style.opacity = String(opacity / 100);
      });
    });
    return rootEl;
  }

  function renderAngle() {
    if (!rootEl) return;
    const view = toolDefs.views[currentAngle] || toolDefs.views.front;
    const sim = meta?.similarity?.[currentAngle];
    rootEl.querySelector('#pcSub').textContent = sim
      ? `Aynı açı karşılaştırması · Model benzerlik skoru: %${Math.round(sim * 100)}`
      : 'Aynı açı karşılaştırması';

    const photoSrc = photoUrls[currentAngle];
    const photoBox = rootEl.querySelector('#pcPhotoBox');
    photoBox.innerHTML = photoSrc
      ? `<img src="${photoSrc}" alt="Gerçek fotoğraf">`
      : `<div class="pc-empty">Bu açı için eşleşen fotoğraf bulunamadı</div>`;

    let pair = null;
    try {
      pair = viewer.capturePairForView(view, 460, 540);
    } catch {
      pair = null;
    }

    const overlayHtml = photoSrc ? `<img src="${photoSrc}" class="pc-overlay" style="opacity:${opacity / 100}" alt="">` : '';
    rootEl.querySelector('#pcBeforeBox').innerHTML = pair
      ? `<img src="${pair.beforeUrl}" alt="3D Öncesi">${overlayHtml}`
      : `<div class="pc-empty">Model hazır değil</div>`;
    rootEl.querySelector('#pcAfterBox').innerHTML = pair
      ? `<img src="${pair.afterUrl}" alt="3D Sonrası">${overlayHtml}`
      : `<div class="pc-empty">Model hazır değil</div>`;
  }

  function open(nextUrls, nextMeta) {
    photoUrls = nextUrls || {};
    meta = nextMeta || null;
    ensureModal();
    rootEl.hidden = false;
    renderAngle();
  }

  function close() {
    if (rootEl) rootEl.hidden = true;
  }

  return { open, close };
}
