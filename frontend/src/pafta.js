// F17 (6 görünüm öncesi/sonrası tek sayfa PNG/PDF pafta) ve Fotoğrafla Karşılaştır modalı
function loadImg(src) {
  return new Promise((resolve, reject) => {
    const im = new Image();
    im.onload = () => resolve(im);
    im.onerror = reject;
    im.src = src;
  });
}

export async function exportSixViewPafta(viewer, { views, tools, values, totalSec, asPdf = false }) {
  const W = 2400, H = 1760;
  const canvas = document.createElement("canvas");
  canvas.width = W;
  canvas.height = H;
  const ctx = canvas.getContext("2d");

  ctx.fillStyle = "#f4f6f7";
  ctx.fillRect(0, 0, W, H);
  ctx.fillStyle = "#ffffff";
  ctx.fillRect(0, 0, W, 134);
  ctx.fillStyle = "#0f6e73";
  ctx.fillRect(0, 130, W, 4);

  ctx.fillStyle = "#17252b";
  ctx.font = "bold 38px 'Segoe UI', system-ui, sans-serif";
  ctx.fillText("Burun Simülasyonu · 6 Görünüm Klinik Paftası", 52, 58);

  ctx.fillStyle = "#5d6b71";
  ctx.font = "500 22px 'Segoe UI', system-ui, sans-serif";
  const secTxt = totalSec ? `${totalSec.toFixed(1)} sn` : "Hazır";
  ctx.fillText(`Üretim Süresi: ${secTxt} · Tarih: ${new Date().toLocaleString("tr-TR")}`, 52, 100);

  const gridLeft = 48, gridTop = 166, cellW = 556, cellH = 496, gap = 22;
  for (let i = 0; i < views.length; i++) {
    const v = views[i];
    const col = i % 3, row = Math.floor(i / 3);
    const x = gridLeft + col * (cellW + gap);
    const y = gridTop + row * (cellH + gap);

    ctx.fillStyle = "#ffffff";
    ctx.strokeStyle = "#dde3e6";
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.roundRect(x, y, cellW, cellH, 14);
    ctx.fill();
    ctx.stroke();

    ctx.fillStyle = "#17252b";
    ctx.font = "bold 24px 'Segoe UI', system-ui, sans-serif";
    ctx.fillText(v.label, x + 18, y + 36);

    const { beforeUrl, afterUrl } = viewer.capturePair(v.id, 380, 440);
    const [imgB, imgA] = await Promise.all([loadImg(beforeUrl), loadImg(afterUrl)]);
    const imgW = (cellW - 36) / 2, imgH = cellH - 84;
    ctx.drawImage(imgB, x + 14, y + 50, imgW, imgH);
    ctx.drawImage(imgA, x + 22 + imgW, y + 50, imgW, imgH);

    ctx.fillStyle = "rgba(23, 37, 43, 0.8)";
    ctx.fillRect(x + 22, y + 58, 106, 28);
    ctx.fillStyle = "#0f6e73";
    ctx.fillRect(x + 30 + imgW, y + 58, 112, 28);
    ctx.fillStyle = "#ffffff";
    ctx.font = "bold 16px 'Segoe UI', system-ui, sans-serif";
    ctx.fillText("ÖNCESİ", x + 36, y + 78);
    ctx.fillText("SONRASI", x + 44 + imgW, y + 78);
  }

  const sideX = gridLeft + 3 * (cellW + gap) + 12, sideY = gridTop;
  const sideW = W - sideX - 48, sideH = 2 * cellH + gap;
  ctx.fillStyle = "#ffffff";
  ctx.strokeStyle = "#dde3e6";
  ctx.beginPath();
  ctx.roundRect(sideX, sideY, sideW, sideH, 14);
  ctx.fill();
  ctx.stroke();

  ctx.fillStyle = "#17252b";
  ctx.font = "bold 26px 'Segoe UI', system-ui, sans-serif";
  ctx.fillText("Uygulanan Değişiklikler", sideX + 24, sideY + 46);

  let rowY = sideY + 106;
  for (const t of tools || []) {
    const val = Number(values[t.id] || 0);
    const active = Math.abs(val) > 0.04;
    ctx.fillStyle = active ? "#e3f1f1" : "#f8fafa";
    ctx.beginPath();
    ctx.roundRect(sideX + 20, rowY - 28, sideW - 40, 54, 8);
    ctx.fill();

    ctx.fillStyle = active ? "#17252b" : "#5d6b71";
    ctx.font = active ? "600 20px 'Segoe UI', system-ui, sans-serif" : "500 19px 'Segoe UI', system-ui, sans-serif";
    ctx.fillText(t.name, sideX + 34, rowY + 4);

    const sign = val > 0 ? "+" : "";
    const txt = `${sign}${val.toFixed(1)} ${t.unit}`;
    ctx.fillStyle = active ? "#0f6e73" : "#7c8b91";
    ctx.font = "bold 21px 'Segoe UI', system-ui, sans-serif";
    const tw = ctx.measureText(txt).width;
    ctx.fillText(txt, sideX + sideW - 34 - tw, rowY + 4);
    rowY += 68;
  }

  ctx.fillStyle = "#5d6b71";
  ctx.font = "500 19px 'Segoe UI', system-ui, sans-serif";
  ctx.fillText("Bu uygulama görsel simülasyon amaçlıdır; cerrahi sonuç garantisi vermez.", 52, H - 38);

  const dataUrl = canvas.toDataURL("image/png");
  if (asPdf) {
    const win = window.open("", "_blank");
    if (!win) throw new Error("Açılır pencere engellendi; PNG pafta olarak indirebilirsiniz.");
    win.document.write(`<!doctype html><html lang="tr"><head><meta charset="utf-8"><title>Klinik Pafta</title>
      <style>@page{size:landscape;margin:8mm}body{margin:0;background:#f4f6f7;display:grid;place-items:center;min-height:100vh}img{max-width:100%;max-height:98vh;object-fit:contain}</style>
      </head><body><img src="${dataUrl}" alt="Pafta"><script>window.onload=()=>setTimeout(()=>window.print(),250)</script></body></html>`);
    win.document.close();
    return;
  }

  const res = await fetch(dataUrl);
  const a = document.createElement("a");
  a.href = URL.createObjectURL(await res.blob());
  a.download = "burun_6_gorunum_pafta.png";
  a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 2000);
}

let modalEl = null;
export function openPhotoCompareModal({ viewer, previews }) {
  if (!modalEl) {
    modalEl = document.createElement("div");
    modalEl.className = "modal-backdrop hidden";
    modalEl.innerHTML = `
      <div class="modal-card">
        <div class="modal-head">
          <div>
            <h3>Fotoğrafla Benzerlik ve Önce / Sonra Karşılaştırma</h3>
            <p>Gerçek fotoğrafı 3D modelin aynı açısıyla yan yana ve bindirmeli kontrol edin</p>
          </div>
          <button type="button" id="pc-close">✕</button>
        </div>
        <div class="modal-controls">
          <div class="seg" id="pc-angles">
            <button data-a="front" class="on">Ön</button>
            <button data-a="right45">Sağ 45°</button>
            <button data-a="left45">Sol 45°</button>
            <button data-a="right90">Sağ 90°</button>
            <button data-a="left90">Sol 90°</button>
          </div>
          <label class="pc-op">Bindirme: <b id="pc-op-val">%0</b> <input type="range" id="pc-op" min="0" max="100" value="0"></label>
        </div>
        <div class="pc-grid">
          <div class="pc-col"><span class="pc-tag">GERÇEK FOTOĞRAF</span><div class="pc-box" id="pc-photo"></div></div>
          <div class="pc-col"><span class="pc-tag">3D ÖNCESİ</span><div class="pc-box" id="pc-before"></div></div>
          <div class="pc-col is-after"><span class="pc-tag">3D SONRASI</span><div class="pc-box" id="pc-after"></div></div>
        </div>
      </div>`;
    document.body.appendChild(modalEl);
    modalEl.addEventListener("click", (e) => { if (e.target === modalEl) modalEl.classList.add("hidden"); });
    modalEl.querySelector("#pc-close").addEventListener("click", () => modalEl.classList.add("hidden"));
  }

  let angle = "front";
  let op = 0;

  const draw = () => {
    const photoUrl = previews[angle];
    modalEl.querySelector("#pc-photo").innerHTML = photoUrl
      ? `<img src="${photoUrl}" alt="Gerçek fotoğraf">`
      : `<div class="pc-empty">Bu açı için fotoğraf yüklenmedi</div>`;
    // fotoğraf modele hizalandıysa o fotoğrafın kamerasıyla çiz (bindirme birebir oturur)
    const pc = photoUrl ? viewer.meta?.cameras?.[angle] : null;
    const pair = viewer.capturePair(angle, 420, 480, pc);
    const ov = photoUrl ? `<img src="${photoUrl}" class="pc-ov" style="opacity:${op / 100}" alt="">` : "";
    modalEl.querySelector("#pc-before").innerHTML = `<img src="${pair.beforeUrl}" alt="Öncesi">${ov}`;
    modalEl.querySelector("#pc-after").innerHTML = `<img src="${pair.afterUrl}" alt="Sonrası">${ov}`;
  };

  modalEl.querySelectorAll("#pc-angles button").forEach((b) => {
    b.onclick = () => {
      angle = b.dataset.a;
      modalEl.querySelectorAll("#pc-angles button").forEach((x) => x.classList.toggle("on", x === b));
      draw();
    };
  });
  modalEl.querySelector("#pc-op").oninput = (e) => {
    op = Number(e.target.value);
    modalEl.querySelector("#pc-op-val").textContent = `%${op}`;
    modalEl.querySelectorAll(".pc-ov").forEach((im) => (im.style.opacity = String(op / 100)));
  };

  modalEl.classList.remove("hidden");
  draw();
}
