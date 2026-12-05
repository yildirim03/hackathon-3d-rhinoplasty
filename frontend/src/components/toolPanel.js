// Sahibi: feature/frontend (K4). Slider'lar shared/nose_tools.json'dan üretilir.
export function createToolPanel(host, tools, { onChange, onSelect }) {
  const values = Object.fromEntries(tools.map((t) => [t.key, 0]));
  const history = [];
  const redoStack = [];
  let activeTab = 'core';

  const fmt = (t, v) => {
    const num = Number(v);
    const sign = num > 0.04 ? '+' : '';
    const unit = t.unit === 'deg' ? '°' : t.unit === '%' ? '%' : ' mm';
    return `${sign}${num.toFixed(t.step < 1 ? 1 : 0)}${unit}`;
  };

  function render() {
    const filtered = activeTab === 'all' ? tools : tools.filter((t) => t.level === activeTab);
    host.innerHTML = `
      <div class="tool-tabs" role="tablist">
        <button type="button" data-tab="core" class="${activeTab === 'core' ? 'active' : ''}">Temel (6)</button>
        <button type="button" data-tab="extra" class="${activeTab === 'extra' ? 'active' : ''}">Ek (6)</button>
        <button type="button" data-tab="all" class="${activeTab === 'all' ? 'active' : ''}">Tümü (12)</button>
      </div>
      <div class="tool-list">
        ${filtered
          .map((t) => {
            const val = values[t.key] ?? 0;
            const zeroPct = ((0 - t.min) / (t.max - t.min)) * 100;
            return `
            <div class="tool ${t.level} ${Math.abs(val) > 0.04 ? 'edited' : ''}" data-key="${t.key}">
              <div class="tool-head">
                <label for="t-${t.key}">${t.label}</label>
                <div class="tool-right">
                  <output id="o-${t.key}">${fmt(t, val)}</output>
                  <button type="button" class="mini-reset" data-reset="${t.key}" title="Sıfırla" ${Math.abs(val) <= 0.04 ? 'hidden' : ''}>↺</button>
                </div>
              </div>
              <div class="slider-wrap">
                ${t.min < 0 ? `<span class="zero-tick" style="left:${zeroPct}%"></span>` : ''}
                <input id="t-${t.key}" type="range" min="${t.min}" max="${t.max}" step="${t.step}" value="${val}">
              </div>
              <div class="tool-bounds">
                <span>${t.min}${t.unit === 'deg' ? '°' : t.unit === '%' ? '%' : ' mm'}</span>
                <span>+${t.max}${t.unit === 'deg' ? '°' : t.unit === '%' ? '%' : ' mm'}</span>
              </div>
            </div>`;
          })
          .join('')}
      </div>
    `;

    host.querySelectorAll('.tool-tabs button').forEach((btn) => {
      btn.addEventListener('click', () => {
        activeTab = btn.dataset.tab;
        render();
      });
    });

    for (const t of filtered) {
      const card = host.querySelector(`.tool[data-key="${t.key}"]`);
      const input = host.querySelector(`#t-${t.key}`);
      const out = host.querySelector(`#o-${t.key}`);
      const resetBtn = host.querySelector(`[data-reset="${t.key}"]`);

      card.addEventListener('click', () => onSelect?.(t));

      const snapBefore = () => {
        history.push({ ...values });
        redoStack.length = 0;
        onSelect?.(t);
      };
      input.addEventListener('pointerdown', snapBefore);
      input.addEventListener('keydown', snapBefore);

      input.addEventListener('input', () => {
        values[t.key] = Number(input.value);
        out.textContent = fmt(t, values[t.key]);
        const edited = Math.abs(values[t.key]) > 0.04;
        card.classList.toggle('edited', edited);
        if (resetBtn) resetBtn.hidden = !edited;
        onChange(values);
      });

      resetBtn?.addEventListener('click', (e) => {
        e.stopPropagation();
        history.push({ ...values });
        redoStack.length = 0;
        values[t.key] = 0;
        input.value = '0';
        out.textContent = fmt(t, 0);
        card.classList.remove('edited');
        resetBtn.hidden = true;
        onChange(values);
      });
    }
  }

  function set(next, pushToHistory = false) {
    if (pushToHistory) {
      history.push({ ...values });
      redoStack.length = 0;
    }
    for (const t of tools) {
      values[t.key] = next[t.key] ?? 0;
    }
    render();
    onChange(values);
  }

  render();

  return {
    values,
    undo() {
      if (!history.length) return;
      redoStack.push({ ...values });
      set(history.pop(), false);
    },
    redo() {
      if (!redoStack.length) return;
      history.push({ ...values });
      set(redoStack.pop(), false);
    },
    reset() {
      const hasAny = Object.values(values).some((v) => Math.abs(v) > 0.04);
      if (hasAny) {
        history.push({ ...values });
        redoStack.length = 0;
      }
      set({}, false);
    },
  };
}
