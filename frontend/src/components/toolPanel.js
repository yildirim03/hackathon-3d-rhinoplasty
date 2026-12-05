// Sahibi: feature/frontend (K4). Slider'lar shared/nose_tools.json'dan üretilir.
export function createToolPanel(host, tools, { onChange, onSelect }) {
  const values = Object.fromEntries(tools.map((t) => [t.key, 0]));
  const history = [];
  const fmt = (t, v) => `${v > 0 ? '+' : ''}${Number(v).toFixed(t.step < 1 ? 1 : 0)} ${t.unit === 'deg' ? '°' : t.unit}`;

  host.innerHTML = tools.map((t) => `
    <div class="tool ${t.level}">
      <label for="t-${t.key}">${t.label}<output id="o-${t.key}">${fmt(t, 0)}</output></label>
      <input id="t-${t.key}" type="range" min="${t.min}" max="${t.max}" step="${t.step}" value="0">
    </div>`).join('');

  for (const t of tools) {
    const input = host.querySelector(`#t-${t.key}`);
    const out = host.querySelector(`#o-${t.key}`);
    input.addEventListener('pointerdown', () => { history.push({ ...values }); onSelect?.(t); });
    input.addEventListener('keydown', () => { history.push({ ...values }); onSelect?.(t); });
    input.addEventListener('input', () => {
      values[t.key] = Number(input.value);
      out.textContent = fmt(t, values[t.key]);
      onChange(values);
    });
  }

  function set(next) {
    for (const t of tools) {
      values[t.key] = next[t.key] ?? 0;
      host.querySelector(`#t-${t.key}`).value = values[t.key];
      host.querySelector(`#o-${t.key}`).textContent = fmt(t, values[t.key]);
    }
    onChange(values);
  }

  return {
    values,
    undo() { if (history.length) set(history.pop()); },
    reset() { history.push({ ...values }); set({}); },
  };
}
