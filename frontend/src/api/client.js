// Sözleşme: shared/CONTRACT.md
export async function health() {
  const r = await fetch('/api/health');
  return r.json();
}

export async function template() {
  const r = await fetch('/api/template');
  return r.json();
}

export async function fetchLandmarks(url) {
  if (!url) return null;
  try {
    const r = await fetch(url);
    if (!r.ok) return null;
    return await r.json();
  } catch {
    return null;
  }
}

export async function reconstruct(files, person = 'p1', pipeline = 'v2') {
  const fd = new FormData();
  for (const f of files) {
    if (f.type.startsWith('video/')) fd.append('video', f);
    else fd.append('images', f);
  }
  fd.append('person', person);
  fd.append('pipeline', pipeline);
  const r = await fetch('/api/reconstruct', { method: 'POST', body: fd });
  const body = await r.json();
  if (!r.ok) {
    const list = Array.isArray(body.detail) ? body.detail : [{ message: String(body.detail) }];
    throw Object.assign(new Error(list.map((d) => d.message).join(' ')), { warnings: list });
  }
  return body;
}
