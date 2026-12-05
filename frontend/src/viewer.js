import * as THREE from "three";
import { OrbitControls } from "three/examples/jsm/controls/OrbitControls.js";
import { GLTFLoader } from "three/examples/jsm/loaders/GLTFLoader.js";
import { GLTFExporter } from "three/examples/jsm/exporters/GLTFExporter.js";
import { RoomEnvironment } from "three/examples/jsm/environments/RoomEnvironment.js";

// FLAME çerçevesi: y yukarı, yüz +z'ye bakar, +x kişinin solu.
const D = 0.78;
const deg = (a) => (a * Math.PI) / 180;
export const VIEWS = [
  { id: "front", label: "Ön", dir: [0, 0, 1] },
  { id: "right45", label: "Sağ 45°", dir: [-Math.sin(deg(45)), 0, Math.cos(deg(45))] },
  { id: "right90", label: "Sağ profil", dir: [-1, 0, 0] },
  { id: "left45", label: "Sol 45°", dir: [Math.sin(deg(45)), 0, Math.cos(deg(45))] },
  { id: "left90", label: "Sol profil", dir: [1, 0, 0] },
  { id: "basal", label: "Alt", dir: [0, -Math.sin(deg(42)), Math.cos(deg(42))] },
];
// Aracın referans görünümü -> kamera
export const TOOL_VIEW = { profil: "right90", on: "front", alt: "basal", capraz: "right45" };

export class Viewer {
  constructor(canvas) {
    this.canvas = canvas;
    this.renderer = new THREE.WebGLRenderer({ canvas, antialias: true, alpha: true, preserveDrawingBuffer: true });
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    this.renderer.outputColorSpace = THREE.SRGBColorSpace;
    this.renderer.toneMapping = THREE.ACESFilmicToneMapping;
    this.renderer.toneMappingExposure = 1.02;
    this.scene = new THREE.Scene();

    // Stüdyo IBL ortam yansıması (film kalitesinde gerçekçi deri ve göz derinliği)
    const pmrem = new THREE.PMREMGenerator(this.renderer);
    const env = new RoomEnvironment();
    this._envRT = pmrem.fromScene(env, 0.04);
    env.dispose();
    pmrem.dispose();
    this.scene.environment = this._envRT.texture;
    this.scene.environmentIntensity = 0.55;
    this.camera = new THREE.PerspectiveCamera(24, 1, 0.01, 10);
    this.target = new THREE.Vector3(0, -0.005, 0.02);
    this.controls = new OrbitControls(this.camera, canvas);
    this.controls.target.copy(this.target);
    this.controls.enableDamping = true;
    this.controls.minDistance = 0.2;
    this.controls.maxDistance = 1.5;
    // 3 noktalı sinematik stüdyo ışığı: dengeli ortam + sıcak Key + serin Fill + arka kenar Rim
    this.scene.add(new THREE.HemisphereLight(0xffffff, 0x9aa6b2, 1.15));
    this.headlight = new THREE.DirectionalLight(0xfff8f0, 1.15);
    this.fillLight = new THREE.DirectionalLight(0xe8f1ff, 0.48);
    this.rimLight = new THREE.DirectionalLight(0xdbeafe, 0.85);
    this.scene.add(this.headlight, this.fillLight, this.rimLight);
    this.mode = "after";
    this.studioTheme = "dark";
    this.split = 0.5;
    this.tween = null;
    this.showDiffMap = false;
    this.onDiffStats = null;
    this.onRender = null;
    // Yalnız bir şey değiştiğinde çiz: GPU'yu arka uçtaki oturtmayla boşuna paylaşmayalım.
    this.dirty = true;
    this.controls.addEventListener("change", () => (this.dirty = true));
    this.setView("front", false);
    new ResizeObserver(() => this.resize()).observe(canvas.parentElement);
    this.resize();
    const loop = (t) => {
      this._tick(t);
      requestAnimationFrame(loop);
    };
    requestAnimationFrame(loop);
  }

  invalidate() { this.dirty = true; }

  resize() {
    const p = this.canvas.parentElement;
    this.renderer.setSize(p.clientWidth, p.clientHeight, false);
    this.w = p.clientWidth;
    this.h = p.clientHeight;
    this.dirty = true;
  }

  async load(glbUrl, meta) {
    const gltf = await new GLTFLoader().loadAsync(glbUrl);
    let src = null;
    gltf.scene.traverse((o) => { if (o.isMesh && !src) src = o; });
    const g = src.geometry;
    const tex = src.material.map;
    tex.colorSpace = THREE.SRGBColorSpace;
    tex.anisotropy = 8;
    tex.generateMipmaps = true;
    tex.minFilter = THREE.LinearMipmapLinearFilter;
    const bumpTex = this._buildMicroBumpTexture(tex);
    // Ten: IBL + hafif clearcoat nem parıltısı + mikro-bump gözenek/kaş/sakal derinliği + kadife sheen
    const mat = new THREE.MeshPhysicalMaterial({
      map: tex,
      bumpMap: bumpTex,
      bumpScale: bumpTex ? 0.00075 : 0,
      roughness: 0.58,
      metalness: 0,
      specularIntensity: 0.42,
      clearcoat: 0.06,
      clearcoatRoughness: 0.42,
      sheen: 0.38,
      sheenRoughness: 0.78,
      sheenColor: new THREE.Color(0xffd9c7),
    });
    const matAfter = mat.clone();
    this.showDiffMap = false;
    src.material.dispose(); // dokusu yeni malzemeye geçti
    if (this.before) {
      // önceki modelin GPU kaynaklarını bırak
      this.scene.remove(this.before, this.after);
      this.before.geometry.dispose();
      this.after.geometry.dispose();
      this.before.material.map?.dispose();
      this.before.material.bumpMap?.dispose();
      this.before.material.dispose();
      this.after.material.dispose();
    }
    this.meta = meta;
    this.vmap = Int32Array.from(meta.vmap);
    this.nFlame = this.vmap.reduce((m, v) => Math.max(m, v), 0) + 1;
    this.base = Float32Array.from(g.attributes.position.array);
    const gb = g.clone();
    const ga = g.clone();
    g.dispose(); // yüklenen özgün geometri yalnız kopyalamak için kullanılıyor
    this.before = new THREE.Mesh(gb, mat);
    this.after = new THREE.Mesh(ga, matAfter);
    this._smoothNormals(gb);
    this._smoothNormals(ga);
    this.scene.add(this.before, this.after);
    // araç ağırlıklarını GLB köşelerine taşı
    this.tools = meta.tools.map((t) => {
      const wF = new Float32Array(this.nFlame);
      t.idx.forEach((k, j) => (wF[k] = t.w[j]));
      const idx = [], w = [];
      for (let i = 0; i < this.vmap.length; i++) {
        const ww = wF[this.vmap[i]];
        if (ww > 0) { idx.push(i); w.push(ww); }
      }
      return { ...t, gidx: Int32Array.from(idx), gw: Float32Array.from(w) };
    });
    const k = meta.keypoints;
    this.midX = k.tip[0];
    // kafa merkezine yakın hedef: tüm görünümlerde kafa kadraja sığar, burun ortaya yakın kalır
    this.target.set(0, k.tip[1] + 0.025, k.tip[2] - 0.075);
    this.controls.target.copy(this.target);
    this.setView("front", false);
  }

  _smoothNormals(geom) {
    // atlas dikişlerinde çoğaltılmış köşelerin normallerini FLAME köşesine göre ortala
    geom.computeVertexNormals();
    const n = geom.attributes.normal.array;
    const acc = new Float32Array(this.nFlame * 3);
    for (let i = 0; i < this.vmap.length; i++) {
      const f = this.vmap[i] * 3;
      acc[f] += n[i * 3]; acc[f + 1] += n[i * 3 + 1]; acc[f + 2] += n[i * 3 + 2];
    }
    for (let i = 0; i < this.vmap.length; i++) {
      const f = this.vmap[i] * 3;
      const l = Math.hypot(acc[f], acc[f + 1], acc[f + 2]) || 1;
      n[i * 3] = acc[f] / l; n[i * 3 + 1] = acc[f + 1] / l; n[i * 3 + 2] = acc[f + 2] / l;
    }
    geom.attributes.normal.needsUpdate = true;
  }

  /** values: {toolId: değer}. Değişiklik yalnız "sonrası" modeline uygulanır. */
  apply(values) {
    const pos = this.after.geometry.attributes.position;
    const p = pos.array;
    p.set(this.base);
    for (const t of this.tools) {
      const v = values[t.id] || 0;
      if (!v || t.kind === "rotate") continue;
      const m = v * 0.001;
      if (t.kind === "translate") {
        const [dx, dy, dz] = t.dir;
        for (let j = 0; j < t.gidx.length; j++) {
          const i = t.gidx[j] * 3, w = t.gw[j] * m;
          p[i] += w * dx; p[i + 1] += w * dy; p[i + 2] += w * dz;
        }
      } else if (t.kind === "lateral") {
        const mx = t.mid_x !== undefined ? t.mid_x : this.midX;
        for (let j = 0; j < t.gidx.length; j++) {
          const i = t.gidx[j] * 3;
          p[i] += Math.sign(this.base[i] - mx) * t.gw[j] * m * 0.5;
        }
      }
    }
    for (const t of this.tools) {
      const v = values[t.id] || 0;
      if (!v || t.kind !== "rotate") continue;
      const [px, py, pz] = t.pivot;
      for (let j = 0; j < t.gidx.length; j++) {
        const i = t.gidx[j] * 3;
        const a = -deg(v) * t.gw[j]; // + değer: uç yukarı kalkar
        const c = Math.cos(a), s = Math.sin(a);
        const y = p[i + 1] - py, z = p[i + 2] - pz;
        p[i + 1] = py + y * c - z * s;
        p[i + 2] = pz + y * s + z * c;
      }
    }
    pos.needsUpdate = true;
    this._smoothNormals(this.after.geometry);
    this.after.geometry.computeBoundingSphere();
    this._updateDiffMap();
    this.dirty = true;
  }

  setDiffMap(enabled) {
    this.showDiffMap = Boolean(enabled);
    this._updateDiffMap();
    this.dirty = true;
  }

  _updateDiffMap() {
    if (!this.before || !this.after) return;
    const ga = this.after.geometry;
    const p = ga.attributes.position.array;
    const bn = this.before.geometry.attributes.normal?.array;
    const n = p.length / 3;
    let col = ga.getAttribute("color");
    if (!col) {
      col = new THREE.BufferAttribute(new Float32Array(n * 3), 3);
      ga.setAttribute("color", col);
    }
    const c = col.array;
    let maxAbsMm = 0;
    for (let i = 0; i < n; i++) {
      const ix = i * 3;
      const dx = p[ix] - this.base[ix], dy = p[ix + 1] - this.base[ix + 1], dz = p[ix + 2] - this.base[ix + 2];
      const mm = Math.hypot(dx, dy, dz) * 1000.0;
      if (mm > maxAbsMm) maxAbsMm = mm;
      if (!this.showDiffMap) { c[ix] = c[ix + 1] = c[ix + 2] = 1; continue; }
      const signed = bn && (dx * bn[ix] + dy * bn[ix + 1] + dz * bn[ix + 2]) < 0 ? -mm : mm;
      if (mm < 0.03) { c[ix] = 0.9; c[ix + 1] = 0.92; c[ix + 2] = 0.94; }
      else if (signed >= 0) {
        const t = Math.min(1, signed / 4.0);
        c[ix] = 1; c[ix + 1] = 0.88 - 0.68 * t; c[ix + 2] = 0.84 - 0.72 * t;
      } else {
        const t = Math.min(1, Math.abs(signed) / 4.0);
        c[ix] = 0.88 - 0.75 * t; c[ix + 1] = 0.9 - 0.38 * t; c[ix + 2] = 1;
      }
    }
    col.needsUpdate = true;
    if (this.after.material.vertexColors !== this.showDiffMap) {
      this.after.material.vertexColors = this.showDiffMap;
      this.after.material.needsUpdate = true;
    }
    this.onDiffStats?.({ maxAbsMm: Number(maxAbsMm.toFixed(2)) });
  }

  setView(id, animate = true) {
    const v = VIEWS.find((x) => x.id === id) || VIEWS[0];
    this.viewId = v.id;
    const to = new THREE.Vector3(...v.dir).normalize().multiplyScalar(D).add(this.target);
    if (!animate) {
      this.camera.position.copy(to);
      this.controls.target.copy(this.target);
      this.controls.update();
      this.dirty = true;
      return;
    }
    this.tween = { from: this.camera.position.clone(), to, t0: performance.now(), dur: 450,
                   tfrom: this.controls.target.clone() };
  }

  _buildMicroBumpTexture(tex) {
    const img = tex?.image;
    if (!img) return null;
    try {
      const sz = 512;
      const c = document.createElement("canvas");
      c.width = sz;
      c.height = sz;
      const ctx = c.getContext("2d", { willReadFrequently: true });
      ctx.drawImage(img, 0, 0, sz, sz);
      const id = ctx.getImageData(0, 0, sz, sz);
      const d = id.data;
      const luma = new Float32Array(sz * sz);
      for (let i = 0; i < luma.length; i++) {
        luma[i] = 0.299 * d[i * 4] + 0.587 * d[i * 4 + 1] + 0.114 * d[i * 4 + 2];
      }
      // 3x3 yüksek-frekans kabartma: gözenek, kaş ve sakal derinliğini çıkarır
      for (let y = 1; y < sz - 1; y++) {
        for (let x = 1; x < sz - 1; x++) {
          const i = y * sz + x;
          const avg = (luma[i - 1] + luma[i + 1] + luma[i - sz] + luma[i + sz]) * 0.25;
          const hp = Math.max(0, Math.min(255, Math.round(128 + (luma[i] - avg) * 2.2)));
          d[i * 4] = d[i * 4 + 1] = d[i * 4 + 2] = hp;
          d[i * 4 + 3] = 255;
        }
      }
      ctx.putImageData(id, 0, 0);
      const bump = new THREE.CanvasTexture(c);
      bump.flipY = tex.flipY;
      bump.anisotropy = 4;
      bump.needsUpdate = true;
      return bump;
    } catch {
      return null;
    }
  }

  setStudioTheme(theme) {
    this.studioTheme = theme === "light" ? "light" : "dark";
    this.dirty = true;
  }

  setMode(mode) { this.mode = mode; this.dirty = true; }

  _updateLightsForCamera() {
    const dir = this.camera.position.clone().sub(this.target).normalize();
    const right = new THREE.Vector3().crossVectors(this.camera.up, dir).normalize();
    const up = this.camera.up.clone().normalize();
    // Key ışık: hafif sağ-üstten; Fill: karşı yandan; Rim: arka kenardan
    this.headlight.position.copy(this.target).addScaledVector(dir, 0.95).addScaledVector(right, 0.28).addScaledVector(up, 0.34);
    this.fillLight.position.copy(this.target).addScaledVector(dir, 0.75).addScaledVector(right, -0.55).addScaledVector(up, 0.08);
    this.rimLight.position.copy(this.target).addScaledVector(dir, -0.85).addScaledVector(right, -0.32).addScaledVector(up, 0.42);
  }

  _tick(now) {
    if (this.tween) {
      const { from, to, t0, dur, tfrom } = this.tween;
      let k = Math.min((now - t0) / dur, 1);
      k = k < 0.5 ? 2 * k * k : 1 - Math.pow(-2 * k + 2, 2) / 2;
      // küre üzerinde yumuşak geçiş
      const a = from.clone().sub(this.target), b = to.clone().sub(this.target);
      const dir = a.clone().normalize().lerp(b.clone().normalize(), k).normalize();
      const len = a.length() + (b.length() - a.length()) * k;
      this.camera.position.copy(this.target).add(dir.multiplyScalar(len));
      this.controls.target.copy(tfrom).lerp(this.target, k);
      if (k >= 1) this.tween = null;
      this.dirty = true;
    }
    if (this.controls.update()) this.dirty = true;
    if (!this.dirty) return;
    this.dirty = false;
    this._updateLightsForCamera();
    this.render();
  }

  render() {
    const r = this.renderer, w = this.w, h = this.h;
    if (!w || !h) return;
    if (!this.before) { r.setScissorTest(false); r.clear(); return; }
    r.setScissorTest(true);
    r.setClearColor(0x000000, 0);
    if (this.mode === "side") {
      this.camera.aspect = (w / 2) / h;
      this.camera.updateProjectionMatrix();
      for (const [i, mesh] of [[0, this.before], [1, this.after]]) {
        this.before.visible = mesh === this.before;
        this.after.visible = mesh === this.after;
        r.setViewport(i * w / 2, 0, w / 2, h);
        r.setScissor(i * w / 2, 0, w / 2, h);
        r.clear();
        r.render(this.scene, this.camera);
      }
    } else {
      this.camera.aspect = w / h;
      this.camera.updateProjectionMatrix();
      r.setViewport(0, 0, w, h);
      if (this.mode === "curtain") {
        const sx = Math.round(this.split * w);
        this.before.visible = true; this.after.visible = false;
        r.setScissor(0, 0, sx, h); r.clear(); r.render(this.scene, this.camera);
        this.before.visible = false; this.after.visible = true;
        r.setScissor(sx, 0, w - sx, h); r.clear(); r.render(this.scene, this.camera);
      } else {
        this.before.visible = false; this.after.visible = true;
        r.setScissor(0, 0, w, h); r.clear(); r.render(this.scene, this.camera);
      }
    }
    this.onRender?.();
  }

  capturePair(viewId, w = 380, h = 440) {
    const v = VIEWS.find((x) => x.id === viewId) || VIEWS[0];
    const cam = new THREE.PerspectiveCamera(24, w / h, 0.01, 10);
    cam.position.copy(new THREE.Vector3(...v.dir).normalize().multiplyScalar(D).add(this.target));
    cam.lookAt(this.target);
    cam.updateMatrixWorld();

    const r = this.renderer;
    const prevPR = r.getPixelRatio();
    const prevLight = this.headlight.position.clone();
    const prevFill = this.fillLight.position.clone();
    const prevRim = this.rimLight.position.clone();
    const prevBeforeVis = this.before.visible;
    const prevAfterVis = this.after.visible;

    const cdir = cam.position.clone().sub(this.target).normalize();
    const cright = new THREE.Vector3().crossVectors(cam.up, cdir).normalize();
    this.headlight.position.copy(this.target).addScaledVector(cdir, 0.95).addScaledVector(cright, 0.28).addScaledVector(cam.up, 0.34);
    this.fillLight.position.copy(this.target).addScaledVector(cdir, 0.75).addScaledVector(cright, -0.55).addScaledVector(cam.up, 0.08);
    this.rimLight.position.copy(this.target).addScaledVector(cdir, -0.85).addScaledVector(cright, -0.32).addScaledVector(cam.up, 0.42);

    r.setScissorTest(false);
    r.setPixelRatio(1);
    r.setSize(w, h, false);
    r.setViewport(0, 0, w, h);
    r.setClearColor(this.studioTheme === "dark" ? 0x18212b : 0xf4f6f7, 1);

    this.before.visible = true; this.after.visible = false;
    r.clear();
    r.render(this.scene, cam);
    const beforeUrl = r.domElement.toDataURL("image/png");

    this.before.visible = false; this.after.visible = true;
    r.clear();
    r.render(this.scene, cam);
    const afterUrl = r.domElement.toDataURL("image/png");

    r.setPixelRatio(prevPR);
    r.setSize(this.w, this.h, false);
    this.headlight.position.copy(prevLight);
    this.fillLight.position.copy(prevFill);
    this.rimLight.position.copy(prevRim);
    this.before.visible = prevBeforeVis;
    this.after.visible = prevAfterVis;
    r.setClearColor(0x000000, 0);
    this.render();
    return { beforeUrl, afterUrl };
  }

  async exportEdited() {
    const cleanGeo = this.after.geometry.clone();
    cleanGeo.deleteAttribute("color");
    const exportMat = new THREE.MeshStandardMaterial({
      map: this.before.material.map,
      roughness: 0.62,
      metalness: 0,
      vertexColors: false,
    });
    const mesh = new THREE.Mesh(cleanGeo, exportMat);
    const out = await new GLTFExporter().parseAsync(mesh, { binary: true });
    cleanGeo.dispose();
    exportMat.dispose();
    return out;
  }
}
