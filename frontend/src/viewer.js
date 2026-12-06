import * as THREE from "three";
import { OrbitControls } from "three/examples/jsm/controls/OrbitControls.js";
import { GLTFLoader } from "three/examples/jsm/loaders/GLTFLoader.js";
import { GLTFExporter } from "three/examples/jsm/exporters/GLTFExporter.js";
import {
  createSkinAppearance,
  createSkinMaterial,
  applyMaterialPreset,
  disposeBumpCache,
  readBeforeTextureRunId,
  resolveSkinPreset,
} from "./skinAppearance.js";

// FLAME çerçevesi: y yukarı, yüz +z'ye bakar, +x kişinin solu.
// Telefon fotoğrafı yüze ~40-45 cm'den çekilir; görüntüleyici de aynı mesafeden baksın (78 cm + dar açı yüzü
// fotoğraftakinden geniş ve basık gösteriyordu). Kadraj aynı kalsın diye görüş açısı buna göre.
const D = 0.52;
const FOV = 35;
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
    this.renderer.toneMapping = THREE.NeutralToneMapping;
    this.renderer.toneMappingExposure = 0.98;
    this.scene = new THREE.Scene();

    this.camera = new THREE.PerspectiveCamera(FOV, 1, 0.01, 10);
    this.target = new THREE.Vector3(0, -0.005, 0.02);
    this.controls = new OrbitControls(this.camera, canvas);
    this.controls.target.copy(this.target);
    this.controls.enableDamping = true;
    this.controls.minDistance = 0.2;
    this.controls.maxDistance = 1.5;
    this.mode = "after";
    this.studioTheme = "light";
    this.appearance = createSkinAppearance(this.renderer, this.scene, canvas.parentElement, (id) => this.setSkinPreset(id));
    this.hemiLight = this.appearance.lights.hemi;
    this.headlight = this.appearance.lights.key;
    this.fillLight = this.appearance.lights.fill;
    this.rimLight = this.appearance.lights.rim;
    this.skinPreset = this.appearance.initialPreset;
    this.appearance.applyScene(this.skinPreset, this.studioTheme);
    this._baseTex = null;
    this._bumpCache = null;
    this._beforeTex = null;
    this._beforeBumpCache = null;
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

  async load(glbUrl, meta, { useBeforeTex = false } = {}) {
    const gltf = await new GLTFLoader().loadAsync(glbUrl);
    let src = null;
    gltf.scene.traverse((o) => { if (o.isMesh && !src) src = o; });
    const g = src.geometry;
    const tex = src.material.map;
    tex.colorSpace = THREE.SRGBColorSpace;
    tex.anisotropy = 8;
    tex.generateMipmaps = true;
    tex.minFilter = THREE.LinearMipmapLinearFilter;
    if (!this._regionPbrTex) {
      try {
        const rp = await new THREE.TextureLoader().loadAsync("/api/assets/region-pbr.png");
        rp.flipY = tex.flipY;
        rp.colorSpace = THREE.NoColorSpace;
        rp.minFilter = THREE.LinearMipmapLinearFilter;
        rp.generateMipmaps = true;
        this._regionPbrTex = rp;
      } catch {
        this._regionPbrTex = null;
      }
    }
    const nextBumpCache = {};
    const mat = createSkinMaterial(tex, this.skinPreset, nextBumpCache, this._regionPbrTex);
    const matAfter = mat.clone();
    let beforeTex = null;
    let nextBeforeBumpCache = null;
    const beforeRunId = useBeforeTex ? readBeforeTextureRunId(meta?.id) : null;
    if (beforeRunId) {
      try {
        beforeTex = await new THREE.TextureLoader().loadAsync(`/api/runs/${beforeRunId}/texture.jpg`);
        beforeTex.flipY = tex.flipY;
        beforeTex.colorSpace = THREE.SRGBColorSpace;
        beforeTex.anisotropy = 8;
        beforeTex.generateMipmaps = true;
        beforeTex.minFilter = THREE.LinearMipmapLinearFilter;
        nextBeforeBumpCache = {};
        mat.map = beforeTex;
        applyMaterialPreset(mat, beforeTex, this.skinPreset, nextBeforeBumpCache, this._regionPbrTex);
      } catch {
        beforeTex = null;
        nextBeforeBumpCache = null;
      }
    }
    this.showDiffMap = false;
    src.material.dispose(); // dokusu yeni malzemeye geçti
    if (this.before) {
      // önceki modelin GPU kaynaklarını bırak
      this.scene.remove(this.before, this.after);
      this.before.geometry.dispose();
      this.after.geometry.dispose();
      this.after.material.map?.dispose();
      if (this._beforeTex && this._beforeTex !== this._baseTex) {
        this._beforeTex.dispose();
      }
      disposeBumpCache(this._bumpCache);
      disposeBumpCache(this._beforeBumpCache);
      this.before.material.dispose();
      this.after.material.dispose();
    }
    this._baseTex = tex;
    this._bumpCache = nextBumpCache;
    this._beforeTex = beforeTex;
    this._beforeBumpCache = nextBeforeBumpCache;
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
    this._setHeadTilt(meta.cameras?.front);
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

  /** FLAME şablonu başı kendi "düz" duruşunda tutar; kişi ise fotoğraflarda başını birkaç derece önde/arkada
   * tutmuş olabilir. Hazır görünümleri ön fotoğraftaki baş eğimine göre döndürürüz: profil, kişinin fotoğraftaki
   * duruşuyla aynı görünür (yoksa sarkık burun ucu kalkık görünür). Model ve araçlar FLAME çerçevesinde kalır. */
  _setHeadTilt(front) {
    let a = 0;
    if (front?.R) {
      const toCam = -front.R[2][1]; // kameranın yön vektörünün y bileşeni (+: kamera yukarıdan bakıyor)
      a = Math.max(-deg(15), Math.min(deg(15), Math.asin(Math.max(-1, Math.min(1, toCam)))));
    }
    this.headTilt = a;
    this.viewQ = new THREE.Quaternion().setFromAxisAngle(new THREE.Vector3(1, 0, 0), -a);
    this.camera.up.set(0, 1, 0).applyQuaternion(this.viewQ);
    this.controls._quat?.setFromUnitVectors(this.camera.up, new THREE.Vector3(0, 1, 0));
    if (this.controls._quatInverse) this.controls._quatInverse.copy(this.controls._quat).invert();
  }

  _viewDir(v) {
    const d = new THREE.Vector3(...v.dir).normalize();
    return this.viewQ ? d.applyQuaternion(this.viewQ) : d;
  }

  setView(id, animate = true) {
    const v = VIEWS.find((x) => x.id === id) || VIEWS[0];
    this.viewId = v.id;
    const to = this._viewDir(v).multiplyScalar(D).add(this.target);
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

  setSkinPreset(presetId) {
    this.skinPreset = resolveSkinPreset(presetId);
    this.appearance.applyScene(this.skinPreset, this.studioTheme);
    if (this.before && this.after && this._baseTex) {
      const bTex = this._beforeTex || this._baseTex;
      const bCache = this._beforeTex ? this._beforeBumpCache : this._bumpCache;
      applyMaterialPreset(this.before.material, bTex, this.skinPreset, bCache, this._regionPbrTex);
      applyMaterialPreset(this.after.material, this._baseTex, this.skinPreset, this._bumpCache, this._regionPbrTex);
    }
    this._updateLightsForCamera();
    this.dirty = true;
    return this.skinPreset;
  }

  getSkinPreset() {
    return this.skinPreset;
  }

  setStudioTheme(theme) {
    this.studioTheme = theme === "light" ? "light" : "dark";
    this.appearance.applyScene(this.skinPreset, this.studioTheme);
    this.dirty = true;
  }

  setMode(mode) { this.mode = mode; this.dirty = true; }

  _updateLightsForCamera() {
    this.appearance.positionLights(this.camera.position, this.camera.up, this.target, this.skinPreset);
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

  /** Arka ucun o fotoğraf için çözdüğü kamerayla (aynı mesafe, açı, odak, perspektif) Three kamerası. */
  _photoCamera(pc, w, h) {
    const R = pc.R, t = pc.t;
    const cam = new THREE.PerspectiveCamera(24, w / h, 0.01, 10);
    // OpenCV kamerası (x sağ, y aşağı, z ileri) -> Three (y yukarı, -z ileri)
    const m = new THREE.Matrix4().set(
      R[0][0], -R[1][0], -R[2][0], 0,
      R[0][1], -R[1][1], -R[2][1], 0,
      R[0][2], -R[1][2], -R[2][2], 0,
      0, 0, 0, 1);
    cam.quaternion.setFromRotationMatrix(m);
    cam.position.set(
      -(R[0][0] * t[0] + R[1][0] * t[1] + R[2][0] * t[2]),
      -(R[0][1] * t[0] + R[1][1] * t[1] + R[2][1] * t[2]),
      -(R[0][2] * t[0] + R[1][2] * t[1] + R[2][2] * t[2]));
    cam.up.set(-R[1][0], -R[1][1], -R[1][2]);
    cam.updateMatrixWorld();
    const W = pc.W, H = pc.H, f = pc.f, n = 0.01, fa = 10;
    cam.projectionMatrix.set(
      2 * f / W, 0, 1 - 2 * pc.cx / W, 0,
      0, 2 * f / H, 2 * pc.cy / H - 1, 0,
      0, 0, -(fa + n) / (fa - n), -2 * fa * n / (fa - n),
      0, 0, -1, 0);
    cam.projectionMatrixInverse.copy(cam.projectionMatrix).invert();
    return cam;
  }

  /** photoCam verilirse (meta.cameras[görünüm]) model fotoğrafın kendi kamerasıyla çizilir: bindirme birebir oturur. */
  capturePair(viewId, w = 380, h = 440, photoCam = null) {
    const v = VIEWS.find((x) => x.id === viewId) || VIEWS[0];
    let cam;
    if (photoCam?.R) {
      w = Math.round(h * photoCam.W / photoCam.H);
      cam = this._photoCamera(photoCam, w, h);
    } else {
      cam = new THREE.PerspectiveCamera(FOV, w / h, 0.01, 10);
      cam.position.copy(this._viewDir(v).multiplyScalar(D).add(this.target));
      cam.up.copy(this.camera.up);
      cam.lookAt(this.target);
      cam.updateMatrixWorld();
    }

    const r = this.renderer;
    const prevPR = r.getPixelRatio();
    const prevLight = this.headlight.position.clone();
    const prevFill = this.fillLight.position.clone();
    const prevRim = this.rimLight.position.clone();
    const prevBeforeVis = this.before.visible;
    const prevAfterVis = this.after.visible;

    this.appearance.positionLights(cam.position, cam.up, this.target, this.skinPreset);

    r.setScissorTest(false);
    r.setPixelRatio(1);
    r.setSize(w, h, false);
    r.setViewport(0, 0, w, h);
    r.setClearColor(this.studioTheme === "dark" ? 0x1d1e20 : 0xefeee9, 1);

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
      map: this.after.material.map,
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
