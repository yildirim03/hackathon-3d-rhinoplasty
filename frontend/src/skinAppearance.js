import * as THREE from "three";
import { RoomEnvironment } from "three/examples/jsm/environments/RoomEnvironment.js";

export const DEFAULT_SKIN_PRESET = "natural";
export const SKIN_PRESET_ORDER = ["natural", "natural-nobump", "legacy"];

const NATURAL_SCENE = {
  // Doğrusal ton eşleme: Neutral eşleme koyu kanallardan sabit pay düşüp (mavi en çok) teni doygun turuncuya
  // çekiyordu. Doku fotoğrafın rengini taşıdığından ön yüzde doku rengi ~aynen çıkmalı (ahmet yanak: doku
  // 209,141,115; Neutral 192,125,98; Linear 1.12 212,146,121).
  toneMapping: THREE.LinearToneMapping,
  exposure: { dark: 1.12, light: 1.12 },
  envBlur: 0.08,
  envIntensity: 0.22,
  // Işıklar nötr (beyaz): doku zaten fotoğrafın ten rengini taşıyor. Sıcak tonlu ışıklar (yer 0xd4b5a0,
  // anahtar 0xfff6ec, parlaklık 0xf5d6c6) teni kırmızıya/turuncuya kaydırıyordu (ahmet: R 175 -> 192, G/B aynı).
  hemi: { sky: 0xffffff, ground: 0xbababa, intensity: 0.86 },
  key: { color: 0xffffff, intensity: 0.80, offset: [0.85, 0.42, 0.40] },
  fill: { color: 0xffffff, intensity: 0.38, offset: [0.72, -0.55, 0.12] },
  rim: { color: 0xffffff, intensity: { dark: 0.28, light: 0.16 }, offset: [-0.82, -0.34, 0.40] },
  material: {
    roughness: 0.70,
    roughnessWithMap: 1.0,
    metalness: 0,
    specularIntensity: 0.24,
    clearcoat: 0.0,
    clearcoatRoughness: 0.42,
    sheen: 0.12,
    sheenRoughness: 0.88,
    sheenColor: 0xe6e2e0,
  },
};

export const SKIN_PRESETS = {
  natural: {
    id: "natural",
    label: "Doğal (Yeni)",
    ...NATURAL_SCENE,
    useRegionRoughness: true,
    bumpMode: "soft",
    bumpScale: 0.00018,
  },
  "natural-nobump": {
    id: "natural-nobump",
    label: "Bump Kapalı",
    ...NATURAL_SCENE,
    useRegionRoughness: true,
    bumpMode: "off",
    bumpScale: 0,
  },
  legacy: {
    id: "legacy",
    label: "Eski (A/B)",
    toneMapping: THREE.ACESFilmicToneMapping,
    exposure: { dark: 1.02, light: 1.02 },
    envBlur: 0.04,
    envIntensity: 0.55,
    hemi: { sky: 0xffffff, ground: 0x9aa6b2, intensity: 1.15 },
    key: { color: 0xfff8f0, intensity: 1.15, offset: [0.95, 0.28, 0.34] },
    fill: { color: 0xe8f1ff, intensity: 0.48, offset: [0.75, -0.55, 0.08] },
    rim: { color: 0xdbeafe, intensity: { dark: 0.85, light: 0.85 }, offset: [-0.85, -0.32, 0.42] },
    material: {
      roughness: 0.58,
      metalness: 0,
      specularIntensity: 0.42,
      clearcoat: 0.06,
      clearcoatRoughness: 0.42,
      sheen: 0.38,
      sheenRoughness: 0.78,
      sheenColor: 0xffd9c7,
    },
    useRegionRoughness: false,
    bumpMode: "legacy",
    bumpScale: 0.00075,
  },
};

export function resolveSkinPreset(id) {
  return id && Object.prototype.hasOwnProperty.call(SKIN_PRESETS, id) ? id : DEFAULT_SKIN_PRESET;
}

export function readInitialSkinPreset() {
  if (typeof window === "undefined" || !window.location) return DEFAULT_SKIN_PRESET;
  const param = new URLSearchParams(window.location.search).get("skin");
  return resolveSkinPreset(param);
}

export function isSkinDebugEnabled() {
  if (typeof window === "undefined" || !window.location) return false;
  const params = new URLSearchParams(window.location.search);
  const flag = (k) => {
    const v = params.get(k);
    return v === "1" || v === "true";
  };
  return flag("debug") || flag("skinDebug") || params.has("skin") || params.has("beforeTex");
}

export function readBeforeTextureRunId(currentRunId = null) {
  if (typeof window === "undefined" || !window.location) return null;
  const params = new URLSearchParams(window.location.search);
  const urlRun = params.get("run");
  if (!urlRun || (currentRunId && urlRun !== currentRunId)) return null;
  const raw = params.get("beforeTex");
  return raw && /^[a-zA-Z0-9_-]+$/.test(raw) ? raw : null;
}

function setNeutralPixel(data, idx) {
  data[idx] = 128;
  data[idx + 1] = 128;
  data[idx + 2] = 128;
  data[idx + 3] = 255;
}

export function buildMicroBumpTexture(tex, mode = "soft", regionImg = null) {
  if (mode === "off") return null;
  const img = tex?.image;
  if (!img || typeof document === "undefined") return null;
  try {
    const isLegacy = mode === "legacy";
    const sz = isLegacy ? 512 : 1024;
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

    let regMask = null;
    if (!isLegacy && regionImg) {
      const rc = document.createElement("canvas");
      rc.width = sz;
      rc.height = sz;
      const rctx = rc.getContext("2d", { willReadFrequently: true });
      rctx.drawImage(regionImg, 0, 0, sz, sz);
      regMask = rctx.getImageData(0, 0, sz, sz).data;
    }

    if (isLegacy) {
      for (let y = 0; y < sz; y++) {
        for (let x = 0; x < sz; x++) {
          const i = y * sz + x;
          if (x === 0 || x === sz - 1 || y === 0 || y === sz - 1) {
            setNeutralPixel(d, i * 4);
            continue;
          }
          const avg = (luma[i - 1] + luma[i + 1] + luma[i - sz] + luma[i + sz]) * 0.25;
          const hp = Math.max(0, Math.min(255, Math.round(128 + (luma[i] - avg) * 2.2)));
          d[i * 4] = d[i * 4 + 1] = d[i * 4 + 2] = hp;
          d[i * 4 + 3] = 255;
        }
      }
    } else {
      const faceMaxX = Math.floor(sz * 0.695);
      const fadeStart = faceMaxX - 16;
      for (let y = 0; y < sz; y++) {
        for (let x = 0; x < sz; x++) {
          const i = y * sz + x;
          if (x === 0 || x === sz - 1 || y === 0 || y === sz - 1 || x >= faceMaxX) {
            setNeutralPixel(d, i * 4);
            continue;
          }
          const avg = (luma[i - 1] + luma[i + 1] + luma[i - sz] + luma[i + sz]) * 0.25;
          const hp = luma[i] - avg;
          const grad = Math.abs(luma[i + 1] - luma[i - 1]) + Math.abs(luma[i + sz] - luma[i - sz]);
          const atten = 1 / (1 + (grad / 18) ** 2);
          const fade = x >= fadeStart ? Math.max(0, Math.min(1, (faceMaxX - x) / 16)) : 1;
          const regW = regMask ? regMask[i * 4] / 255 : 1;
          const delta = Math.tanh((hp * 1.15 * atten) / 14) * 14 * fade * regW;
          const v = Math.max(0, Math.min(255, Math.round(128 + delta)));
          d[i * 4] = d[i * 4 + 1] = d[i * 4 + 2] = v;
          d[i * 4 + 3] = 255;
        }
      }
    }

    ctx.putImageData(id, 0, 0);
    const bump = new THREE.CanvasTexture(c);
    if (!isLegacy) bump.colorSpace = THREE.NoColorSpace;
    bump.flipY = tex.flipY;
    bump.anisotropy = 4;
    bump.needsUpdate = true;
    return bump;
  } catch {
    return null;
  }
}

export function getOrBuildBump(tex, mode, cache, regionImg = null) {
  if (mode === "off") return null;
  const key = regionImg && mode !== "legacy" ? `${mode}_reg` : mode;
  if (!cache) return buildMicroBumpTexture(tex, mode, regionImg);
  if (!(key in cache)) {
    cache[key] = buildMicroBumpTexture(tex, mode, regionImg);
  }
  return cache[key];
}

export function disposeBumpCache(cache) {
  if (!cache) return;
  for (const key of Object.keys(cache)) {
    cache[key]?.dispose?.();
    delete cache[key];
  }
}

export function applyMaterialPreset(mat, tex, presetId, bumpCache, regionPbrTex = null) {
  const preset = SKIN_PRESETS[resolveSkinPreset(presetId)];
  const m = preset.material;
  const regImg = preset.useRegionRoughness ? regionPbrTex?.image || null : null;
  const bumpTex = getOrBuildBump(tex, preset.bumpMode, bumpCache, regImg);
  const useRMap = Boolean(preset.useRegionRoughness && regionPbrTex);
  mat.roughnessMap = useRMap ? regionPbrTex : null;
  mat.roughness = useRMap && m.roughnessWithMap !== undefined ? m.roughnessWithMap : m.roughness;
  mat.metalness = m.metalness;
  mat.specularIntensity = m.specularIntensity;
  mat.clearcoat = m.clearcoat;
  mat.clearcoatRoughness = m.clearcoatRoughness;
  mat.sheen = m.sheen;
  mat.sheenRoughness = m.sheenRoughness;
  mat.sheenColor.setHex(m.sheenColor);
  mat.bumpMap = bumpTex;
  mat.bumpScale = bumpTex ? preset.bumpScale : 0;
  mat.needsUpdate = true;
  return mat;
}

export function createSkinMaterial(tex, presetId, bumpCache, regionPbrTex = null) {
  const mat = new THREE.MeshPhysicalMaterial({ map: tex });
  return applyMaterialPreset(mat, tex, presetId, bumpCache, regionPbrTex);
}

function createSwitchBar(container, onSelect) {
  if (!container || typeof document === "undefined") return null;
  const bar = document.createElement("div");
  bar.id = "skin-ab-bar";
  bar.title = "Kısayol: L tuşu ile sıradaki profile geç";
  Object.assign(bar.style, {
    position: "absolute",
    left: "12px",
    bottom: "12px",
    zIndex: "6",
    display: "flex",
    alignItems: "center",
    gap: "4px",
    padding: "4px",
    borderRadius: "10px",
    border: "1px solid transparent",
    backdropFilter: "blur(6px)",
    fontFamily: "inherit",
  });
  bar.addEventListener("pointerdown", (e) => e.stopPropagation());

  const buttons = new Map();
  for (const id of SKIN_PRESET_ORDER) {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.dataset.skin = id;
    btn.textContent = SKIN_PRESETS[id].label;
    Object.assign(btn.style, {
      padding: "5px 9px",
      fontSize: "12px",
      fontWeight: "600",
      borderRadius: "7px",
      border: "1px solid transparent",
      cursor: "pointer",
      lineHeight: "1.2",
    });
    btn.addEventListener("click", () => onSelect?.(id));
    bar.appendChild(btn);
    buttons.set(id, btn);
  }
  container.appendChild(bar);

  return {
    update(activeId, theme) {
      const dark = theme !== "light";
      bar.style.background = dark ? "rgba(15, 23, 42, 0.86)" : "rgba(255, 255, 255, 0.90)";
      bar.style.borderColor = dark ? "#2c3b4f" : "#dde3e6";
      for (const [id, btn] of buttons) {
        const active = id === activeId;
        btn.style.background = active ? "#0f6e73" : "transparent";
        btn.style.borderColor = active ? "#0f6e73" : "transparent";
        btn.style.color = active ? "#ffffff" : dark ? "#cbd5e1" : "#17252b";
      }
    },
    destroy() {
      bar.remove();
    },
  };
}

export function createSkinAppearance(renderer, scene, container, onSelect) {
  const hemi = new THREE.HemisphereLight(0xfffaf5, 0xd4b5a0, 0.84);
  const key = new THREE.DirectionalLight(0xfff6ec, 0.82);
  const fill = new THREE.DirectionalLight(0xf7f2ec, 0.36);
  const rim = new THREE.DirectionalLight(0xfff3e6, 0.30);
  scene.add(hemi, key, fill, rim);

  const envCache = new Map();
  let activePreset = readInitialSkinPreset();
  let activeTheme = "dark";

  function getEnvTexture(blur) {
    const k = String(blur);
    if (!envCache.has(k)) {
      const pmrem = new THREE.PMREMGenerator(renderer);
      const env = new RoomEnvironment();
      const rt = pmrem.fromScene(env, blur);
      env.dispose();
      pmrem.dispose();
      envCache.set(k, rt);
    }
    return envCache.get(k).texture;
  }

  const debugEnabled = isSkinDebugEnabled();
  const bar = debugEnabled ? createSwitchBar(container, (id) => {
    activePreset = resolveSkinPreset(id);
    onSelect?.(activePreset);
  }) : null;

  const onKeyDown = (e) => {
    if (e.ctrlKey || e.metaKey || e.altKey || e.key.toLowerCase() !== "l") return;
    const tag = e.target?.tagName;
    if (tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT") return;
    const editor = typeof document !== "undefined" ? document.getElementById("editor-screen") : null;
    if (editor && editor.classList.contains("hidden")) return;
    const idx = SKIN_PRESET_ORDER.indexOf(activePreset);
    const next = SKIN_PRESET_ORDER[(idx + 1) % SKIN_PRESET_ORDER.length];
    onSelect?.(next);
  };
  if (debugEnabled && typeof window !== "undefined" && container) {
    window.addEventListener("keydown", onKeyDown);
  }

  function applyScene(presetId, studioTheme = "dark") {
    const id = resolveSkinPreset(presetId);
    const p = SKIN_PRESETS[id];
    const theme = studioTheme === "light" ? "light" : "dark";
    activePreset = id;
    activeTheme = theme;

    renderer.toneMapping = p.toneMapping;
    renderer.toneMappingExposure = p.exposure[theme];
    scene.environment = getEnvTexture(p.envBlur);
    scene.environmentIntensity = p.envIntensity;

    hemi.color.setHex(p.hemi.sky);
    hemi.groundColor.setHex(p.hemi.ground);
    hemi.intensity = p.hemi.intensity;

    key.color.setHex(p.key.color);
    key.intensity = p.key.intensity;

    fill.color.setHex(p.fill.color);
    fill.intensity = p.fill.intensity;

    rim.color.setHex(p.rim.color);
    rim.intensity = p.rim.intensity[theme];

    bar?.update(id, theme);
  }

  const tmpDir = new THREE.Vector3();
  const tmpRight = new THREE.Vector3();
  const tmpUp = new THREE.Vector3();

  function positionLights(camPos, camUp, target, presetId = activePreset) {
    const p = SKIN_PRESETS[resolveSkinPreset(presetId)];
    tmpDir.copy(camPos).sub(target);
    if (tmpDir.lengthSq() < 1e-10) tmpDir.set(0, 0, 1);
    else tmpDir.normalize();

    tmpRight.crossVectors(camUp, tmpDir);
    if (tmpRight.lengthSq() < 1e-10) tmpRight.set(1, 0, 0);
    else tmpRight.normalize();

    tmpUp.copy(camUp);
    if (tmpUp.lengthSq() < 1e-10) tmpUp.set(0, 1, 0);
    else tmpUp.normalize();

    const place = (light, [d, r, u]) => {
      light.position
        .copy(target)
        .addScaledVector(tmpDir, d)
        .addScaledVector(tmpRight, r)
        .addScaledVector(tmpUp, u);
    };
    place(key, p.key.offset);
    place(fill, p.fill.offset);
    place(rim, p.rim.offset);
  }

  function dispose() {
    if (debugEnabled && typeof window !== "undefined" && container) {
      window.removeEventListener("keydown", onKeyDown);
    }
    bar?.destroy();
    for (const rt of envCache.values()) rt.dispose();
    envCache.clear();
  }

  return {
    lights: { hemi, key, fill, rim },
    initialPreset: activePreset,
    get theme() { return activeTheme; },
    applyScene,
    positionLights,
    dispose,
  };
}
