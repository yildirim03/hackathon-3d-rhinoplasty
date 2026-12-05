// Sahibi: feature/frontend (K4)
// Three.js sahnesi: senkronize Öncesi/Sonrası render, Yan Yana (F8), Perde (F9), 6 Standart Görünüm (F10),
// Canlı Ölçüm Çizgileri (F15) ve Fark Haritası (F16) desteği.
import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';
import { applyDiffMapOverlay } from './diffMap.js';
import { buildAnchorIndices, computeMetricsFromMesh, projectPoint2D } from './measurements.js';

const DEG = Math.PI / 180;

function addStudioLights(scene) {
  scene.add(new THREE.AmbientLight(0xffffff, 0.72));
  scene.add(new THREE.HemisphereLight(0xf8fafc, 0x334155, 0.85));
  const key = new THREE.DirectionalLight(0xfffaf0, 1.35);
  key.position.set(0.6, 0.9, 1.6);
  const fill = new THREE.DirectionalLight(0xdbeafe, 0.6);
  fill.position.set(-1.2, 0.3, 1.1);
  const rim = new THREE.DirectionalLight(0xe2e8f0, 0.55);
  rim.position.set(0.0, 0.9, -1.6);
  scene.add(key, fill, rim);
}

export function createViewer(host, { onMeasurementFrame, onDiffStats } = {}) {
  const renderer = new THREE.WebGLRenderer({ antialias: true, preserveDrawingBuffer: true });
  renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
  renderer.outputColorSpace = THREE.SRGBColorSpace;
  renderer.toneMapping = THREE.ACESFilmicToneMapping;
  renderer.toneMappingExposure = 1.04;
  host.appendChild(renderer.domElement);

  const sceneBefore = new THREE.Scene();
  const sceneAfter = new THREE.Scene();
  addStudioLights(sceneBefore);
  addStudioLights(sceneAfter);

  const camera = new THREE.PerspectiveCamera(28, 1, 0.01, 50);
  const controls = new OrbitControls(camera, renderer.domElement);
  controls.enableDamping = true;
  controls.dampingFactor = 0.085;
  controls.enablePan = false;
  controls.target.set(0, 0, 0);

  let baseDist = 0.75;
  let headTarget = new THREE.Vector3(0, 0, 0);
  let beforeMesh = null;
  let afterMesh = null;
  let anchorInfo = null;
  let tween = null;

  let compareMode = 'curtain'; // 'single' | 'side-by-side' | 'curtain'
  let curtainRatio = 0.5;
  let spacePeek = false;
  let showDiffMap = false;
  let showMeasurements = false;
  let activeViewKey = 'front';
  let lastMeasurePush = 0;

  controls.addEventListener('start', () => {
    tween = null;
  });

  function resize() {
    const w = host.clientWidth;
    const h = host.clientHeight;
    if (!w || !h) return;
    renderer.setSize(w, h, false);
    renderer.domElement.style.width = '100%';
    renderer.domElement.style.height = '100%';
  }
  new ResizeObserver(resize).observe(host);
  resize();

  function cameraPos(yawDeg, pitchDeg, targetVec = controls.target, dist = baseDist) {
    const y = yawDeg * DEG;
    const p = pitchDeg * DEG;
    return new THREE.Vector3(-Math.sin(y) * Math.cos(p), Math.sin(p), Math.cos(y) * Math.cos(p))
      .multiplyScalar(dist)
      .add(targetVec);
  }

  function currentAngles() {
    const d = camera.position.clone().sub(controls.target).normalize();
    return {
      yaw: Math.atan2(-d.x, d.z) / DEG,
      pitch: Math.asin(THREE.MathUtils.clamp(d.y, -1, 1)) / DEG,
    };
  }

  function setView(view, instant = false) {
    if (!view) return;
    if (instant) {
      tween = null;
      controls.target.copy(headTarget);
      camera.position.copy(cameraPos(view.yaw, view.pitch, headTarget, baseDist));
      controls.update();
      return;
    }
    const a = currentAngles();
    let dy = view.yaw - a.yaw;
    dy = ((dy + 540) % 360) - 180;
    const t0 = performance.now();
    const dur = 850;
    const fromTarget = controls.target.clone();
    tween = (now) => {
      const k = Math.min(1, (now - t0) / dur);
      const e = k < 0.5 ? 4 * k * k * k : 1 - (-2 * k + 2) ** 3 / 2;
      controls.target.lerpVectors(fromTarget, headTarget, e);
      camera.position.copy(cameraPos(a.yaw + dy * e, a.pitch + (view.pitch - a.pitch) * e, controls.target, baseDist));
      if (k === 1) tween = null;
    };
  }

  function refreshOverlays() {
    if (!beforeMesh || !afterMesh) return;
    const stats = applyDiffMapOverlay(beforeMesh, afterMesh, showDiffMap);
    onDiffStats?.(stats);
    if (showMeasurements && anchorInfo) {
      pushMeasurements();
    }
  }

  function pushMeasurements() {
    if (!showMeasurements || !beforeMesh || !afterMesh || !anchorInfo) return;
    const w = host.clientWidth;
    const h = host.clientHeight;
    if (!w || !h) return;

    const beforeData = computeMetricsFromMesh(beforeMesh, anchorInfo);
    const afterData = computeMetricsFromMesh(afterMesh, anchorInfo);
    if (!afterData) return;

    const projW = compareMode === 'side-by-side' ? Math.floor(w / 2) : w;
    const p = afterData.points;
    const projected = {
      glabella: projectPoint2D(p.glabella, camera, projW, h),
      nasion: projectPoint2D(p.nasion, camera, projW, h),
      pronasale: projectPoint2D(p.pronasale, camera, projW, h),
      subnasale: projectPoint2D(p.subnasale, camera, projW, h),
      labialeSuperius: projectPoint2D(p.labialeSuperius, camera, projW, h),
      alarLeft: projectPoint2D(p.alarLeft, camera, projW, h),
      alarRight: projectPoint2D(p.alarRight, camera, projW, h),
    };

    onMeasurementFrame?.({
      before: beforeData?.metrics ?? null,
      after: afterData.metrics,
      projected,
      width: projW,
      height: h,
      activeViewKey,
    });
  }

  async function load(url, landmarks = null) {
    const gltf = await new GLTFLoader().loadAsync(url);
    let found = null;
    gltf.scene.traverse((o) => {
      if (o.isMesh && !found) found = o;
    });
    if (!found) throw new Error('GLB içinde mesh bulunamadı.');

    if (beforeMesh) {
      sceneBefore.remove(beforeMesh);
      beforeMesh.geometry.dispose();
    }
    if (afterMesh) {
      sceneAfter.remove(afterMesh);
      afterMesh.geometry.dispose();
    }

    const baseGeo = found.geometry.clone();
    const editGeo = found.geometry.clone();
    if (!baseGeo.attributes.normal) baseGeo.computeVertexNormals();
    if (!editGeo.attributes.normal) editGeo.computeVertexNormals();

    const srcMat = found.material;
    const mapTex = srcMat?.map ?? null;
    if (mapTex) {
      mapTex.colorSpace = THREE.SRGBColorSpace;
      mapTex.needsUpdate = true;
    }

    const matBefore = new THREE.MeshStandardMaterial({
      map: mapTex,
      color: srcMat?.color ? srcMat.color.clone() : new THREE.Color(mapTex ? 0xffffff : 0xd6b097),
      roughness: srcMat?.roughness ?? 0.68,
      metalness: srcMat?.metalness ?? 0.0,
    });
    const matAfter = new THREE.MeshStandardMaterial({
      map: mapTex,
      color: srcMat?.color ? srcMat.color.clone() : new THREE.Color(mapTex ? 0xffffff : 0xd6b097),
      roughness: srcMat?.roughness ?? 0.68,
      metalness: srcMat?.metalness ?? 0.0,
      vertexColors: false,
    });

    beforeMesh = new THREE.Mesh(baseGeo, matBefore);
    afterMesh = new THREE.Mesh(editGeo, matAfter);
    sceneBefore.add(beforeMesh);
    sceneAfter.add(afterMesh);

    const box = new THREE.Box3().setFromObject(beforeMesh);
    const size = box.getSize(new THREE.Vector3());
    const center = box.getCenter(new THREE.Vector3());
    headTarget.copy(center);
    baseDist = Math.max(size.y * 2.2, size.x * 2.6, 0.35);

    controls.minDistance = baseDist * 0.4;
    controls.maxDistance = baseDist * 2.5;
    controls.target.copy(headTarget);
    camera.position.copy(cameraPos(0, 0, headTarget, baseDist));
    controls.update();

    anchorInfo = buildAnchorIndices(baseGeo.attributes.position.array, landmarks);
    refreshOverlays();
    return afterMesh;
  }

  function capturePairForView(view, width = 380, height = 440) {
    if (!beforeMesh || !afterMesh) throw new Error('Model henüz yüklenmedi.');
    const offCam = new THREE.PerspectiveCamera(28, width / height, 0.01, 50);
    offCam.position.copy(cameraPos(view.yaw, view.pitch, headTarget, baseDist));
    offCam.lookAt(headTarget);
    offCam.updateMatrixWorld();

    const offRenderer = new THREE.WebGLRenderer({ antialias: true, preserveDrawingBuffer: true });
    offRenderer.setSize(width, height, false);
    offRenderer.outputColorSpace = THREE.SRGBColorSpace;
    offRenderer.toneMapping = THREE.ACESFilmicToneMapping;
    offRenderer.toneMappingExposure = 1.04;
    offRenderer.setClearColor(0x0f1216, 1);

    offRenderer.render(sceneBefore, offCam);
    const beforeUrl = offRenderer.domElement.toDataURL('image/png');
    offRenderer.render(sceneAfter, offCam);
    const afterUrl = offRenderer.domElement.toDataURL('image/png');
    offRenderer.dispose();
    return { beforeUrl, afterUrl };
  }

  renderer.setAnimationLoop((now) => {
    tween?.(now);
    controls.update();

    const w = host.clientWidth;
    const h = host.clientHeight;
    if (!w || !h) return;

    renderer.setScissorTest(true);
    renderer.setClearColor(0x0b0f17, 1);

    if (compareMode === 'side-by-side') {
      const half = Math.floor(w / 2);
      camera.aspect = half / h;
      camera.updateProjectionMatrix();

      renderer.setViewport(0, 0, half, h);
      renderer.setScissor(0, 0, half, h);
      renderer.render(sceneBefore, camera);

      renderer.setViewport(half, 0, w - half, h);
      renderer.setScissor(half, 0, w - half, h);
      renderer.render(sceneAfter, camera);
    } else if (compareMode === 'curtain') {
      const splitX = Math.max(1, Math.min(w - 1, Math.round(w * curtainRatio)));
      camera.aspect = w / h;
      camera.updateProjectionMatrix();

      renderer.setViewport(0, 0, w, h);
      renderer.setScissor(0, 0, splitX, h);
      renderer.render(sceneBefore, camera);

      renderer.setScissor(splitX, 0, w - splitX, h);
      renderer.render(sceneAfter, camera);
    } else {
      camera.aspect = w / h;
      camera.updateProjectionMatrix();
      renderer.setViewport(0, 0, w, h);
      renderer.setScissor(0, 0, w, h);
      renderer.render(spacePeek ? sceneBefore : sceneAfter, camera);
    }

    if (showMeasurements && now - lastMeasurePush > 50) {
      lastMeasurePush = now;
      pushMeasurements();
    }
  });

  return {
    load,
    setView,
    refreshOverlays,
    capturePairForView,
    setCompareMode(mode) {
      compareMode = mode;
      if (showMeasurements) pushMeasurements();
    },
    setCurtainRatio(r) {
      curtainRatio = Math.max(0.05, Math.min(0.95, r));
    },
    setSpacePeek(v) {
      spacePeek = Boolean(v);
    },
    setShowDiffMap(v) {
      showDiffMap = Boolean(v);
      refreshOverlays();
    },
    setShowMeasurements(v) {
      showMeasurements = Boolean(v);
      if (showMeasurements) pushMeasurements();
    },
    setActiveViewKey(k) {
      activeViewKey = k;
      if (showMeasurements) pushMeasurements();
    },
    get mesh() {
      return afterMesh;
    },
    get beforeMesh() {
      return beforeMesh;
    },
  };
}
