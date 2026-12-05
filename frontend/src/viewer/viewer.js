// Sahibi: feature/frontend (K4)
// Three.js sahnesi, GLB yükleme, 6 standart görünüm ve animasyonlu kamera geçişi.
// TODO(K4): yan yana + perde karşılaştırma (aynı kamera, scissor ile iki render), fotoğrafla karşılaştır modu.
import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';

const DEG = Math.PI / 180;

export function createViewer(host) {
  const renderer = new THREE.WebGLRenderer({ antialias: true, preserveDrawingBuffer: true });
  renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
  renderer.outputColorSpace = THREE.SRGBColorSpace;
  host.appendChild(renderer.domElement);

  const scene = new THREE.Scene();
  scene.background = new THREE.Color(0x0f1216);
  scene.add(new THREE.HemisphereLight(0xffffff, 0x445566, 1.6));
  const key = new THREE.DirectionalLight(0xffffff, 1.4);
  key.position.set(0.4, 0.6, 1);
  scene.add(key);

  const camera = new THREE.PerspectiveCamera(25, 1, 0.01, 10);
  const controls = new OrbitControls(camera, renderer.domElement);
  controls.enableDamping = true;
  controls.target.set(0, 0, 0);
  const DIST = 0.75; // metre

  let mesh = null;
  let tween = null;

  function resize() {
    const w = host.clientWidth, h = host.clientHeight;
    renderer.setSize(w, h, false);
    renderer.domElement.style.width = '100%';
    renderer.domElement.style.height = '100%';
    camera.aspect = w / Math.max(h, 1);
    camera.updateProjectionMatrix();
  }
  new ResizeObserver(resize).observe(host);
  resize();

  // yaw/pitch (derece) -> kamera konumu. +Z ön; yaw + = kişinin sağ profili (kamera -X tarafında).
  function cameraPos(yawDeg, pitchDeg) {
    const y = yawDeg * DEG, p = pitchDeg * DEG;
    return new THREE.Vector3(-Math.sin(y) * Math.cos(p), Math.sin(p), Math.cos(y) * Math.cos(p))
      .multiplyScalar(DIST).add(controls.target);
  }

  function currentAngles() {
    const d = camera.position.clone().sub(controls.target).normalize();
    return { yaw: Math.atan2(-d.x, d.z) / DEG, pitch: Math.asin(THREE.MathUtils.clamp(d.y, -1, 1)) / DEG };
  }

  // Açılar üzerinden yumuşak geçiş (0,9 sn, easeInOutCubic). Zıt yönlerde de bozulmaz.
  function setView(view, instant = false) {
    if (instant) { camera.position.copy(cameraPos(view.yaw, view.pitch)); return; }
    const a = currentAngles();
    let dy = view.yaw - a.yaw;
    dy = ((dy + 540) % 360) - 180; // en kısa yol
    const t0 = performance.now(), dur = 900;
    tween = (now) => {
      const k = Math.min(1, (now - t0) / dur);
      const e = k < 0.5 ? 4 * k * k * k : 1 - (-2 * k + 2) ** 3 / 2;
      camera.position.copy(cameraPos(a.yaw + dy * e, a.pitch + (view.pitch - a.pitch) * e));
      if (k === 1) tween = null;
    };
  }

  async function load(url) {
    const gltf = await new GLTFLoader().loadAsync(url);
    let found = null;
    gltf.scene.traverse((o) => { if (o.isMesh && !found) found = o; });
    if (!found) throw new Error('GLB içinde mesh yok');
    if (mesh) { scene.remove(mesh); mesh.geometry.dispose(); }
    mesh = found;
    mesh.removeFromParent();
    mesh.geometry.computeVertexNormals();
    scene.add(mesh);
    const box = new THREE.Box3().setFromObject(mesh);
    controls.target.copy(box.getCenter(new THREE.Vector3()));
    return mesh;
  }

  renderer.setAnimationLoop((now) => {
    tween?.(now);
    controls.update();
    renderer.render(scene, camera);
  });

  return { load, setView, get mesh() { return mesh; }, renderer, scene, camera };
}
