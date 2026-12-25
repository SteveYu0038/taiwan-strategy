// 蕃薯的博弈｜畫面技術驗證原型（three.js 版）
// 目的只有一個：量測「夜航地球」這個場景在這種技術下的畫質與效能。用完可丟棄，不是遊戲本體。

import * as THREE from "three";
import { EffectComposer } from "three/addons/postprocessing/EffectComposer.js";
import { RenderPass } from "three/addons/postprocessing/RenderPass.js";
import { UnrealBloomPass } from "three/addons/postprocessing/UnrealBloomPass.js";
import { OutputPass } from "three/addons/postprocessing/OutputPass.js";
import { earthVertex, earthFragment, cloudFragment, haloFragment, routeFragment, veilFragment } from "./shaders.js";

const params = new URLSearchParams(location.search);
const QUALITY = {
  low: { label: "低", height: 1080, segments: 128, night: "4k", bloom: false, msaa: 0 },
  mid: { label: "中", height: 1440, segments: 192, night: "4k", bloom: true, msaa: 4 },
  high: { label: "高", height: 2160, segments: 256, night: "8k", bloom: true, msaa: 4 },
};
const DEG = Math.PI / 180;

// 經緯度轉成單位球上的點。貼圖的經度 0 在 +x，往東是 -z
function lonLat(lon, lat, r = 1) {
  const a = lon * DEG, b = lat * DEG;
  return new THREE.Vector3(Math.cos(b) * Math.cos(a), Math.sin(b), -Math.cos(b) * Math.sin(a)).multiplyScalar(r);
}

const scene = new THREE.Scene();
const sceneData = await (await fetch("./scene.json")).json();
const renderer = new THREE.WebGLRenderer({ antialias: false, powerPreference: "high-performance" });
renderer.setPixelRatio(1);
renderer.info.autoReset = false;
document.body.prepend(renderer.domElement);
renderer.domElement.style.width = "100vw";
renderer.domElement.style.height = "100vh";

const camera = new THREE.PerspectiveCamera(sceneData.camera.fov, 16 / 9, 0.05, 200);
scene.add(camera);
const sun = lonLat(sceneData.sun.lon, sceneData.sun.lat);

// ---------------------------------------------------------------- 貼圖
const loader = new THREE.TextureLoader();
const maxAniso = renderer.capabilities.getMaxAnisotropy();
function loadTexture(file, srgb = false) {
  return new Promise((resolve, reject) => {
    const t0 = performance.now();
    loader.load(`./earth/${file}`, (tex) => {
      tex.colorSpace = srgb ? THREE.SRGBColorSpace : THREE.NoColorSpace;
      tex.wrapS = THREE.RepeatWrapping;
      tex.anisotropy = maxAniso;
      tex.userData.loadMs = performance.now() - t0;
      resolve(tex);
    }, undefined, reject);
  });
}
const [texDay, texNight4k, texNormal, texLand, texClouds] = await Promise.all([
  loadTexture("earth_day_4k.jpg", true), loadTexture("earth_night_4k.jpg"), loadTexture("earth_normal_4k.jpg"),
  loadTexture("earth_land_2k.jpg"), loadTexture("earth_clouds_2k.jpg"),
]);
const nightTextures = { "4k": texNight4k, "8k": null };
const tiering = { night8kLoadMs: null, night8kFirstFrameMs: null };

// ---------------------------------------------------------------- 地球、雲、大氣
const uniforms = {
  uDay: { value: texDay }, uNight: { value: texNight4k }, uNormal: { value: texNormal }, uLand: { value: texLand },
  uClouds: { value: texClouds }, uSun: { value: sun }, uTime: { value: 0 },
};
const earth = new THREE.Mesh(new THREE.SphereGeometry(1, 256, 128),
  new THREE.ShaderMaterial({ uniforms, vertexShader: earthVertex, fragmentShader: earthFragment }));
scene.add(earth);

const clouds = new THREE.Mesh(new THREE.SphereGeometry(1.006, 128, 64), new THREE.ShaderMaterial({
  uniforms, vertexShader: earthVertex, fragmentShader: cloudFragment, transparent: true, depthWrite: false,
}));
scene.add(clouds);

const HALO_RADIUS = 1.16;
const halo = new THREE.Mesh(new THREE.SphereGeometry(HALO_RADIUS, 96, 48), new THREE.ShaderMaterial({
  uniforms: { uSun: { value: sun }, uRadius: { value: HALO_RADIUS } },
  vertexShader: earthVertex, fragmentShader: haloFragment,
  side: THREE.BackSide, transparent: true, depthWrite: false, blending: THREE.AdditiveBlending,
}));
scene.add(halo);

// ---------------------------------------------------------------- 星空
{
  const n = 3500, pos = new Float32Array(n * 3), col = new Float32Array(n * 3);
  let s = 12345;
  const rand = () => ((s = (s * 1664525 + 1013904223) >>> 0) / 4294967296);
  for (let i = 0; i < n; i++) {
    const z = rand() * 2 - 1, a = rand() * Math.PI * 2, r = Math.sqrt(1 - z * z);
    pos.set([r * Math.cos(a) * 80, z * 80, r * Math.sin(a) * 80], i * 3);
    const b = 0.25 + Math.pow(rand(), 4) * 1.1;
    col.set([b, b * (0.9 + rand() * 0.1), b * (0.85 + rand() * 0.3)], i * 3);
  }
  const g = new THREE.BufferGeometry();
  g.setAttribute("position", new THREE.BufferAttribute(pos, 3));
  g.setAttribute("color", new THREE.BufferAttribute(col, 3));
  scene.add(new THREE.Points(g, new THREE.PointsMaterial({ size: 1.6, sizeAttenuation: false, vertexColors: true })));
}

// ---------------------------------------------------------------- 航線與城市
const routeMaterials = [];
function routePoints(route) {
  const pts = route.points.map(([lon, lat]) => lonLat(lon, lat));
  if (route.mode === "sea") { // 海運：貼著海面走
    return new THREE.CatmullRomCurve3(pts).getPoints(pts.length * 16).map((p) => p.normalize().multiplyScalar(1.004));
  }
  const [a, b] = pts, angle = a.angleTo(b), lift = 0.05 + 0.22 * (angle / Math.PI), out = []; // 其餘：拉高的弧線
  const steps = Math.max(24, Math.round(angle / DEG));
  for (let i = 0; i <= steps; i++) {
    const t = i / steps;
    const p = a.clone().multiplyScalar(Math.sin((1 - t) * angle)).addScaledVector(b, Math.sin(t * angle))
      .divideScalar(Math.sin(angle));
    out.push(p.normalize().multiplyScalar(1 + lift * Math.sin(Math.PI * t)));
  }
  return out;
}
sceneData.routes.forEach((route, k) => {
  const pts = routePoints(route);
  const length = pts.slice(1).reduce((s, p, i) => s + p.distanceTo(pts[i]), 0);
  const mat = new THREE.ShaderMaterial({
    uniforms: {
      uColor: { value: new THREE.Color(...sceneData.colors[route.kind]) }, uTime: uniforms.uTime,
      uRepeat: { value: Math.max(1, length * 2.2) }, uPhase: { value: k * 0.37 },
    },
    vertexShader: earthVertex, fragmentShader: routeFragment,
    transparent: true, depthWrite: false, blending: THREE.AdditiveBlending,
  });
  routeMaterials.push(mat);
  scene.add(new THREE.Mesh(
    new THREE.TubeGeometry(new THREE.CatmullRomCurve3(pts), pts.length * 2, route.mode === "sea" ? 0.0018 : 0.0022, 6),
    mat));
});
const labels = sceneData.cities.map((city) => {
  const p = lonLat(city.lon, city.lat, 1.006);
  const dot = new THREE.Mesh(new THREE.SphereGeometry(0.0075, 12, 8),
    new THREE.MeshBasicMaterial({ color: new THREE.Color(3.0, 2.4, 1.6) }));
  dot.position.copy(p);
  scene.add(dot);
  const el = document.createElement("div");
  el.className = "label";
  el.textContent = city.name;
  document.body.appendChild(el);
  return { p, el };
});

// ---------------------------------------------------------------- 穿雲轉場用的雲幕
const veil = new THREE.Mesh(new THREE.PlaneGeometry(2, 2), new THREE.ShaderMaterial({
  uniforms: { uClouds: { value: texClouds }, uFade: { value: 0 }, uTime: uniforms.uTime },
  vertexShader: "varying vec2 vUv; void main(){ vUv = uv; gl_Position = vec4(position.xy, 0.0, 1.0); }",
  fragmentShader: veilFragment, transparent: true, depthTest: false, depthWrite: false,
}));
veil.frustumCulled = false;
veil.renderOrder = 999;
scene.add(veil);

// ---------------------------------------------------------------- 後製
const composer = new EffectComposer(renderer, new THREE.WebGLRenderTarget(1, 1, { type: THREE.HalfFloatType }));
const bloom = new UnrealBloomPass(new THREE.Vector2(1, 1), 0.32, 0.5, 1.0);
composer.addPass(new RenderPass(scene, camera));
composer.addPass(bloom);
composer.addPass(new OutputPass());
renderer.toneMapping = THREE.ACESFilmicToneMapping;
renderer.toneMappingExposure = 0.9;

let quality = null;
async function setQuality(name) {
  const q = QUALITY[name];
  quality = name;
  document.querySelectorAll("[data-quality]").forEach((b) => b.classList.toggle("on", b.dataset.quality === name));
  earth.geometry.dispose();
  earth.geometry = new THREE.SphereGeometry(1, q.segments, q.segments / 2);
  bloom.enabled = q.bloom;
  composer.renderTarget1.samples = composer.renderTarget2.samples = q.msaa;
  resize();
  if (q.night === "8k" && !nightTextures["8k"]) { // 分級載入：高畫質才載入 8K 燈光貼圖
    const tex = await loadTexture("earth_night_8k.jpg");
    nightTextures["8k"] = tex;
    tiering.night8kLoadMs = Math.round(tex.userData.loadMs);
    tiering.pending = performance.now();
  }
  if (quality === name) uniforms.uNight.value = nightTextures[q.night] ?? texNight4k;
}
function resize() {
  const q = QUALITY[quality], aspect = innerWidth / innerHeight;
  const h = q.height, w = Math.round(h * aspect);
  renderer.setSize(w, h, false);
  composer.setSize(w, h);
  camera.aspect = aspect;
  camera.updateProjectionMatrix();
}
addEventListener("resize", resize);

// ---------------------------------------------------------------- 鏡頭
const view = { lon: sceneData.camera.lon, lat: sceneData.camera.lat, dist: sceneData.camera.distance };
const state = { spin: !params.has("nospin"), dive: 0, diveTarget: 0, time: 0 };
const ease = (x) => x * x * (3 - 2 * x);
function placeCamera() {
  const d = sceneData.dive, k = ease(state.dive);
  let dl = ((d.lon - view.lon + 540) % 360) - 180; // 走較短的經度方向
  camera.position.copy(lonLat(view.lon + dl * k, view.lat + (d.lat - view.lat) * k, view.dist + (d.distance - view.dist) * k));
  camera.lookAt(0, 0, 0);
  veil.material.uniforms.uFade.value = Math.pow(Math.sin(Math.PI * state.dive), 2);
}
let drag = null;
renderer.domElement.addEventListener("pointerdown", (e) => { drag = { x: e.clientX, y: e.clientY }; });
addEventListener("pointerup", () => { drag = null; });
addEventListener("pointermove", (e) => {
  if (!drag) return;
  view.lon -= (e.clientX - drag.x) * 0.2 * (view.dist / 3.3);
  view.lat = Math.max(-80, Math.min(80, view.lat + (e.clientY - drag.y) * 0.2 * (view.dist / 3.3)));
  drag = { x: e.clientX, y: e.clientY };
});
addEventListener("wheel", (e) => { view.dist = Math.max(1.5, Math.min(7, view.dist * (1 + e.deltaY * 0.001))); });

// ---------------------------------------------------------------- 繪製與量測
const hud = document.getElementById("hud");
const frames = [];
const v = new THREE.Vector3();
function draw(dt) {
  state.time += dt;
  uniforms.uTime.value = state.time;
  if (state.spin && !drag && state.dive === 0) view.lon += dt * 1.2;
  const step = dt / sceneData.dive.seconds;
  state.dive = Math.max(0, Math.min(1, state.dive + Math.sign(state.diveTarget - state.dive) * step));
  placeCamera();
  renderer.info.reset();
  if (gpuTimer && bench) gpuTimer.begin();
  composer.render();
  if (gpuTimer && bench) gpuTimer.end();
  for (const { p, el } of labels) {
    const facing = v.copy(camera.position).sub(p).dot(p) > 0.02;
    v.copy(p).project(camera);
    el.style.display = facing && state.dive < 0.2 ? "block" : "none";
    el.style.left = `${(v.x * 0.5 + 0.5) * innerWidth}px`;
    el.style.top = `${(-v.y * 0.5 + 0.5) * innerHeight}px`;
  }
}
function stats(list) {
  const sorted = [...list].sort((a, b) => a - b), n = sorted.length;
  const avg = list.reduce((s, x) => s + x, 0) / n;
  const worst = sorted.slice(Math.floor(n * 0.99));
  return {
    frames: n, avgFps: +(1000 / avg).toFixed(1), avgMs: +avg.toFixed(2),
    low1Fps: +(1000 / (worst.reduce((s, x) => s + x, 0) / worst.length)).toFixed(1),
    maxMs: +sorted[n - 1].toFixed(1),
  };
}
const gpu = (() => {
  const gl = renderer.getContext(), ext = gl.getExtension("WEBGL_debug_renderer_info");
  return ext ? gl.getParameter(ext.UNMASKED_RENDERER_WEBGL) : "未知";
})();
// 顯示晶片每格實際花的時間（瀏覽器有提供計時功能才量得到），不受格率上限影響
const gpuTimer = (() => {
  const gl = renderer.getContext(), ext = gl.getExtension("EXT_disjoint_timer_query_webgl2");
  if (!ext) return null;
  const pending = [];
  return {
    begin() { const q = gl.createQuery(); gl.beginQuery(ext.TIME_ELAPSED_EXT, q); pending.push(q); },
    end() { gl.endQuery(ext.TIME_ELAPSED_EXT); },
    collect(into) {
      while (pending.length && gl.getQueryParameter(pending[0], gl.QUERY_RESULT_AVAILABLE)) {
        const q = pending.shift();
        if (!gl.getParameter(ext.GPU_DISJOINT_EXT) && into) into.push(gl.getQueryParameter(q, gl.QUERY_RESULT) / 1e6);
        gl.deleteQuery(q);
      }
    },
  };
})();
function timeStats(list) {
  if (!list.length) return null;
  const sorted = [...list].sort((a, b) => a - b);
  return {
    avg: +(list.reduce((s, x) => s + x, 0) / list.length).toFixed(2),
    p99: +sorted[Math.floor((sorted.length - 1) * 0.99)].toFixed(2), max: +sorted[sorted.length - 1].toFixed(2),
  };
}
let last = performance.now(), hudAt = 0, bench = null;
function loop(now) {
  const ms = now - last;
  last = now;
  draw(Math.min(ms, 100) / 1000);
  frames.push(ms);
  if (frames.length > 600) frames.shift();
  if (tiering.pending) { // 換上 8K 貼圖後的第一格花多久，代表上傳到顯示卡的停頓
    tiering.night8kFirstFrameMs = +ms.toFixed(1);
    tiering.pending = null;
  }
  if (bench) benchTick(now, ms);
  if (now - hudAt > 500 && frames.length > 10) {
    hudAt = now;
    const s = stats(frames), size = renderer.getSize(new THREE.Vector2());
    hud.innerHTML = `畫質 <b>${QUALITY[quality].label}</b>　算圖 <b>${size.x} × ${size.y}</b><br>` +
      `平均 <b>${s.avgFps}</b> 格/秒（${s.avgMs} 毫秒）<br>最慢 1% <b>${s.low1Fps}</b> 格/秒　最長 ${s.maxMs} 毫秒<br>` +
      `繪製呼叫 ${renderer.info.render.calls}　三角形 ${renderer.info.render.triangles.toLocaleString()}<br>` +
      `<span style="opacity:.6">${gpu}</span>`;
  }
  requestAnimationFrame(loop);
}

// 量測流程：暖機 3 秒，環繞 10 秒，俯衝、停留、拉回。瀏覽器的格率受螢幕更新率限制，所以看的是有沒有掉格
function startBench() {
  state.spin = true;
  state.diveTarget = 0;
  bench = { t0: performance.now(), orbit: [], dive: [], gpu: [], phase: "warmup" };
  document.getElementById("bench-result").style.display = "none";
}
function benchTick(now, ms) {
  const t = (now - bench.t0) / 1000, d = sceneData.dive.seconds;
  if (gpuTimer) gpuTimer.collect(t > 3 ? bench.gpu : null);
  if (t > 3 && t <= 13) bench.orbit.push(ms);
  if (t > 13) { bench.dive.push(ms); state.diveTarget = t < 13 + d + 2 ? 1 : 0; }
  if (t > 13 + 2 * d + 3) {
    const size = renderer.getSize(new THREE.Vector2());
    const result = {
      engine: `three.js r${THREE.REVISION}`, quality, render: `${size.x}x${size.y}`, gpu,
      orbit: stats(bench.orbit), transition: stats(bench.dive), tiering,
      gpuMs: gpuTimer ? timeStats(bench.gpu) : null,
      note: "瀏覽器的格率上限等於螢幕更新率",
    };
    bench = null;
    window.__benchResult = result;
    const el = document.getElementById("bench-result");
    el.textContent = JSON.stringify(result, null, 2);
    el.style.display = "block";
  }
}

document.querySelectorAll("[data-quality]").forEach((b) => b.addEventListener("click", () => setQuality(b.dataset.quality)));
document.getElementById("dive").addEventListener("click", (e) => {
  state.diveTarget = state.diveTarget ? 0 : 1;
  e.target.textContent = state.diveTarget ? "回到地球" : "俯衝到台灣";
});
document.getElementById("spin").addEventListener("click", (e) => { state.spin = !state.spin; e.target.classList.toggle("on", state.spin); });
document.getElementById("bench").addEventListener("click", startBench);

await setQuality(params.get("quality") in QUALITY ? params.get("quality") : "mid");
// 自動檢查用：停掉連續繪製，只畫指定的一格
window.__renderOnce = (time, lon, lat, dist, dive = 0) => {
  Object.assign(view, { lon, lat, dist });
  Object.assign(state, { time, dive, diveTarget: dive, spin: false });
  draw(0);
  return renderer.info.render.calls;
};
window.__ready = true;
if (!params.has("manual")) requestAnimationFrame((t) => { last = t; requestAnimationFrame(loop); });
if (params.has("bench")) startBench();
