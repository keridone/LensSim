import * as THREE from "three";
import { GLTFLoader } from "three/addons/loaders/GLTFLoader.js";
import { OBJLoader } from "three/addons/loaders/OBJLoader.js";

const state = {
  runs: [],
  lensModes: {},
  activeRun: null,
  sceneData: null,
  playback: null,
  rayPlayback: null,
  currentFrame: 0,
  playTimer: null,
  manualOffset: null,
  liveRayFrame: null,
  liveRequestSeq: 0,
  modelGroup: null,
  lensGroup: null,
  sensorGroup: null,
  sensorHitGroup: null,
  sensorImageMesh: null,
  sensorFrameImage: null,
  sensorFrameTexture: null,
  sensorTextureBaseCentroid: null,
  liveImaging: true,
  sensorView: "image",
  eventCanvas: null,
  eventCtx: null,
  eventMap: null,
  previousEventFrame: null,
  eventAnimationId: null,
  lastEventDrawTime: 0,
  rayGroup: null,
  renderer: null,
  scene: null,
  camera: null,
  view: null,
};

const runList = document.querySelector("#runList");
const runTitle = document.querySelector("#runTitle");
const metrics = document.querySelector("#metrics");
const imageGallery = document.querySelector("#imageGallery");
const sceneHost = document.querySelector("#sceneCanvas");
const sensorPreviewButton = document.querySelector("#sensorPreviewButton");
const sensorPreviewImage = document.querySelector("#sensorPreviewImage");
const lightbox = document.querySelector("#lightbox");
const lightboxImage = document.querySelector("#lightboxImage");
const lightboxCaption = document.querySelector("#lightboxCaption");
const lightboxClose = document.querySelector("#lightboxClose");
const refreshButton = document.querySelector("#refreshButton");
const loadModelButton = document.querySelector("#loadModelButton");
const modelFileInput = document.querySelector("#modelFileInput");
const lensModeSelect = document.querySelector("#lensModeSelect");
const runSimulationButton = document.querySelector("#runSimulationButton");
const resetCameraButton = document.querySelector("#resetCameraButton");
const fitObjectButton = document.querySelector("#fitObjectButton");
const modelStatus = document.querySelector("#modelStatus");
const playButton = document.querySelector("#playButton") || {
  textContent: "",
  addEventListener: () => {},
};
const frameSlider = document.querySelector("#frameSlider");
const frameReadout = document.querySelector("#frameReadout");
const sensorImageViewButton = document.querySelector("#sensorImageViewButton");
const eventViewButton = document.querySelector("#eventViewButton");
const eventPreview = document.querySelector("#eventPreview");
const eventCanvas = document.querySelector("#eventCanvas");
const cameraSliders = {
  x: document.querySelector("#cameraX"),
  y: document.querySelector("#cameraY"),
  z: document.querySelector("#cameraZ"),
};

const imageLabels = {
  "object_sensor_full_frame.png": "传感器完整成像",
  "object_sensor_image.png": "3D 物体与传感器成像",
  "ray_trace_three_views.png": "光线追迹三视图",
  "focus_curve.png": "自动对焦曲线",
  "psf_and_image.png": "PSF 与灰度成像",
  "event_camera_summary.png": "事件相机事件分布",
  "event_video_strip.png": "事件相机输入帧序列",
};

function formatNumber(value, digits = 3) {
  if (value === undefined || value === null || Number.isNaN(Number(value))) return "-";
  return Number(value).toFixed(digits);
}

async function fetchJson(url, options) {
  const response = await fetch(url, options);
  if (!response.ok) throw new Error(`HTTP ${response.status}`);
  return response.json();
}

async function loadRuns(preferredRun = null) {
  const payload = await fetchJson("/api/results");
  state.runs = payload.runs;
  state.lensModes = payload.lensModes || {};
  state.activeRun = preferredRun || state.activeRun || state.runs[0]?.name || null;
  renderLensModeOptions();
  renderRunList();
  if (state.activeRun) await selectRun(state.activeRun);
}

function renderLensModeOptions() {
  if (!lensModeSelect || Object.keys(state.lensModes).length === 0) return;
  const current = lensModeSelect.value || "biconvex";
  lensModeSelect.innerHTML = Object.keys(state.lensModes)
    .map((mode) => {
      const label = mode === "double_gauss" ? "双高斯" : mode === "biconvex" ? "双凸演示" : mode;
      return `<option value="${mode}">${label}</option>`;
    })
    .join("");
  lensModeSelect.value = state.lensModes[current] ? current : "biconvex";
}

function renderRunList() {
  runList.innerHTML = "";
  state.runs.forEach((run) => {
    const button = document.createElement("button");
    button.className = `run-button${run.name === state.activeRun ? " active" : ""}`;
    const focus = run.summary?.results?.focus_analysis?.focus_found;
    button.innerHTML = `<strong>${run.name}</strong><span>${run.images.length} images · focus ${focus ? "ok" : "check"}</span>`;
    button.addEventListener("click", () => selectRun(run.name));
    runList.appendChild(button);
  });
}

async function selectRun(runName) {
  stopPlayback();
  state.manualOffset = null;
  state.liveRayFrame = null;
  resetEventState();
  state.activeRun = runName;
  renderRunList();
  const run = state.runs.find((item) => item.name === runName);
  runTitle.textContent = runName;
  renderMetrics(run?.summary || {});
  renderGallery(run);
  renderSensorPreview(run);
  state.sceneData = await fetchJson(`/api/scene?run=${encodeURIComponent(runName)}`);
  const runLensMode = state.sceneData?.summary?.parameters?.lens_mode || run?.summary?.parameters?.lens_mode;
  if (lensModeSelect && runLensMode && lensModeSelect.querySelector(`option[value="${runLensMode}"]`)) {
    lensModeSelect.value = runLensMode;
  }
  state.playback = await fetchJson(`/api/playback?run=${encodeURIComponent(runName)}`);
  state.rayPlayback = await fetchJson(`/api/ray-paths?run=${encodeURIComponent(runName)}`);
  renderSceneData();
  setupPlayback();
}

function renderMetrics(summary) {
  const results = summary.results || {};
  const focus = results.focus_analysis || {};
  const rows = [
    ["最佳传感器 x", `${formatNumber(results.best_sensor_x_mm)} mm`],
    ["焦点状态", focus.focus_found ? "已对焦" : "未找到"],
    ["RMS spot", `${formatNumber(focus.best_rms_radius_mm, 4)} mm`],
    ["物体点数", results.object_point_count ?? "-"],
    ["物体光线", results.object_total_rays ?? "-"],
    ["命中率", `${formatNumber((results.object_sensor_hit_rate ?? 0) * 100, 1)}%`],
    ["事件数", results.event_camera?.event_count ?? "-"],
    ["活跃像素", results.event_camera?.active_pixel_count ?? "-"],
  ];
  metrics.innerHTML = rows.map(([key, value]) => `<dt>${key}</dt><dd>${value}</dd>`).join("");
}

function renderGallery(run) {
  imageGallery.innerHTML = "";
  if (!run) return;
  const order = [
    "object_sensor_full_frame.png",
    "object_sensor_image.png",
    "ray_trace_three_views.png",
    "focus_curve.png",
    "psf_and_image.png",
    "event_video_strip.png",
    "event_camera_summary.png",
  ];
  const sortedImages = [...run.images].sort((a, b) => {
    const ia = order.includes(a) ? order.indexOf(a) : 99;
    const ib = order.includes(b) ? order.indexOf(b) : 99;
    return ia - ib || a.localeCompare(b);
  });
  sortedImages.forEach((imageName) => {
    const figure = document.createElement("figure");
    figure.className = "image-card";
    figure.innerHTML = `
      <img src="/outputs/${run.name}/${imageName}" alt="${imageLabels[imageName] || imageName}" loading="lazy" />
      <figcaption>${imageLabels[imageName] || imageName}</figcaption>
    `;
    figure.addEventListener("click", () => openLightbox(`/outputs/${run.name}/${imageName}`, imageLabels[imageName] || imageName));
    imageGallery.appendChild(figure);
  });
}

function renderSensorPreview(run) {
  if (!run) return;
  const preferred = run.images.includes("object_sensor_full_frame.png")
    ? "object_sensor_full_frame.png"
    : run.images.includes("object_sensor_image.png")
      ? "object_sensor_image.png"
      : run.images[0];
  const src = preferred ? `/outputs/${run.name}/${preferred}` : "";
  sensorPreviewImage.src = src;
  sensorPreviewImage.alt = imageLabels[preferred] || "传感器完整成像";
  sensorPreviewButton.onclick = () => openLightbox(src, imageLabels[preferred] || "传感器完整成像");
}

function setSensorView(view) {
  state.sensorView = view;
  const showEvent = view === "event";
  sensorPreviewButton.hidden = showEvent;
  eventPreview.hidden = !showEvent;
  sensorImageViewButton?.classList.toggle("active", !showEvent);
  eventViewButton?.classList.toggle("active", showEvent);
  if (showEvent) drawEventMap();
}

function openLightbox(src, caption) {
  if (!src) return;
  lightboxImage.src = src;
  lightboxImage.alt = caption;
  lightboxCaption.textContent = caption;
  lightbox.classList.add("open");
  lightbox.setAttribute("aria-hidden", "false");
}

function closeLightbox() {
  lightbox.classList.remove("open");
  lightbox.setAttribute("aria-hidden", "true");
  lightboxImage.src = "";
}

function resetEventState() {
  if (!state.eventMap) return;
  state.eventMap.fill(0);
  state.previousEventFrame = null;
  drawEventMap();
}

function sampleImageToGray(image) {
  if (!state.eventCtx || !image?.naturalWidth || !image?.naturalHeight) return null;
  const { width, height } = state.eventCanvas;
  const canvas = document.createElement("canvas");
  canvas.width = width;
  canvas.height = height;
  const ctx = canvas.getContext("2d", { willReadFrequently: true });
  ctx.drawImage(image, 0, 0, width, height);
  const data = ctx.getImageData(0, 0, width, height).data;
  const gray = new Float32Array(width * height);
  for (let i = 0, j = 0; i < data.length; i += 4, j += 1) {
    gray[j] = (0.2126 * data[i] + 0.7152 * data[i + 1] + 0.0722 * data[i + 2]) / 255;
  }
  return gray;
}

function updateEventFromImage(image) {
  if (!state.eventMap) return;
  const gray = sampleImageToGray(image);
  if (!gray) return;
  if (!state.previousEventFrame) {
    state.previousEventFrame = gray;
    drawEventMap();
    return;
  }

  const threshold = 0.08;
  for (let i = 0; i < gray.length; i += 1) {
    const delta = Math.abs(gray[i] - state.previousEventFrame[i]);
    if (delta > threshold) {
      state.eventMap[i] = Math.min(1, state.eventMap[i] + Math.min(1, delta * 5.5));
    }
  }
  state.previousEventFrame = gray;
  drawEventMap();
}

function animateEventCanvas() {
  if (!state.eventCtx || !state.eventMap) return;
  const now = performance.now();
  const dt = Math.min(0.08, (now - state.lastEventDrawTime) / 1000);
  state.lastEventDrawTime = now;
  const decay = Math.exp(-dt / 0.55);
  let active = false;
  for (let i = 0; i < state.eventMap.length; i += 1) {
    state.eventMap[i] *= decay;
    if (state.eventMap[i] > 0.01) active = true;
  }
  if (active || state.sensorView === "event") drawEventMap();
  state.eventAnimationId = requestAnimationFrame(animateEventCanvas);
}

function drawEventMap() {
  if (!state.eventCtx || !state.eventMap) return;
  const { width, height } = state.eventCanvas;
  const imageData = state.eventCtx.createImageData(width, height);
  for (let i = 0, p = 0; i < state.eventMap.length; i += 1, p += 4) {
    const v = Math.max(0, Math.min(1, state.eventMap[i]));
    imageData.data[p] = Math.round(60 * v);
    imageData.data[p + 1] = Math.round(225 * v);
    imageData.data[p + 2] = Math.round(190 * v);
    imageData.data[p + 3] = Math.round(255 * Math.min(1, v * 1.8));
  }
  state.eventCtx.fillStyle = "#050606";
  state.eventCtx.fillRect(0, 0, width, height);
  state.eventCtx.putImageData(imageData, 0, 0);
}

function initScene() {
  state.scene = new THREE.Scene();
  state.scene.background = new THREE.Color(0x080a0b);

  state.camera = new THREE.PerspectiveCamera(46, 1, 0.1, 1200);
  state.camera.up.set(0, 0, 1);
  state.camera.position.set(150, 115, 95);

  state.renderer = new THREE.WebGLRenderer({ antialias: true });
  state.renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
  sceneHost.appendChild(state.renderer.domElement);
  initEventCanvas();

  state.view = new ViewController(state.camera, state.renderer.domElement);
  state.view.lookAt(new THREE.Vector3(-80, 0, 0));

  const ambient = new THREE.AmbientLight(0xffffff, 0.58);
  const key = new THREE.DirectionalLight(0xffffff, 1.35);
  key.position.set(80, 110, 120);
  state.scene.add(ambient, key);

  const grid = new THREE.GridHelper(360, 24, 0x2b383c, 0x1d272b);
  grid.rotation.x = Math.PI / 2;
  state.scene.add(grid);
  state.scene.add(new THREE.AxesHelper(45));

  state.modelGroup = new THREE.Group();
  state.scene.add(state.modelGroup);
  createDefaultModel();

  window.addEventListener("resize", resizeScene);
  Object.values(cameraSliders).forEach((slider) => slider.addEventListener("input", updateCameraFromSliders));
  resizeScene();
  animate();
}

function initEventCanvas() {
  if (!eventCanvas) return;
  state.eventCanvas = eventCanvas;
  state.eventCtx = eventCanvas.getContext("2d", { willReadFrequently: true });
  state.eventMap = new Float32Array(eventCanvas.width * eventCanvas.height);
  state.previousEventFrame = null;
  state.lastEventDrawTime = performance.now();
  animateEventCanvas();
}

function resizeScene() {
  const rect = sceneHost.getBoundingClientRect();
  state.camera.aspect = rect.width / Math.max(1, rect.height);
  state.camera.updateProjectionMatrix();
  state.renderer.setSize(rect.width, rect.height);
}

function animate() {
  requestAnimationFrame(animate);
  state.renderer.render(state.scene, state.camera);
}

class ViewController {
  constructor(camera, element) {
    this.camera = camera;
    this.element = element;
    this.mode = null;
    this.last = { x: 0, y: 0 };
    this.worldUp = new THREE.Vector3(0, 0, 1);
    this.direction = new THREE.Vector3();
    this.right = new THREE.Vector3();
    this.panUp = new THREE.Vector3();

    element.addEventListener("contextmenu", (event) => event.preventDefault());
    element.addEventListener("pointerdown", (event) => this.onPointerDown(event));
    element.addEventListener("pointermove", (event) => this.onPointerMove(event));
    element.addEventListener("pointerup", () => this.onPointerUp());
    element.addEventListener("pointercancel", () => this.onPointerUp());
    element.addEventListener("wheel", (event) => this.onWheel(event), { passive: false });
  }

  lookAt(target) {
    this.camera.lookAt(target);
  }

  onPointerDown(event) {
    this.mode = event.button === 2 ? "pan" : "rotate";
    this.last.x = event.clientX;
    this.last.y = event.clientY;
    this.element.setPointerCapture(event.pointerId);
  }

  onPointerMove(event) {
    if (!this.mode) return;
    const dx = event.clientX - this.last.x;
    const dy = event.clientY - this.last.y;
    this.last.x = event.clientX;
    this.last.y = event.clientY;
    if (this.mode === "rotate") this.rotateView(dx, dy);
    else this.panView(dx, dy);
    syncSlidersFromCamera();
  }

  onPointerUp() {
    this.mode = null;
  }

  onWheel(event) {
    event.preventDefault();
    this.camera.getWorldDirection(this.direction);
    this.camera.position.addScaledVector(this.direction, -event.deltaY * 0.08);
    syncSlidersFromCamera();
  }

  rotateView(dx, dy) {
    const sensitivity = 0.0045;
    this.camera.getWorldDirection(this.direction).normalize();
    this.direction.applyAxisAngle(this.worldUp, -dx * sensitivity);
    this.right.crossVectors(this.direction, this.worldUp).normalize();
    const pitched = this.direction.clone().applyAxisAngle(this.right, -dy * sensitivity);
    if (Math.abs(pitched.dot(this.worldUp)) < 0.96) this.direction.copy(pitched);
    this.camera.lookAt(this.camera.position.clone().add(this.direction));
  }

  panView(dx, dy) {
    this.camera.getWorldDirection(this.direction).normalize();
    this.right.crossVectors(this.direction, this.worldUp).normalize();
    this.panUp.crossVectors(this.right, this.direction).normalize();
    const scale = Math.max(0.06, this.camera.position.length() * 0.0012);
    this.camera.position.addScaledVector(this.right, -dx * scale);
    this.camera.position.addScaledVector(this.panUp, dy * scale);
  }
}

function clearSceneGroup(group) {
  if (!group) return;
  group.traverse((child) => {
    child.geometry?.dispose?.();
    if (Array.isArray(child.material)) child.material.forEach((material) => material.dispose?.());
    else child.material?.dispose?.();
  });
  group.clear();
}

function renderSceneData() {
  clearSceneGroup(state.lensGroup);
  clearSceneGroup(state.sensorGroup);
  clearSceneGroup(state.modelGroup);
  clearSceneGroup(state.rayGroup);
  state.lensGroup = new THREE.Group();
  state.sensorGroup = new THREE.Group();
  state.rayGroup = new THREE.Group();
  addSimulationPreviewPoints(state.sceneData?.objectPoints || []);
  addLensModel();
  addSensorModel();
  addCameraModel();
  state.scene.add(state.lensGroup, state.sensorGroup, state.rayGroup);
  modelStatus.textContent = "显示当前模拟结果使用的物体采样点";
}

function createDefaultModel() {
  clearSceneGroup(state.modelGroup);
  const group = new THREE.Group();
  const material = new THREE.LineBasicMaterial({ color: 0xf6c85f });
  const points = [
    [-228, -11, -11], [-228, 11, -11], [-228, 11, 11], [-228, -11, 11],
    [-172, -11, -11], [-172, 11, -11], [-172, 11, 11], [-172, -11, 11],
  ].map(([x, y, z]) => new THREE.Vector3(x, y, z));
  const edges = [[0, 1], [1, 2], [2, 3], [3, 0], [4, 5], [5, 6], [6, 7], [7, 4], [0, 4], [1, 5], [2, 6], [3, 7], [0, 6], [1, 7]];
  edges.forEach(([a, b]) => {
    const geometry = new THREE.BufferGeometry().setFromPoints([points[a], points[b]]);
    group.add(new THREE.Line(geometry, material));
  });
  state.modelGroup.add(group);
  modelStatus.textContent = "未加载外部模型，正在显示默认线框模型";
}

async function loadModelFile(file) {
  const ext = file.name.split(".").pop()?.toLowerCase();
  const url = URL.createObjectURL(file);
  try {
    let object;
    if (ext === "glb" || ext === "gltf") {
      const loader = new GLTFLoader();
      const gltf = await loader.loadAsync(url);
      object = gltf.scene;
    } else if (ext === "obj") {
      const loader = new OBJLoader();
      object = await loader.loadAsync(url);
    } else {
      throw new Error("仅支持 .glb、.gltf、.obj 模型文件");
    }
    if (ext === "obj") {
      const content = await file.text();
      const result = await fetchJson("/api/model", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ name: file.name, content }),
      });
      if (!result.ok) throw new Error(result.error || "模型上传失败");
      clearSceneGroup(state.modelGroup);
      addSimulationPreviewPoints(result.previewPoints || []);
      modelStatus.textContent = `已加载并设为仿真目标：${file.name}`;
    } else {
      clearSceneGroup(state.modelGroup);
      normalizeModel(object);
      state.modelGroup.add(object);
      modelStatus.textContent = `已加载预览模型：${file.name}；参与仿真请使用 OBJ 格式`;
    }
    fitObject();
  } catch (error) {
    modelStatus.textContent = `模型加载失败：${error.message}`;
  } finally {
    URL.revokeObjectURL(url);
  }
}

function addSimulationPreviewPoints(points) {
  const geometry = new THREE.BufferGeometry();
  const positions = [];
  const colors = [];
  points.forEach(([x, y, z, intensity]) => {
    positions.push(x, y, z);
    const v = 0.5 + 0.5 * Number(intensity || 1);
    colors.push(v, 0.72 * v, 0.28 + 0.5 * v);
  });
  geometry.setAttribute("position", new THREE.Float32BufferAttribute(positions, 3));
  geometry.setAttribute("color", new THREE.Float32BufferAttribute(colors, 3));
  state.modelGroup.add(new THREE.Points(geometry, new THREE.PointsMaterial({ size: 1.9, vertexColors: true, sizeAttenuation: true })));
}

function normalizeModel(object) {
  const box = new THREE.Box3().setFromObject(object);
  const size = box.getSize(new THREE.Vector3());
  const center = box.getCenter(new THREE.Vector3());
  const largest = Math.max(size.x, size.y, size.z, 1);
  const scale = 62 / largest;
  object.position.sub(center);
  object.scale.multiplyScalar(scale);
  object.position.x -= 200;
  object.traverse((child) => {
    if (child.isMesh && !child.material) {
      child.material = new THREE.MeshStandardMaterial({ color: 0xf6c85f, roughness: 0.55 });
    }
  });
}

function addLensModel() {
  const lens = state.sceneData?.lens;
  if (!lens) return;
  lens.surfaces.forEach((surface) => {
    const geometry = new THREE.RingGeometry(surface.apertureRadius * 0.94, surface.apertureRadius, 96);
    const material = new THREE.MeshBasicMaterial({ color: 0x47d7ff, transparent: true, opacity: 0.58, side: THREE.DoubleSide });
    const ring = new THREE.Mesh(geometry, material);
    ring.position.x = surface.xVertex;
    ring.rotation.y = Math.PI / 2;
    state.lensGroup.add(ring);
  });
  const body = new THREE.Mesh(
    new THREE.CylinderGeometry(12, 12, 8, 96, 1, true),
    new THREE.MeshPhysicalMaterial({ color: 0x6bd4ff, roughness: 0.18, transmission: 0.45, transparent: true, opacity: 0.35, side: THREE.DoubleSide })
  );
  body.position.x = 4;
  body.rotation.z = Math.PI / 2;
  state.lensGroup.add(body);

  const stop = new THREE.Mesh(
    new THREE.RingGeometry(lens.stop.radius, lens.stop.radius + 0.7, 96),
    new THREE.MeshBasicMaterial({ color: 0xf6c85f, side: THREE.DoubleSide })
  );
  stop.position.x = lens.stop.x;
  stop.rotation.y = Math.PI / 2;
  state.lensGroup.add(stop);
}

function createSensorYZPlaneGeometry(sensor, invertImage = false) {
  const geometry = new THREE.BufferGeometry();
  const y0 = -sensor.halfWidthY;
  const y1 = sensor.halfWidthY;
  const z0 = -sensor.halfWidthZ;
  const z1 = sensor.halfWidthZ;
  const uv = invertImage
    ? [
        1, 1,
        0, 1,
        0, 0,
        1, 0,
      ]
    : [
        0, 0,
        1, 0,
        1, 1,
        0, 1,
      ];
  geometry.setAttribute(
    "position",
    new THREE.Float32BufferAttribute(
      [
        0, y0, z0,
        0, y1, z0,
        0, y1, z1,
        0, y0, z1,
      ],
      3
    )
  );
  geometry.setAttribute(
    "uv",
    new THREE.Float32BufferAttribute(uv, 2)
  );
  geometry.setIndex([0, 1, 2, 0, 2, 3]);
  geometry.computeVertexNormals();
  return geometry;
}

function addSensorModel() {
  const sensor = state.sceneData?.lens?.sensor;
  if (!sensor) return;
  const plane = new THREE.Mesh(
    createSensorYZPlaneGeometry(sensor),
    new THREE.MeshBasicMaterial({ color: 0x2fe3bf, transparent: true, opacity: 0.28, side: THREE.DoubleSide })
  );
  plane.position.x = sensor.x;
  state.sensorGroup.add(plane);

  state.sensorFrameImage = new Image();
  state.sensorFrameTexture = new THREE.Texture(state.sensorFrameImage);
  state.sensorFrameTexture.colorSpace = THREE.SRGBColorSpace;
  state.sensorFrameTexture.flipY = false;
  state.sensorFrameImage.onload = () => {
    state.sensorFrameTexture.needsUpdate = true;
  };
  state.sensorTextureBaseCentroid = null;

  state.sensorImageMesh = new THREE.Mesh(
    createSensorYZPlaneGeometry(sensor, true),
    new THREE.MeshBasicMaterial({
      map: state.sensorFrameTexture,
      transparent: true,
      opacity: 0.92,
      side: THREE.DoubleSide,
      depthWrite: false,
    })
  );
  state.sensorImageMesh.position.x = sensor.x + 0.24;
  state.sensorGroup.add(state.sensorImageMesh);

  state.sensorHitGroup = new THREE.Group();
  state.sensorGroup.add(state.sensorHitGroup);
}

function addCameraModel() {
  const sensor = state.sceneData?.lens?.sensor;
  if (!sensor) return;
  const group = new THREE.Group();
  group.position.set(sensor.x + 18, 0, 0);
  const body = new THREE.Mesh(new THREE.BoxGeometry(10, 28, 22), new THREE.MeshStandardMaterial({ color: 0x3a444a, roughness: 0.65 }));
  const mount = new THREE.Mesh(new THREE.CylinderGeometry(8, 8, 7, 48), new THREE.MeshStandardMaterial({ color: 0x56646b, roughness: 0.45 }));
  mount.rotation.z = Math.PI / 2;
  mount.position.x = -8;
  group.add(body, mount);
  state.sensorGroup.add(group);
}

function setupPlayback() {
  const frameCount = state.playback?.frameCount || 0;
  state.currentFrame = 0;
  frameSlider.max = Math.max(0, frameCount - 1);
  frameSlider.value = 0;
  updatePlaybackFrame(0);
}

function frameOffset(frameIndex) {
  const frameCount = Math.max(1, state.playback?.frameCount || 1);
  const alpha = frameIndex / Math.max(1, frameCount - 1);
  const shift = state.playback?.motion?.objectShiftMmYZ || [0, 0];
  return new THREE.Vector3(0, shift[0] * alpha, shift[1] * alpha);
}

function updatePlaybackFrame(frameIndex) {
  state.liveRayFrame = null;
  state.manualOffset = null;
  const frameCount = state.playback?.frameCount || 0;
  const idx = Math.max(0, Math.min(frameIndex, Math.max(0, frameCount - 1)));
  state.currentFrame = idx;
  frameSlider.value = idx;
  frameReadout.textContent = frameCount ? `${idx + 1} / ${frameCount}` : "0 / 0";
  const offset = frameOffset(idx);

  if (state.activeRun && frameCount) {
    const frameSrc = sensorFrameSource(idx, offset);
    sensorPreviewImage.src = frameSrc;
    updateSensorPlaneImage(frameSrc, idx);
    sensorPreviewButton.onclick = () => openLightbox(sensorPreviewImage.src, `成像帧 ${idx + 1}`);
  }

  if (state.modelGroup) state.modelGroup.position.copy(offset);
  updateRayPaths(idx, offset);
  updateSensorHitPoints(idx);
}

async function updateManualObjectPosition(offset) {
  if (!state.activeRun) return;
  stopPlayback();
  state.manualOffset = offset.clone();
  state.currentFrame = -1;
  frameSlider.value = 0;
  frameReadout.textContent = `y ${offset.y.toFixed(1)} / z ${offset.z.toFixed(1)} mm`;
  if (state.modelGroup) state.modelGroup.position.copy(offset);

  const requestSeq = ++state.liveRequestSeq;
  const frameSrc = sensorFrameSource(0, offset);
  sensorPreviewImage.src = frameSrc;
  updateSensorPlaneImage(frameSrc, 0);
  sensorPreviewButton.onclick = () => openLightbox(sensorPreviewImage.src, "实时成像");

  try {
    const rays = await fetchJson(
      `/api/live-rays?run=${encodeURIComponent(state.activeRun)}` +
        `&shiftY=${encodeURIComponent(offset.y.toFixed(4))}` +
        `&shiftZ=${encodeURIComponent(offset.z.toFixed(4))}` +
        `&_=${Date.now()}`
    );
    if (requestSeq !== state.liveRequestSeq) return;
    state.liveRayFrame = rays.frame || null;
    updateRayPaths(0, offset);
    updateSensorHitPoints(0);
  } catch (error) {
    console.error(error);
  }
}

function handleObjectMoveKey(event) {
  const keys = new Set(["ArrowLeft", "ArrowRight", "ArrowUp", "ArrowDown"]);
  if (!keys.has(event.key)) return;
  if (event.target?.tagName === "INPUT") return;
  event.preventDefault();

  const step = event.shiftKey ? 5.0 : 1.0;
  const base = state.manualOffset?.clone() || frameOffset(Math.max(0, state.currentFrame));
  if (event.key === "ArrowLeft") base.y -= step;
  if (event.key === "ArrowRight") base.y += step;
  if (event.key === "ArrowUp") base.z += step;
  if (event.key === "ArrowDown") base.z -= step;
  updateManualObjectPosition(base);
}

function sensorFrameSource(frameIndex, offset) {
  if (!state.liveImaging) {
    return `/api/frame?run=${encodeURIComponent(state.activeRun)}&idx=${frameIndex}&_=${Date.now()}`;
  }
  const imageShiftY = state.manualOffset ? -offset.y : offset.y;
  return (
    `/api/live-frame?run=${encodeURIComponent(state.activeRun)}` +
    `&shiftY=${encodeURIComponent(imageShiftY.toFixed(4))}` +
    `&shiftZ=${encodeURIComponent(offset.z.toFixed(4))}` +
    `&samples=8&size=192&_=${Date.now()}`
  );
}

function updateSensorPlaneImage(frameSrc, frameIndex) {
  if (!state.sensorFrameImage || !frameSrc) return;
  updateSensorTextureOffset(frameIndex);
  state.sensorFrameImage.src = frameSrc;
}

function updateSensorTextureOffset(frameIndex) {
  if (!state.sensorFrameTexture || !state.sceneData?.lens?.sensor) return;
  if (state.manualOffset) {
    state.sensorFrameTexture.offset.set(0, 0);
    state.sensorFrameTexture.needsUpdate = true;
    return;
  }
  const centroid = sensorRayCentroid(frameIndex);
  if (!centroid) {
    state.sensorFrameTexture.offset.set(0, 0);
    return;
  }

  if (!state.sensorTextureBaseCentroid) {
    state.sensorTextureBaseCentroid = centroid;
  }

  const sensor = state.sceneData.lens.sensor;
  const deltaY = (centroid.y - state.sensorTextureBaseCentroid.y) / (2 * sensor.halfWidthY);
  const deltaZ = (centroid.z - state.sensorTextureBaseCentroid.z) / (2 * sensor.halfWidthZ);
  state.sensorFrameTexture.offset.set(2 * deltaY, 2 * deltaZ);
  state.sensorFrameTexture.needsUpdate = true;
}

function sensorRayCentroid(frameIndex) {
  const liveFrame = state.liveRayFrame;
  if (liveFrame?.rays?.length) return sensorRayCentroidFromFrame(liveFrame);
  const frameCount = state.rayPlayback?.frames?.length || 0;
  const frame = frameCount ? state.rayPlayback.frames[Math.min(frameIndex, frameCount - 1)] : null;
  if (!frame?.rays?.length) return null;
  return sensorRayCentroidFromFrame(frame);
}

function sensorRayCentroidFromFrame(frame) {
  let y = 0;
  let z = 0;
  let count = 0;
  frame.rays.forEach((ray) => {
    if (!ray.hitSensor || !ray.path?.length) return;
    const point = ray.path[ray.path.length - 1];
    y += Number(point[1]);
    z += Number(point[2]);
    count += 1;
  });
  if (!count) return null;
  return { y: y / count, z: z / count };
}

function updateSensorHitPoints(frameIndex) {
  clearSceneGroup(state.sensorHitGroup);
  const sensor = state.sceneData?.lens?.sensor;
  const frameCount = state.rayPlayback?.frames?.length || 0;
  const frame = state.liveRayFrame || (frameCount ? state.rayPlayback.frames[Math.min(frameIndex, frameCount - 1)] : null);
  if (!sensor || !frame?.rays?.length) return;

  const positions = [];
  frame.rays.forEach((ray) => {
    if (!ray.hitSensor || !ray.path?.length) return;
    const [x, y, z] = ray.path[ray.path.length - 1];
    positions.push(Math.max(x, sensor.x + 0.38), y, z);
  });
  if (!positions.length) return;

  const geometry = new THREE.BufferGeometry();
  geometry.setAttribute("position", new THREE.Float32BufferAttribute(positions, 3));
  state.sensorHitGroup.add(
    new THREE.Points(
      geometry,
      new THREE.PointsMaterial({ color: 0xffffff, size: 0.52, transparent: true, opacity: 0.9 })
    )
  );
}

function updateRayPaths(frameIndex, offset) {
  clearSceneGroup(state.rayGroup);
  if (!state.sceneData?.lens || !state.sceneData?.objectPoints?.length) return;
  if (state.liveRayFrame?.rays?.length) {
    drawRayFrame(state.liveRayFrame);
    return;
  }
  if (state.rayPlayback?.frames?.length) {
    addTrueRayPaths(frameIndex);
    return;
  }

  const lens = state.sceneData.lens;
  const sensor = lens.sensor;
  const stop = new THREE.Vector3(lens.stop.x, 0, 0);
  const material = new THREE.LineBasicMaterial({ color: 0xf6c85f, transparent: true, opacity: 0.42 });
  const points = state.sceneData.objectPoints;
  const sampleCount = Math.min(18, points.length);
  const step = Math.max(1, Math.floor(points.length / sampleCount));

  for (let i = 0; i < points.length; i += step) {
    if (state.rayGroup.children.length >= sampleCount) break;
    const [x, y, z] = points[i];
    const objectPoint = new THREE.Vector3(x + offset.x, y + offset.y, z + offset.z);
    const sensorPoint = projectThroughStop(objectPoint, stop, sensor.x);
    const geometry = new THREE.BufferGeometry().setFromPoints([objectPoint, stop, sensorPoint]);
    state.rayGroup.add(new THREE.Line(geometry, material));
  }
}

function addTrueRayPaths(frameIndex) {
  const frame = state.rayPlayback.frames[Math.min(frameIndex, state.rayPlayback.frames.length - 1)];
  if (!frame?.rays?.length) return;
  drawRayFrame(frame);
}

function drawRayFrame(frame) {
  const hitMaterial = new THREE.LineBasicMaterial({ color: 0xf6c85f, transparent: true, opacity: 0.55 });
  const clippedMaterial = new THREE.LineBasicMaterial({ color: 0xff6b6b, transparent: true, opacity: 0.38 });
  const surfaceMaterial = new THREE.PointsMaterial({ color: 0xffffff, size: 0.65, transparent: true, opacity: 0.72 });
  const interactionPositions = [];

  frame.rays.forEach((ray) => {
    if (!ray.path || ray.path.length < 2) return;
    const points = ray.path.map(([x, y, z]) => new THREE.Vector3(x, y, z));
    const geometry = new THREE.BufferGeometry().setFromPoints(points);
    state.rayGroup.add(new THREE.Line(geometry, ray.hitSensor ? hitMaterial : clippedMaterial));

    points.slice(1, -1).forEach((point) => {
      interactionPositions.push(point.x, point.y, point.z);
    });
  });

  if (interactionPositions.length) {
    const geometry = new THREE.BufferGeometry();
    geometry.setAttribute("position", new THREE.Float32BufferAttribute(interactionPositions, 3));
    state.rayGroup.add(new THREE.Points(geometry, surfaceMaterial));
  }
}

function projectThroughStop(objectPoint, stopPoint, sensorX) {
  const dx = stopPoint.x - objectPoint.x;
  if (Math.abs(dx) < 1e-6) return new THREE.Vector3(sensorX, 0, 0);
  const t = (sensorX - objectPoint.x) / dx;
  return new THREE.Vector3(
    sensorX,
    objectPoint.y + (stopPoint.y - objectPoint.y) * t,
    objectPoint.z + (stopPoint.z - objectPoint.z) * t
  );
}

function updateCameraFromSliders() {
  state.camera.position.set(Number(cameraSliders.x.value), Number(cameraSliders.y.value), Number(cameraSliders.z.value));
}

function syncSlidersFromCamera() {
  cameraSliders.x.value = THREE.MathUtils.clamp(state.camera.position.x, Number(cameraSliders.x.min), Number(cameraSliders.x.max));
  cameraSliders.y.value = THREE.MathUtils.clamp(state.camera.position.y, Number(cameraSliders.y.min), Number(cameraSliders.y.max));
  cameraSliders.z.value = THREE.MathUtils.clamp(state.camera.position.z, Number(cameraSliders.z.min), Number(cameraSliders.z.max));
}

function resetCamera() {
  cameraSliders.x.value = 150;
  cameraSliders.y.value = 115;
  cameraSliders.z.value = 95;
  updateCameraFromSliders();
  state.view.lookAt(new THREE.Vector3(-80, 0, 0));
}

function fitObject() {
  const box = new THREE.Box3().setFromObject(state.modelGroup);
  if (box.isEmpty()) return;
  const center = box.getCenter(new THREE.Vector3());
  state.view.lookAt(center);
}

async function runSimulation() {
  const requestedLensMode = lensModeSelect?.value || "biconvex";
  runSimulationButton.classList.add("is-busy");
  runSimulationButton.textContent = "运行中...";
  try {
    const payload = await fetchJson("/api/run", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ lensMode: requestedLensMode }),
    });
    state.runs = payload.runs || [];
    const matchingLatest = state.runs.find(
      (run) => run.summary?.parameters?.lens_mode === requestedLensMode,
    );
    const latest = matchingLatest?.name || state.runs[0]?.name || state.activeRun;
    await loadRuns(latest);
    if (lensModeSelect?.querySelector(`option[value="${requestedLensMode}"]`)) {
      lensModeSelect.value = requestedLensMode;
    }
    if (!payload.ok) {
      console.error(payload.stderr || payload.stdout);
      runSimulationButton.textContent = "运行失败";
      setTimeout(() => (runSimulationButton.textContent = "运行程序"), 1800);
      return;
    }
  } finally {
    runSimulationButton.classList.remove("is-busy");
    runSimulationButton.textContent = "运行程序";
  }
}

function stopPlayback() {
  if (!state.playTimer) return;
  clearInterval(state.playTimer);
  state.playTimer = null;
  playButton.textContent = "播放";
}

function togglePlayback() {
  if (state.playTimer) {
    stopPlayback();
    return;
  }

  playButton.textContent = "暂停";
  state.playTimer = setInterval(() => {
    const frameCount = state.playback?.frameCount || 0;
    if (!frameCount) return;
    const next = (state.currentFrame + 1) % frameCount;
    updatePlaybackFrame(next);
  }, 180);
}

refreshButton.addEventListener("click", () => loadRuns());
loadModelButton.addEventListener("click", () => modelFileInput.click());
modelFileInput.addEventListener("change", () => {
  const file = modelFileInput.files?.[0];
  if (file) loadModelFile(file);
  modelFileInput.value = "";
});
runSimulationButton.addEventListener("click", runSimulation);
resetCameraButton.addEventListener("click", resetCamera);
fitObjectButton.addEventListener("click", fitObject);
playButton.addEventListener("click", togglePlayback);
frameSlider.addEventListener("input", () => updatePlaybackFrame(Number(frameSlider.value)));
sensorImageViewButton?.addEventListener("click", () => setSensorView("image"));
eventViewButton?.addEventListener("click", () => setSensorView("event"));
sensorPreviewImage.addEventListener("load", () => updateEventFromImage(sensorPreviewImage));
lightboxClose.addEventListener("click", closeLightbox);
lightbox.addEventListener("click", (event) => {
  if (event.target === lightbox) closeLightbox();
});
window.addEventListener("keydown", (event) => {
  if (event.key === "Escape") closeLightbox();
  handleObjectMoveKey(event);
});

initScene();
loadRuns().catch((error) => {
  runTitle.textContent = "加载失败";
  console.error(error);
});
