const state = {
  runs: [],
  activeRun: null,
  payload: null,
  frameIndex: 0,
  timer: null,
};

const runSelect = document.querySelector("#focusRunSelect");
const reloadButton = document.querySelector("#focusReloadButton");
const title = document.querySelector("#focusTitle");
const badge = document.querySelector("#focusBadge");
const canvas = document.querySelector("#focusRayCanvas");
const ctx = canvas.getContext("2d");
const sensorImage = document.querySelector("#focusSensorImage");
const metrics = document.querySelector("#focusMetrics");
const playButton = document.querySelector("#focusPlayButton");
const slider = document.querySelector("#focusFrameSlider");
const readout = document.querySelector("#focusFrameReadout");
const timeline = document.querySelector("#focusTimeline");

async function fetchJson(url, options) {
  const response = await fetch(url, options);
  if (!response.ok) throw new Error(`HTTP ${response.status}`);
  return response.json();
}

function formatNumber(value, digits = 3) {
  if (value === undefined || value === null || Number.isNaN(Number(value))) return "-";
  return Number(value).toFixed(digits);
}

async function loadRuns(preferredRun = null) {
  const payload = await fetchJson("/api/results");
  state.runs = payload.runs || [];
  state.activeRun = preferredRun || state.activeRun || state.runs[0]?.name || null;
  renderRunSelect();
  if (state.activeRun) await loadFocusPayload(state.activeRun);
}

function renderRunSelect() {
  runSelect.innerHTML = state.runs
    .map((run) => {
      const mode = run.summary?.parameters?.lens_mode || "biconvex";
      const selected = run.name === state.activeRun ? " selected" : "";
      return `<option value="${run.name}"${selected}>${run.name} (${mode})</option>`;
    })
    .join("");
}

async function loadFocusPayload(runName) {
  stopPlayback();
  state.activeRun = runName;
  runSelect.value = runName;
  title.textContent = "正在计算二维对焦回放...";
  state.payload = await fetchJson(`/api/focus-2d?run=${encodeURIComponent(runName)}`);
  state.frameIndex = 0;
  slider.max = Math.max(0, (state.payload.frames?.length || 1) - 1);
  slider.value = 0;
  renderTimeline();
  updateFrame(0);
}

function renderTimeline() {
  const frames = state.payload?.frames || [];
  timeline.innerHTML = "";
  let bestIndex = 0;
  frames.forEach((frame, index) => {
    if ((frame.sharpness || 0) > (frames[bestIndex]?.sharpness || 0)) bestIndex = index;
  });
  frames.forEach((frame, index) => {
    const marker = document.createElement("button");
    marker.className = `focus-timeline-dot${index === bestIndex ? " best" : ""}`;
    marker.style.setProperty("--sharpness", String(frame.sharpness || 0));
    marker.title = `x=${formatNumber(frame.sensorX)} mm, RMS=${formatNumber(frame.rmsRadius, 4)} mm`;
    if (index === bestIndex) {
      marker.setAttribute("aria-label", "最佳对焦");
      const label = document.createElement("span");
      label.className = "focus-best-label";
      label.textContent = "最佳对焦";
      marker.appendChild(label);
    }
    marker.addEventListener("click", () => updateFrame(index));
    timeline.appendChild(marker);
  });
}

function updateFrame(index) {
  const frames = state.payload?.frames || [];
  if (!frames.length) return;
  const safeIndex = Math.max(0, Math.min(index, frames.length - 1));
  const frame = frames[safeIndex];
  state.frameIndex = safeIndex;
  slider.value = safeIndex;
  readout.textContent = `${safeIndex + 1} / ${frames.length}`;
  title.textContent = `${state.payload.run} · ${state.payload.lens?.name || "Lens"}`;
  badge.textContent = `Lens shift=${formatNumber(frame.lensShiftX)} mm`;
  sensorImage.src = `${frame.imageUrl}&_=${Date.now()}`;
  updateMetrics(frame);
  timeline.querySelectorAll(".focus-timeline-dot").forEach((node, idx) => {
    node.classList.toggle("active", idx === safeIndex);
  });
  drawFocusFrame(frame);
}

function updateMetrics(frame) {
  const best = state.payload?.bestSensorX;
  const rows = [
    ["镜头组位移", `${formatNumber(frame.lensShiftX)} mm`],
    ["固定 CMOS", `${formatNumber(frame.sensorX)} mm`],
    ["最佳镜头位移", "0.000 mm"],
    ["RMS 光斑", `${formatNumber(frame.rmsRadius, 4)} mm`],
    ["相对清晰度", `${formatNumber((frame.sharpness || 0) * 100, 1)}%`],
  ];
  metrics.innerHTML = rows.map(([key, value]) => `<dt>${key}</dt><dd>${value}</dd>`).join("");
}

function drawFocusFrame(frame) {
  const payload = state.payload;
  const lens = payload?.lens;
  if (!payload || !lens) return;

  const width = canvas.width;
  const height = canvas.height;
  ctx.clearRect(0, 0, width, height);
  const gradient = ctx.createLinearGradient(0, 0, 0, height);
  gradient.addColorStop(0, "#f8fbfc");
  gradient.addColorStop(1, "#eaf2f5");
  ctx.fillStyle = gradient;
  ctx.fillRect(0, 0, width, height);

  const xValues = [
    payload.objectPoint.x,
    frame.sensorX + 22,
    ...lens.surfaces.map((surface) => surface.xVertex + (frame.lensShiftX || 0)),
  ];
  const xMin = Math.min(...xValues) - 18;
  const xMax = Math.max(...xValues) + 12;
  const yMax = Math.max(
    22,
    lens.sensorHalfWidthY * 1.25,
    ...lens.surfaces.map((surface) => surface.apertureRadius * 1.15),
  );

  const mapX = (x) => 56 + ((x - xMin) / (xMax - xMin)) * (width - 112);
  const mapY = (y) => height / 2 - (y / yMax) * (height * 0.42);

  drawGrid(mapX, mapY, xMin, xMax, yMax);
  drawAxis(mapX, mapY, xMin, xMax);
  drawObject(payload.objectPoint, mapX, mapY);
  drawLens(lens, frame.lensShiftX || 0, mapX, mapY);
  drawSensor(frame, lens, mapX, mapY);
  drawRays(frame, mapX, mapY);
  drawFocusAnnotation(frame, mapX, mapY);
}

function drawGrid(mapX, mapY, xMin, xMax, yMax) {
  ctx.save();
  ctx.strokeStyle = "rgba(96, 113, 122, 0.16)";
  ctx.lineWidth = 1;
  for (let x = Math.ceil(xMin / 25) * 25; x <= xMax; x += 25) {
    line(mapX(x), mapY(-yMax), mapX(x), mapY(yMax));
  }
  for (let y = -Math.floor(yMax / 5) * 5; y <= yMax; y += 5) {
    line(mapX(xMin), mapY(y), mapX(xMax), mapY(y));
  }
  ctx.restore();
}

function drawAxis(mapX, mapY, xMin, xMax) {
  ctx.save();
  ctx.strokeStyle = "#9dafb7";
  ctx.lineWidth = 1.2;
  line(mapX(xMin), mapY(0), mapX(xMax), mapY(0));
  ctx.fillStyle = "#60717a";
  ctx.font = "14px Inter, Microsoft YaHei, sans-serif";
  ctx.fillText("optical axis x", mapX(xMax) - 92, mapY(0) - 8);
  ctx.restore();
}

function drawObject(objectPoint, mapX, mapY) {
  const x = mapX(objectPoint.x);
  const y = mapY(objectPoint.y || 0);
  ctx.save();
  ctx.strokeStyle = "#d89b16";
  ctx.fillStyle = "#d89b16";
  ctx.lineWidth = 3;
  line(x, mapY(-9), x, mapY(9));
  line(x - 8, y, x + 8, y);
  ctx.beginPath();
  ctx.arc(x, y, 5, 0, Math.PI * 2);
  ctx.fill();
  ctx.font = "14px Inter, Microsoft YaHei, sans-serif";
  ctx.fillText("object", x - 22, mapY(11.5));
  ctx.restore();
}

function drawLens(lens, lensShiftX, mapX, mapY) {
  ctx.save();
  lens.surfaces.forEach((surface) => {
    const x = mapX(surface.xVertex + lensShiftX);
    const yTop = mapY(surface.apertureRadius);
    const yBottom = mapY(-surface.apertureRadius);
    const hue = surface.radius > 0 ? "#158fb0" : "#0aa88f";
    ctx.strokeStyle = hue;
    ctx.lineWidth = 2;
    ctx.globalAlpha = 0.78;
    line(x, yTop, x, yBottom);
    ctx.beginPath();
    ctx.arc(x, yTop, 3, 0, Math.PI * 2);
    ctx.arc(x, yBottom, 3, 0, Math.PI * 2);
    ctx.fillStyle = hue;
    ctx.fill();
  });

  const stopX = mapX(lens.stop.x + lensShiftX);
  ctx.globalAlpha = 1;
  ctx.strokeStyle = "#d89b16";
  ctx.lineWidth = 3;
  line(stopX, mapY(-lens.stop.radius), stopX, mapY(lens.stop.radius));
  ctx.fillStyle = "#7c5a0c";
  ctx.font = "14px Inter, Microsoft YaHei, sans-serif";
  ctx.fillText("moving lens group", stopX - 44, mapY(lens.stop.radius) - 10);
  ctx.restore();
}

function drawSensor(frame, lens, mapX, mapY) {
  const x = mapX(frame.sensorX);
  ctx.save();
  ctx.strokeStyle = "#0aa88f";
  ctx.fillStyle = "rgba(10, 168, 143, 0.12)";
  ctx.lineWidth = 3;
  const yTop = mapY(lens.sensorHalfWidthY);
  const yBottom = mapY(-lens.sensorHalfWidthY);
  ctx.fillRect(x - 5, yTop, 10, yBottom - yTop);
  line(x, yTop, x, yBottom);
  ctx.fillStyle = "#0a6f61";
  ctx.font = "14px Inter, Microsoft YaHei, sans-serif";
  ctx.fillText("CMOS", x - 20, yBottom + 22);
  ctx.restore();
}

function drawRays(frame, mapX, mapY) {
  ctx.save();
  frame.rays.forEach((ray) => {
    if (!ray.path || ray.path.length < 2) return;
    ctx.beginPath();
    ray.path.forEach(([x, y], index) => {
      const px = mapX(x);
      const py = mapY(y);
      if (index === 0) ctx.moveTo(px, py);
      else ctx.lineTo(px, py);
    });
    ctx.strokeStyle = ray.hitSensor ? "rgba(216, 155, 22, 0.5)" : "rgba(217, 74, 74, 0.34)";
    ctx.lineWidth = ray.hitSensor ? 1.35 : 1;
    ctx.stroke();
  });
  ctx.restore();
}

function drawFocusAnnotation(frame, mapX, mapY) {
  const bestX = state.payload?.bestSensorX;
  if (bestX === undefined) return;
  ctx.save();
  const x = mapX(bestX);
  ctx.setLineDash([6, 6]);
  ctx.strokeStyle = "rgba(10, 168, 143, 0.45)";
  ctx.lineWidth = 1.5;
  line(x, mapY(-24), x, mapY(24));
  ctx.setLineDash([]);
  ctx.fillStyle = "#0a6f61";
  ctx.font = "13px Inter, Microsoft YaHei, sans-serif";
  ctx.fillText("fixed CMOS", x - 28, mapY(23));

  const blur = Math.max(3, Math.min(42, 5 + Number(frame.rmsRadius || 0) * 100));
  ctx.strokeStyle = "rgba(217, 74, 74, 0.35)";
  ctx.lineWidth = 2;
  ctx.beginPath();
  ctx.ellipse(mapX(frame.sensorX), mapY(0), blur, blur * 0.72, 0, 0, Math.PI * 2);
  ctx.stroke();
  ctx.restore();
}

function line(x0, y0, x1, y1) {
  ctx.beginPath();
  ctx.moveTo(x0, y0);
  ctx.lineTo(x1, y1);
  ctx.stroke();
}

function togglePlayback() {
  if (state.timer) {
    stopPlayback();
    return;
  }
  playButton.textContent = "暂停";
  state.timer = setInterval(() => {
    const count = state.payload?.frames?.length || 0;
    if (!count) return;
    updateFrame((state.frameIndex + 1) % count);
  }, 650);
}

function stopPlayback() {
  if (!state.timer) return;
  clearInterval(state.timer);
  state.timer = null;
  playButton.textContent = "播放";
}

runSelect.addEventListener("change", () => loadFocusPayload(runSelect.value));
reloadButton.addEventListener("click", () => loadRuns(state.activeRun));
playButton.addEventListener("click", togglePlayback);
slider.addEventListener("input", () => updateFrame(Number(slider.value)));
window.addEventListener("keydown", (event) => {
  if (event.target && ["INPUT", "SELECT", "BUTTON", "A"].includes(event.target.tagName)) return;
  if (event.key !== "ArrowLeft" && event.key !== "ArrowRight") return;
  const count = state.payload?.frames?.length || 0;
  if (!count) return;
  event.preventDefault();
  stopPlayback();
  const step = event.key === "ArrowRight" ? 1 : -1;
  updateFrame(Math.max(0, Math.min(count - 1, state.frameIndex + step)));
});
window.addEventListener("resize", () => {
  if (state.payload?.frames?.length) updateFrame(state.frameIndex);
});

loadRuns().catch((error) => {
  title.textContent = "加载失败";
  console.error(error);
});
