/**
 * object-detection.js
 * -----------------------------------------------------------------------
 * Real-time object detection using Google MediaPipe's ObjectDetector task
 * with the EfficientDet-Lite2 model (the more accurate of MediaPipe's
 * browser-ready detector variants, at some extra latency cost vs Lite0).
 * Draws bounding boxes + class + confidence on a canvas synced to the
 * live camera feed.
 * ------------------------------------------------------------------- */

import {
  ObjectDetector,
  FilesetResolver,
} from "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/vision_bundle.mjs";
import { CameraManager } from "./camera-manager.js";

// ---- DOM refs ----------------------------------------------------------
const video = document.getElementById("video");
const canvas = document.getElementById("overlay");
const ctx = canvas.getContext("2d");
const placeholder = document.getElementById("placeholder");
const startBtn = document.getElementById("start-btn");
const cameraSelect = document.getElementById("camera-select");
const rescanBtn = document.getElementById("rescan-btn");
const switchBtn = document.getElementById("switch-btn");
const errorBanner = document.getElementById("error-banner");
const recDot = document.getElementById("rec-dot");
const scanSweep = document.getElementById("scan-sweep");

const maxObjectsSelect = document.getElementById("max-objects");
const confSlider = document.getElementById("conf-slider");
const confVal = document.getElementById("conf-val");
const toggleBoxes = document.getElementById("toggle-boxes");
const toggleLabels = document.getElementById("toggle-labels");

const fpsEl = document.getElementById("fps");
const objectCountEl = document.getElementById("object-count");
const inferenceMsEl = document.getElementById("inference-ms");
const resReadoutEl = document.getElementById("res-readout");
const detectionListEl = document.getElementById("detection-list");

// ---- state --------------------------------------------------------------
const camera = new CameraManager(video, cameraSelect);
camera.onError = showError;

let objectDetector = null;
let running = false;
let lastVideoTime = -1;
let rafId = null;
let frameTimes = [];

// a consistent color per class name, generated deterministically
const colorCache = new Map();
function colorFor(name) {
  if (colorCache.has(name)) return colorCache.get(name);
  let hash = 0;
  for (let i = 0; i < name.length; i++) hash = name.charCodeAt(i) + ((hash << 5) - hash);
  const hue = Math.abs(hash) % 360;
  const color = `hsl(${hue}, 85%, 60%)`;
  colorCache.set(name, color);
  return color;
}

function showError(msg) {
  errorBanner.textContent = msg;
  errorBanner.classList.add("show");
}
function clearError() {
  errorBanner.classList.remove("show");
}

// ---- model loading --------------------------------------------------------
async function loadModel() {
  const vision = await FilesetResolver.forVisionTasks(
    "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/wasm"
  );
  objectDetector = await ObjectDetector.createFromOptions(vision, {
    baseOptions: {
      modelAssetPath:
        "https://storage.googleapis.com/mediapipe-models/object_detector/efficientdet_lite2/float32/1/efficientdet_lite2.tflite",
      delegate: "GPU",
    },
    runningMode: "VIDEO",
    scoreThreshold: confSlider.value / 100,
    maxResults: parseInt(maxObjectsSelect.value, 10),
  });
}

async function rebuildModelOptions() {
  if (!objectDetector) return;
  await objectDetector.setOptions({
    scoreThreshold: confSlider.value / 100,
    maxResults: parseInt(maxObjectsSelect.value, 10),
  });
}

// ---- main loop --------------------------------------------------------
function resizeCanvas() {
  canvas.width = video.videoWidth;
  canvas.height = video.videoHeight;
  resReadoutEl.textContent = `${video.videoWidth}×${video.videoHeight}`;
}

function renderLoop() {
  if (!running) return;

  if (video.readyState >= 2 && video.currentTime !== lastVideoTime) {
    lastVideoTime = video.currentTime;
    const t0 = performance.now();
    const result = objectDetector.detectForVideo(video, performance.now());
    const inferenceMs = performance.now() - t0;
    inferenceMsEl.textContent = `${inferenceMs.toFixed(1)} ms`;

    draw(result);
    updateStats(result);
    trackFps();
  }

  rafId = requestAnimationFrame(renderLoop);
}

function draw(result) {
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  if (!result || !result.detections) return;

  const w = canvas.width;
  const h = canvas.height;

  result.detections.forEach((det) => {
    const box = det.boundingBox; // {originX, originY, width, height} in pixel space of the source image
    const cat = det.categories[0];
    const color = colorFor(cat.categoryName);

    if (toggleBoxes.checked) {
      ctx.strokeStyle = color;
      ctx.lineWidth = 3;
      ctx.strokeRect(box.originX, box.originY, box.width, box.height);
    }

    if (toggleLabels.checked) {
      const label = `${cat.categoryName} ${(cat.score * 100).toFixed(0)}%`;
      ctx.font = "600 14px 'JetBrains Mono', monospace";
      const textW = ctx.measureText(label).width;

      const boxX = box.originX;
      const boxY = box.originY;

      ctx.save();
      // un-mirror label text so it reads correctly
      ctx.translate(boxX + box.width / 2, boxY);
      ctx.scale(-1, 1);
      ctx.fillStyle = color;
      ctx.fillRect(-textW / 2 - 6, -22, textW + 12, 20);
      ctx.fillStyle = "#060a0e";
      ctx.textAlign = "center";
      ctx.fillText(label, 0, -7);
      ctx.restore();
    }
  });
}

function updateStats(result) {
  const dets = result?.detections || [];
  objectCountEl.textContent = dets.length;

  if (dets.length === 0) {
    detectionListEl.innerHTML = `<p class="empty-note">Nothing detected yet.</p>`;
    return;
  }

  // sort by confidence, descending
  const sorted = [...dets].sort((a, b) => b.categories[0].score - a.categories[0].score);

  detectionListEl.innerHTML = sorted
    .map((det) => {
      const cat = det.categories[0];
      const color = colorFor(cat.categoryName);
      return `<div class="detected-item" style="border-left-color:${color}">
        <span class="name">${cat.categoryName}</span>
        <span class="conf">${(cat.score * 100).toFixed(0)}%</span>
      </div>`;
    })
    .join("");
}

function trackFps() {
  const now = performance.now();
  frameTimes.push(now);
  frameTimes = frameTimes.filter((t) => now - t <= 1000);
  fpsEl.textContent = frameTimes.length;
}

// ---- controls --------------------------------------------------------
async function populateCameras() {
  clearError();
  cameraSelect.innerHTML = "<option>Scanning…</option>";
  await camera.listDevices();
}

async function handleStart() {
  startBtn.disabled = true;
  startBtn.textContent = "LOADING MODEL…";
  clearError();

  try {
    if (!objectDetector) {
      await loadModel();
    }
    startBtn.textContent = "STARTING CAMERA…";
    await populateCameras();
    await camera.start(cameraSelect.value || undefined);

    video.addEventListener("loadedmetadata", resizeCanvas, { once: true });
    resizeCanvas();

    placeholder.style.display = "none";
    recDot.textContent = "LIVE";
    recDot.classList.add("live");
    scanSweep.style.display = "none";

    running = true;
    renderLoop();
  } catch (err) {
    startBtn.disabled = false;
    startBtn.textContent = "START DETECTION";
    console.error(err);
  }
}

async function handleSwitch() {
  if (!running) return;
  clearError();
  try {
    await camera.start(cameraSelect.value);
    resizeCanvas();
  } catch (err) {
    console.error(err);
  }
}

rescanBtn.addEventListener("click", populateCameras);
switchBtn.addEventListener("click", handleSwitch);
startBtn.addEventListener("click", handleStart);

maxObjectsSelect.addEventListener("change", rebuildModelOptions);
confSlider.addEventListener("input", () => {
  confVal.textContent = `${confSlider.value}%`;
  rebuildModelOptions();
});

navigator.mediaDevices?.enumerateDevices().then((devices) => {
  const cams = devices.filter((d) => d.kind === "videoinput");
  if (cams.length) {
    cameraSelect.innerHTML = cams
      .map((c, i) => `<option value="${c.deviceId}">${c.label || "Camera " + (i + 1)}</option>`)
      .join("");
  } else {
    cameraSelect.innerHTML = "<option>Click START to detect cameras</option>";
  }
});
