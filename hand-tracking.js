/**
 * hand-tracking.js
 * -----------------------------------------------------------------------
 * Real-time hand tracking using Google MediaPipe's HandLandmarker task
 * (the "full" precision variant — highest accuracy MediaPipe ships for
 * browser use). Detects up to N hands, 21 landmarks each, drawn as a
 * skeleton overlay on a canvas synced to the live camera feed.
 * ------------------------------------------------------------------- */

import {
  HandLandmarker,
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

const maxHandsSelect = document.getElementById("max-hands");
const confSlider = document.getElementById("conf-slider");
const confVal = document.getElementById("conf-val");
const toggleSkeleton = document.getElementById("toggle-skeleton");
const toggleLabels = document.getElementById("toggle-labels");

const fpsEl = document.getElementById("fps");
const handCountEl = document.getElementById("hand-count");
const inferenceMsEl = document.getElementById("inference-ms");
const resReadoutEl = document.getElementById("res-readout");
const handListEl = document.getElementById("hand-list");

// ---- state --------------------------------------------------------------
const camera = new CameraManager(video, cameraSelect);
camera.onError = showError;

let handLandmarker = null;
let running = false;
let lastVideoTime = -1;
let rafId = null;

// FPS tracking
let frameTimes = [];

// The 21-point hand connection graph (MediaPipe standard topology)
const HAND_CONNECTIONS = [
  [0,1],[1,2],[2,3],[3,4],           // thumb
  [0,5],[5,6],[6,7],[7,8],           // index
  [5,9],[9,10],[10,11],[11,12],      // middle
  [9,13],[13,14],[14,15],[15,16],    // ring
  [13,17],[17,18],[18,19],[19,20],   // pinky
  [0,17],                             // palm base
];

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
  handLandmarker = await HandLandmarker.createFromOptions(vision, {
    baseOptions: {
      modelAssetPath:
        "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task",
      delegate: "GPU",
    },
    runningMode: "VIDEO",
    numHands: parseInt(maxHandsSelect.value, 10),
    minHandDetectionConfidence: confSlider.value / 100,
    minHandPresenceConfidence: confSlider.value / 100,
    minTrackingConfidence: confSlider.value / 100,
  });
}

async function rebuildModelOptions() {
  if (!handLandmarker) return;
  await handLandmarker.setOptions({
    numHands: parseInt(maxHandsSelect.value, 10),
    minHandDetectionConfidence: confSlider.value / 100,
    minHandPresenceConfidence: confSlider.value / 100,
    minTrackingConfidence: confSlider.value / 100,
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
    const result = handLandmarker.detectForVideo(video, performance.now());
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
  if (!result || !result.landmarks) return;

  const w = canvas.width;
  const h = canvas.height;

  result.landmarks.forEach((landmarks, i) => {
    const handedness = result.handednesses?.[i]?.[0];

    if (toggleSkeleton.checked) {
      // connections
      ctx.strokeStyle = "rgba(79, 209, 197, 0.85)"; // cyan
      ctx.lineWidth = 3;
      HAND_CONNECTIONS.forEach(([a, b]) => {
        const p1 = landmarks[a];
        const p2 = landmarks[b];
        ctx.beginPath();
        ctx.moveTo(p1.x * w, p1.y * h);
        ctx.lineTo(p2.x * w, p2.y * h);
        ctx.stroke();
      });

      // joints
      landmarks.forEach((pt, idx) => {
        const isTip = [4, 8, 12, 16, 20].includes(idx);
        ctx.beginPath();
        ctx.arc(pt.x * w, pt.y * h, isTip ? 6 : 4, 0, Math.PI * 2);
        ctx.fillStyle = isTip ? "#ffb000" : "#eef3f7";
        ctx.fill();
      });
    }

    if (toggleLabels.checked && handedness) {
      const wrist = landmarks[0];
      const label = `${handedness.categoryName} (${(handedness.score * 100).toFixed(0)}%)`;
      ctx.font = "600 15px 'JetBrains Mono', monospace";
      const textW = ctx.measureText(label).width;
      const x = wrist.x * w;
      const y = wrist.y * h + 28;

      ctx.save();
      // un-mirror the text so it reads correctly despite canvas mirroring
      ctx.translate(x, y);
      ctx.scale(-1, 1);
      ctx.fillStyle = "rgba(6,10,14,0.7)";
      ctx.fillRect(-textW / 2 - 6, -14, textW + 12, 20);
      ctx.fillStyle = "#ffb000";
      ctx.textAlign = "center";
      ctx.fillText(label, 0, 1);
      ctx.restore();
    }
  });
}

function updateStats(result) {
  const hands = result?.landmarks || [];
  handCountEl.textContent = hands.length;

  if (hands.length === 0) {
    handListEl.innerHTML = `<p class="empty-note">No hands detected yet.</p>`;
    return;
  }

  handListEl.innerHTML = hands
    .map((_, i) => {
      const h = result.handednesses?.[i]?.[0];
      const name = h ? h.categoryName : `Hand ${i + 1}`;
      const score = h ? (h.score * 100).toFixed(0) : "—";
      return `<div class="detected-item">
        <span class="name">${name} hand</span>
        <span class="conf">${score}%</span>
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
    if (!handLandmarker) {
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
    startBtn.textContent = "START TRACKING";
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

maxHandsSelect.addEventListener("change", rebuildModelOptions);
confSlider.addEventListener("input", () => {
  confVal.textContent = `${confSlider.value}%`;
  rebuildModelOptions();
});

// populate the device list as soon as the page loads (labels may be
// blank until permission is granted, which happens on Start)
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
