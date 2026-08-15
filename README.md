# Vision Lab — Hand Tracking & Object Detection

A small local website with two real-time computer-vision tools, both running
entirely in the browser via Google's [MediaPipe Tasks Vision](https://ai.google.dev/edge/mediapipe/solutions/vision/object_detector)
models — no server-side processing, nothing uploaded.

- **Hand Tracking** — `HandLandmarker` (full-precision model), 21 landmarks
  per hand, up to 4 hands, left/right handedness.
- **Object Detection** — `ObjectDetector` with **EfficientDet-Lite2**, 80
  everyday object classes (COCO), live bounding boxes + confidence.

## File structure

```
vision-lab/
├── index.html              landing page — pick a mode
├── hand-tracking.html       hand tracking tool
├── object-detection.html    object detection tool
├── css/
│   ├── main.css             shared tokens + landing page styles
│   └── tracking.css         shared styles for both tool pages
├── js/
│   ├── camera-manager.js    shared camera enumeration/switching logic
│   ├── hand-tracking.js     hand tracking logic
│   └── object-detection.js  object detection logic
└── README.md
```

## Running it

The pages load their JS as ES modules and pull models from a CDN, so
**you must serve the folder over `http://`, not open the HTML files
directly as `file://`** (browsers block camera + module access on
`file://`). From inside the `vision-lab` folder, run any one of:

```bash
# Python (built-in on most systems)
python3 -m http.server 8080

# Node
npx serve .

# VS Code
# Right-click index.html → "Open with Live Server"
```

Then visit `http://localhost:8080` and click a mode. The browser will
ask for camera permission the first time you hit Start.

## Using your phone as the camera

Both tools list every camera your OS exposes to the browser, so to use a
phone instead of your laptop's webcam:

1. Install a phone-as-webcam app/driver, e.g. **Continuity Camera** (iPhone
   + Mac, built in), **DroidCam**, **Iriun Webcam**, or **OBS Virtual
   Camera** with a phone source.
2. Connect the phone (USB or same Wi-Fi network, depending on the app) and
   make sure the app is actively "casting" to your computer.
3. In Vision Lab, click **RESCAN DEVICES** in the side panel — the phone
   should now appear in the camera dropdown.
4. Select it and click **SWITCH** (or **START** if you haven't started yet).

## A note on "100% accuracy"

These are strong, real models — MediaPipe's full-precision hand landmarker
and EfficientDet-Lite2 — but no vision model is literally 100% accurate in
every lighting condition, angle, occlusion, or distance. Both tools expose
a **confidence threshold slider** so you can trade off precision (fewer,
more certain detections) against recall (catching more, at the risk of a
false positive here and there) for your specific use case. For best
results: good even lighting, plain background, and keeping hands/objects
reasonably close to the camera all measurably improve accuracy.

## Customizing

- Swap `efficientdet_lite2` for `efficientdet_lite0` in
  `js/object-detection.js` if you need more speed on a low-power device
  (lower accuracy, much faster).
- Both `.task`/`.tflite` model URLs point at Google's public model bucket
  and are cached by the browser after first load.
