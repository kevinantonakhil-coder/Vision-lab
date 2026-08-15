/**
 * camera-manager.js
 * -----------------------------------------------------------------------
 * Handles listing every camera the browser can see (built-in webcam,
 * USB cameras, and "phone as webcam" apps like iPhone Continuity Camera,
 * DroidCam, or Iriun — those all just show up as normal video input
 * devices once the phone-side app/driver is running) and switching the
 * live <video> feed between them.
 *
 * Exported as a plain class so both hand-tracking.js and
 * object-detection.js can reuse it without duplicating camera code.
 * ------------------------------------------------------------------- */

export class CameraManager {
  /**
   * @param {HTMLVideoElement} videoEl
   * @param {HTMLSelectElement} selectEl
   */
  constructor(videoEl, selectEl) {
    this.videoEl = videoEl;
    this.selectEl = selectEl;
    this.currentStream = null;
    this.onError = null; // set by caller: (message) => void
  }

  /** Ask for camera permission once, then populate the <select> with every video input device found. */
  async listDevices() {
    // We need a permitted getUserMedia call before labels are populated
    // on most browsers, so request a throwaway stream first if we don't
    // already have one running.
    if (!this.currentStream) {
      try {
        const tempStream = await navigator.mediaDevices.getUserMedia({ video: true });
        tempStream.getTracks().forEach((t) => t.stop());
      } catch (err) {
        this._fail(this._describeError(err));
        return [];
      }
    }

    const devices = await navigator.mediaDevices.enumerateDevices();
    const cams = devices.filter((d) => d.kind === "videoinput");

    this.selectEl.innerHTML = "";
    if (cams.length === 0) {
      const opt = document.createElement("option");
      opt.textContent = "No cameras found";
      this.selectEl.appendChild(opt);
      return [];
    }

    cams.forEach((cam, i) => {
      const opt = document.createElement("option");
      opt.value = cam.deviceId;
      opt.textContent = cam.label || `Camera ${i + 1}`;
      this.selectEl.appendChild(opt);
    });

    return cams;
  }

  /** Start (or switch to) the stream for the currently selected device. */
  async start(deviceId) {
    this._stopTracks();

    const constraints = {
      audio: false,
      video: {
        deviceId: deviceId ? { exact: deviceId } : undefined,
        width: { ideal: 1280 },
        height: { ideal: 720 },
        frameRate: { ideal: 30 },
      },
    };

    try {
      const stream = await navigator.mediaDevices.getUserMedia(constraints);
      this.currentStream = stream;
      this.videoEl.srcObject = stream;
      await this.videoEl.play();
      return new Promise((resolve) => {
        if (this.videoEl.readyState >= 2) resolve(stream);
        else this.videoEl.onloadeddata = () => resolve(stream);
      });
    } catch (err) {
      this._fail(this._describeError(err));
      throw err;
    }
  }

  stop() {
    this._stopTracks();
    this.videoEl.srcObject = null;
  }

  _stopTracks() {
    if (this.currentStream) {
      this.currentStream.getTracks().forEach((t) => t.stop());
      this.currentStream = null;
    }
  }

  _describeError(err) {
    if (err && err.name === "NotAllowedError") {
      return "Camera permission was denied. Allow camera access in your browser's site settings and reload.";
    }
    if (err && err.name === "NotFoundError") {
      return "No camera was found. Connect a camera, or start your phone-as-webcam app, then rescan.";
    }
    if (err && err.name === "NotReadableError") {
      return "The camera is in use by another application. Close other apps using it and try again.";
    }
    return "Could not access the camera: " + (err && err.message ? err.message : String(err));
  }

  _fail(message) {
    if (this.onError) this.onError(message);
    else console.error(message);
  }
}
