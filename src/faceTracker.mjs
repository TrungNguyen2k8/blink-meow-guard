/**
 * Real-time Face & Eye Tracker with MediaPipe FaceLandmarker (local-first + CDN fallback),
 * zero-permission Demo Mode simulator, and tactical HUD canvas renderer.
 */

import { DEFAULT_CONFIG, MEDIAPIPE_ASSETS } from './contracts.mjs';
import { BlinkDetector, DemoFaceSimulator, computeEAR } from './blinkLogic.mjs';

const LEFT_EYE_CONTOUR = Object.freeze([
  33, 246, 161, 160, 159, 158, 157, 173, 133, 155, 154, 153, 145, 144, 163, 7,
]);

const RIGHT_EYE_CONTOUR = Object.freeze([
  362, 398, 384, 385, 386, 387, 388, 466, 263, 249, 390, 373, 374, 380, 381, 382,
]);

const LEFT_EYEBROW = Object.freeze([70, 63, 105, 66, 107]);
const RIGHT_EYEBROW = Object.freeze([300, 293, 334, 296, 336]);

const JAWLINE_CONTOUR = Object.freeze([
  234, 93, 132, 58, 172, 136, 150, 149, 176, 148, 152, 377, 400, 378, 379, 365, 397, 288, 361, 323, 454,
]);

const FACE_OVAL = Object.freeze([
  10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288, 397, 365, 379, 378, 400, 377,
  152, 148, 176, 149, 150, 136, 172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109,
]);

const NOSE_BRIDGE = Object.freeze([168, 6, 197, 195, 5, 4]);

const LEFT_IRIS_INDEX = 468;
const RIGHT_IRIS_INDEX = 473;

const ALERT_THEMES = Object.freeze({
  normal: Object.freeze({
    primary: '#22d3ee',
    bright: '#a5f3fc',
    secondary: '#38bdf8',
    rgb: '34, 211, 238',
    bgGlow: 'rgba(14, 116, 144, 0.22)',
  }),
  warning: Object.freeze({
    primary: '#f59e0b',
    bright: '#fde68a',
    secondary: '#fb923c',
    rgb: '245, 158, 11',
    bgGlow: 'rgba(217, 119, 6, 0.26)',
  }),
  alarm: Object.freeze({
    primary: '#ff1e38',
    bright: '#ff9aa6',
    secondary: '#ef4444',
    rgb: '255, 30, 56',
    bgGlow: 'rgba(220, 12, 30, 0.38)',
  }),
});

function describeMediaError(err) {
  const name = err?.name || '';
  if (name === 'NotAllowedError' || name === 'PermissionDeniedError') {
    return 'Camera permission denied. Allow webcam access or switch to Demo Mode.';
  }
  if (name === 'NotFoundError' || name === 'DevicesNotFoundError') {
    return 'No webcam detected on this device. Switch to Demo Mode to test tracking.';
  }
  if (name === 'NotReadableError' || name === 'TrackStartError') {
    return 'Webcam is already in use by another application.';
  }
  if (name === 'OverconstrainedError') {
    return 'Webcam could not satisfy requested resolution constraints.';
  }
  return err?.message || 'Unable to access webcam.';
}

function getBlendshapeScore(categories, name) {
  if (!Array.isArray(categories) || categories.length === 0) return null;
  for (let i = 0; i < categories.length; i++) {
    const cat = categories[i];
    if (cat && cat.categoryName === name && Number.isFinite(cat.score)) {
      return cat.score;
    }
  }
  return null;
}

function centroidOfPoints(points) {
  if (!points || points.length === 0) return null;
  let sx = 0;
  let sy = 0;
  for (let i = 0; i < points.length; i++) {
    sx += points[i].x;
    sy += points[i].y;
  }
  return { x: sx / points.length, y: sy / points.length };
}

export class FaceTracker {
  constructor({ videoEl = null, canvasEl = null, onFrame = null, onBlink = null, onStatus = null, config = {} } = {}) {
    this.videoEl = videoEl;
    this.canvasEl = canvasEl;
    this.onFrame = typeof onFrame === 'function' ? onFrame : null;
    this.onBlink = typeof onBlink === 'function' ? onBlink : null;
    this.onStatus = typeof onStatus === 'function' ? onStatus : null;

    this.config = { ...DEFAULT_CONFIG, ...config };
    this.blinkDetector = new BlinkDetector(this.config);
    this.demoSimulator = new DemoFaceSimulator();

    this.running = false;
    this.mode = 'webcam';
    this.trackingSource = 'mediapipe';
    this.facePresent = false;
    this.modelReady = false;
    this.fps = 0;
    this.alertLevel = 'normal';

    this._mediaStream = null;
    this._faceLandmarker = null;
    this._rafId = null;
    this._timers = new Set();
    this._startSeq = 0;

    this._lastVideoTime = -1;
    this._lastMpTimestampMs = -1;
    this._lastClockMs = 0;
    this._lastLandmarks = null;
    this._lastBlendshapes = null;
    this._lastBlinkResult = null;
    this._lastEar = { earLeft: 0, earRight: 0, earAvg: 0, blinkScoreLeft: 0, blinkScoreRight: 0 };

    this._fpsWindowStartMs = 0;
    this._fpsFrameCount = 0;
    this._blinkFlashUntilMs = 0;
    this._blinkFlashStartMs = 0;
  }

  _nowEpochMs() {
    const now = Date.now();
    this._lastClockMs = Math.max(now, this._lastClockMs);
    return this._lastClockMs;
  }

  _nowPerfMs() {
    if (typeof performance !== 'undefined' && typeof performance.now === 'function') {
      return performance.now();
    }
    return Date.now();
  }

  _emitStatus(state, message = '', error = null) {
    if (!this.onStatus) return;
    try {
      this.onStatus({
        ...this.getStatus(),
        state,
        message,
        error,
      });
    } catch {
      // Never let consumer callback errors crash tracker lifecycle
    }
  }

  _clearTimers() {
    for (const id of this._timers) {
      clearTimeout(id);
    }
    this._timers.clear();
  }

  _stopMediaStream(stream = this._mediaStream) {
    if (stream && typeof stream.getTracks === 'function') {
      for (const track of stream.getTracks()) {
        try {
          track.stop();
        } catch {}
      }
    }
    if (stream === this._mediaStream) {
      this._mediaStream = null;
    }
    if (this.videoEl) {
      try {
        this.videoEl.pause();
      } catch {}
      try {
        this.videoEl.srcObject = null;
      } catch {}
    }
  }

  async _waitForVideoReady(videoEl, timeoutMs = 5000) {
    if (!videoEl) return;
    if (videoEl.readyState >= 2 && videoEl.videoWidth > 0) {
      try {
        await videoEl.play();
      } catch {}
      return;
    }

    await new Promise((resolve) => {
      let settled = false;
      const done = () => {
        if (settled) return;
        settled = true;
        videoEl.removeEventListener('loadeddata', done);
        videoEl.removeEventListener('loadedmetadata', done);
        clearTimeout(timerId);
        this._timers.delete(timerId);
        resolve();
      };
      const timerId = setTimeout(done, timeoutMs);
      this._timers.add(timerId);
      videoEl.addEventListener('loadeddata', done, { once: true });
      videoEl.addEventListener('loadedmetadata', done, { once: true });
    });

    try {
      await videoEl.play();
    } catch {}
  }

  async _loadVisionModule() {
    try {
      const localMod = await import(MEDIAPIPE_ASSETS.localBundleUrl);
      if (localMod?.FaceLandmarker && localMod?.FilesetResolver) {
        return { mod: localMod, fromLocal: true };
      }
    } catch {
      // Fall back gracefully to CDN bundle
    }

    const cdnMod = await import(MEDIAPIPE_ASSETS.cdnBundleUrl);
    if (!cdnMod?.FaceLandmarker || !cdnMod?.FilesetResolver) {
      throw new Error('MediaPipe vision bundle loaded without FaceLandmarker exports.');
    }
    return { mod: cdnMod, fromLocal: false };
  }

  async _createLandmarkerWithDelegateFallback(FaceLandmarker, resolver, modelUrl) {
    const baseOpts = {
      runningMode: 'VIDEO',
      numFaces: 1,
      outputFaceBlendshapes: true,
    };

    try {
      return await FaceLandmarker.createFromOptions(resolver, {
        ...baseOpts,
        baseOptions: {
          modelAssetPath: modelUrl,
          delegate: 'GPU',
        },
      });
    } catch {
      return await FaceLandmarker.createFromOptions(resolver, {
        ...baseOpts,
        baseOptions: {
          modelAssetPath: modelUrl,
          delegate: 'CPU',
        },
      });
    }
  }

  async _ensureFaceLandmarker() {
    if (this._faceLandmarker) {
      this.modelReady = true;
      return this._faceLandmarker;
    }

    this._emitStatus('starting', 'Loading MediaPipe FaceLandmarker...');
    const { mod } = await this._loadVisionModule();
    const { FaceLandmarker, FilesetResolver } = mod;

    let resolver = null;
    let wasmLocal = false;

    try {
      resolver = await FilesetResolver.forVisionTasks(MEDIAPIPE_ASSETS.localWasmDir);
      wasmLocal = true;
    } catch {
      resolver = await FilesetResolver.forVisionTasks(MEDIAPIPE_ASSETS.cdnWasmDir);
      wasmLocal = false;
    }

    let landmarker = null;
    const attempts = wasmLocal
      ? [
          { res: resolver, model: MEDIAPIPE_ASSETS.localModelUrl },
          { res: resolver, model: MEDIAPIPE_ASSETS.cdnModelUrl },
          { res: null, wasm: MEDIAPIPE_ASSETS.cdnWasmDir, model: MEDIAPIPE_ASSETS.cdnModelUrl },
        ]
      : [{ res: resolver, model: MEDIAPIPE_ASSETS.cdnModelUrl }];

    let lastError = null;
    for (const attempt of attempts) {
      try {
        const activeResolver = attempt.res || (await FilesetResolver.forVisionTasks(attempt.wasm));
        landmarker = await this._createLandmarkerWithDelegateFallback(
          FaceLandmarker,
          activeResolver,
          attempt.model
        );
        if (landmarker) break;
      } catch (err) {
        lastError = err;
      }
    }

    if (!landmarker) {
      throw lastError || new Error('Failed to initialize MediaPipe FaceLandmarker.');
    }

    this._faceLandmarker = landmarker;
    this.modelReady = true;
    return landmarker;
  }

  async start({ mode = 'webcam' } = {}) {
    const targetMode = mode === 'demo' ? 'demo' : 'webcam';
    this.stop();

    const seq = ++this._startSeq;
    this.mode = targetMode;
    this.trackingSource = targetMode === 'demo' ? 'demo' : 'mediapipe';
    this.blinkDetector.reset();
    this.demoSimulator.reset();
    this._lastVideoTime = -1;
    this._lastLandmarks = null;
    this._lastBlendshapes = null;
    this._lastBlinkResult = null;
    this._lastEar = { earLeft: 0, earRight: 0, earAvg: 0, blinkScoreLeft: 0, blinkScoreRight: 0 };
    this._fpsWindowStartMs = this._nowPerfMs();
    this._fpsFrameCount = 0;
    this.fps = 0;

    if (targetMode === 'demo') {
      this.running = true;
      this.modelReady = true;
      this.facePresent = true;
      this._emitStatus('running', 'Demo face simulator active (60fps synthetic telemetry).');
      this._scheduleNextFrame();
      return { ok: true, mode: 'demo', trackingSource: 'demo' };
    }

    // Webcam mode
    this.modelReady = Boolean(this._faceLandmarker);
    this._emitStatus('starting', 'Requesting webcam access...');

    if (typeof navigator === 'undefined' || !navigator.mediaDevices?.getUserMedia) {
      const error = 'Webcam API unavailable in this browser context. Try Demo Mode.';
      this._emitStatus('error', error, error);
      return { ok: false, mode: 'webcam', trackingSource: 'mediapipe', error };
    }

    let stream = null;
    try {
      stream = await navigator.mediaDevices.getUserMedia({
        video: {
          width: { ideal: 1280 },
          height: { ideal: 720 },
          facingMode: 'user',
        },
        audio: false,
      });
    } catch (err) {
      const error = describeMediaError(err);
      this._emitStatus('error', error, error);
      return { ok: false, mode: 'webcam', trackingSource: 'mediapipe', error };
    }

    if (seq !== this._startSeq) {
      this._stopMediaStream(stream);
      return { ok: false, mode: 'webcam', trackingSource: 'mediapipe', error: 'Start cancelled.' };
    }

    this._mediaStream = stream;
    if (this.videoEl) {
      this.videoEl.playsInline = true;
      this.videoEl.muted = true;
      this.videoEl.autoplay = true;
      this.videoEl.srcObject = stream;
      await this._waitForVideoReady(this.videoEl);
    }

    if (seq !== this._startSeq) {
      this._stopMediaStream(stream);
      return { ok: false, mode: 'webcam', trackingSource: 'mediapipe', error: 'Start cancelled.' };
    }

    try {
      await this._ensureFaceLandmarker();
    } catch (err) {
      this._stopMediaStream(stream);
      this.modelReady = false;
      const error = `Face model failed to load: ${err?.message || 'Unknown error'}. Try Demo Mode.`;
      this._emitStatus('error', error, error);
      return { ok: false, mode: 'webcam', trackingSource: 'mediapipe', error };
    }

    if (seq !== this._startSeq) {
      this._stopMediaStream(stream);
      return { ok: false, mode: 'webcam', trackingSource: 'mediapipe', error: 'Start cancelled.' };
    }

    this.running = true;
    this.facePresent = false;
    this._emitStatus('running', 'MediaPipe 478-pt face tracking active.');
    this._scheduleNextFrame();
    return { ok: true, mode: 'webcam', trackingSource: 'mediapipe' };
  }

  stop() {
    this._startSeq += 1;
    this.running = false;
    this.facePresent = false;
    this.fps = 0;

    if (this._rafId !== null && typeof cancelAnimationFrame === 'function') {
      cancelAnimationFrame(this._rafId);
    }
    this._rafId = null;
    this._clearTimers();
    this._stopMediaStream();
    this.blinkDetector.reset();
    this.demoSimulator.reset();
    this._lastLandmarks = null;
    this._lastBlendshapes = null;
    this._emitStatus('stopped', 'Face tracker stopped.');
  }

  async setMode(mode) {
    const targetMode = mode === 'demo' ? 'demo' : 'webcam';
    return this.start({ mode: targetMode });
  }

  setAlertLevel(level) {
    if (level === 'normal' || level === 'warning' || level === 'alarm') {
      this.alertLevel = level;
    }
  }

  setConfig(partial = {}) {
    if (!partial || typeof partial !== 'object') return;
    this.config = { ...this.config, ...partial };
    this.blinkDetector.setConfig(partial);
  }

  triggerSimulatedBlink() {
    const nowMs = this._nowEpochMs();
    if (this.mode === 'demo' && this.running) {
      this.demoSimulator.triggerBlink(nowMs);
      return { ok: true, mode: 'demo', simulated: true, timestampMs: nowMs };
    }

    // In webcam mode (or standby), inject a clean synthetic blink event for reliable testing
    const blinkEvent = {
      timestampMs: nowMs,
      peakScore: 0.92,
      durationMs: 120,
      leftScore: 0.92,
      rightScore: 0.92,
      simulated: true,
    };
    this._blinkFlashStartMs = nowMs;
    this._blinkFlashUntilMs = nowMs + 380;

    if (this.onBlink) {
      try {
        this.onBlink(blinkEvent);
      } catch {}
    }

    return { ok: true, mode: this.mode, simulated: true, blinkEvent };
  }

  getStatus() {
    return {
      running: this.running,
      mode: this.mode,
      trackingSource: this.trackingSource,
      facePresent: this.facePresent,
      modelReady: this.modelReady,
      fps: this.fps,
    };
  }

  _scheduleNextFrame() {
    if (!this.running) return;
    if (typeof requestAnimationFrame === 'function') {
      this._rafId = requestAnimationFrame(() => this._tick());
    } else {
      const id = setTimeout(() => {
        this._timers.delete(id);
        this._tick();
      }, 16);
      this._timers.add(id);
    }
  }

  _updateFps(perfNowMs) {
    this._fpsFrameCount += 1;
    const elapsed = perfNowMs - this._fpsWindowStartMs;
    if (elapsed >= 450) {
      this.fps = Math.round((this._fpsFrameCount * 1000) / elapsed);
      this._fpsWindowStartMs = perfNowMs;
      this._fpsFrameCount = 0;
    }
  }

  _prepareCanvas() {
    if (!this.canvasEl) return null;
    const ctx = this.canvasEl.getContext('2d');
    if (!ctx) return null;

    const dpr = Math.min(typeof window !== 'undefined' ? window.devicePixelRatio || 1 : 1, 2);
    const cssW = Math.max(1, Math.round(this.canvasEl.clientWidth || this.canvasEl.width || 960));
    const cssH = Math.max(1, Math.round(this.canvasEl.clientHeight || this.canvasEl.height || 600));
    const targetW = Math.round(cssW * dpr);
    const targetH = Math.round(cssH * dpr);

    if (this.canvasEl.width !== targetW || this.canvasEl.height !== targetH) {
      this.canvasEl.width = targetW;
      this.canvasEl.height = targetH;
    }

    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    return { ctx, width: cssW, height: cssH };
  }

  _tick() {
    if (!this.running) return;

    const perfNow = this._nowPerfMs();
    const nowMs = this._nowEpochMs();
    this._updateFps(perfNow);

    if (this.mode === 'demo') {
      this._tickDemo(nowMs);
    } else {
      this._tickWebcam(nowMs, perfNow);
    }

    this._scheduleNextFrame();
  }

  _tickDemo(nowMs) {
    const sample = this.demoSimulator.sample(nowMs);
    this.facePresent = sample.facePresent;

    const blinkResult = this.blinkDetector.update({
      leftBlink: sample.leftBlink,
      rightBlink: sample.rightBlink,
      timestampMs: nowMs,
      facePresent: sample.facePresent,
    });

    if (blinkResult.blinkDetected && blinkResult.blinkEvent) {
      this._blinkFlashStartMs = nowMs;
      this._blinkFlashUntilMs = nowMs + 380;
      if (this.onBlink) {
        try {
          this.onBlink(blinkResult.blinkEvent);
        } catch {}
      }
    }

    const canvasInfo = this._prepareCanvas();
    if (canvasInfo) {
      this._renderDemoCanvas(canvasInfo.ctx, canvasInfo.width, canvasInfo.height, sample, blinkResult, nowMs);
    }

    if (this.onFrame) {
      try {
        this.onFrame({
          timestampMs: nowMs,
          mode: 'demo',
          trackingSource: 'demo',
          facePresent: sample.facePresent,
          fps: this.fps,
          eyeState: blinkResult.eyeState,
          leftScore: blinkResult.leftScore,
          rightScore: blinkResult.rightScore,
          combinedScore: blinkResult.combinedScore,
          earLeft: sample.earLeft,
          earRight: sample.earRight,
          earAvg: sample.earAvg,
          blinkDetected: blinkResult.blinkDetected,
          blinkEvent: blinkResult.blinkEvent,
          alertLevel: this.alertLevel,
        });
      } catch {}
    }
  }

  _tickWebcam(nowMs, perfNow) {
    const video = this.videoEl;
    const ready = Boolean(video && video.readyState >= 2 && video.videoWidth > 0 && video.videoHeight > 0);

    let landmarks = this._lastLandmarks;
    let ear = this._lastEar;
    let blinkResult = this._lastBlinkResult
      ? {
          ...this._lastBlinkResult,
          blinkDetected: false,
          blinkEvent: null,
        }
      : {
          blinkDetected: false,
          blinkEvent: null,
          eyeState: 'OPEN',
          leftScore: 0,
          rightScore: 0,
          combinedScore: 0,
        };

    if (ready && this._faceLandmarker && video.currentTime !== this._lastVideoTime) {
      this._lastVideoTime = video.currentTime;
      const mpTs = Math.max(perfNow, this._lastMpTimestampMs + 1);
      this._lastMpTimestampMs = mpTs;

      let result = null;
      try {
        result = this._faceLandmarker.detectForVideo(video, mpTs);
      } catch {
        result = null;
      }

      landmarks = result?.faceLandmarks?.[0] || null;
      this._lastLandmarks = landmarks;
      const categories = result?.faceBlendshapes?.[0]?.categories || null;
      this._lastBlendshapes = categories;

      const facePresent = Boolean(landmarks && landmarks.length > 0);
      this.facePresent = facePresent;

      if (facePresent) {
        ear = computeEAR(landmarks);
        this._lastEar = ear;

        const bsLeft = getBlendshapeScore(categories, 'eyeBlinkLeft');
        const bsRight = getBlendshapeScore(categories, 'eyeBlinkRight');

        const rawLeft = bsLeft !== null ? bsLeft : ear.blinkScoreLeft;
        const rawRight = bsRight !== null ? bsRight : ear.blinkScoreRight;

        blinkResult = this.blinkDetector.update({
          leftBlink: rawLeft,
          rightBlink: rawRight,
          timestampMs: nowMs,
          facePresent: true,
        });
      } else {
        ear = { earLeft: 0, earRight: 0, earAvg: 0, blinkScoreLeft: 0, blinkScoreRight: 0 };
        this._lastEar = ear;
        blinkResult = this.blinkDetector.update({
          leftBlink: 0,
          rightBlink: 0,
          timestampMs: nowMs,
          facePresent: false,
        });
      }

      this._lastBlinkResult = blinkResult;

      if (blinkResult.blinkDetected && blinkResult.blinkEvent) {
        this._blinkFlashStartMs = nowMs;
        this._blinkFlashUntilMs = nowMs + 380;
        if (this.onBlink) {
          try {
            this.onBlink(blinkResult.blinkEvent);
          } catch {}
        }
      }
    }

    const canvasInfo = this._prepareCanvas();
    if (canvasInfo) {
      this._renderWebcamCanvas(
        canvasInfo.ctx,
        canvasInfo.width,
        canvasInfo.height,
        video,
        ready,
        landmarks,
        blinkResult,
        nowMs
      );
    }

    if (this.onFrame) {
      try {
        this.onFrame({
          timestampMs: nowMs,
          mode: 'webcam',
          trackingSource: 'mediapipe',
          facePresent: this.facePresent,
          fps: this.fps,
          eyeState: blinkResult.eyeState,
          leftScore: blinkResult.leftScore,
          rightScore: blinkResult.rightScore,
          combinedScore: blinkResult.combinedScore,
          earLeft: ear.earLeft,
          earRight: ear.earRight,
          earAvg: ear.earAvg,
          blinkDetected: blinkResult.blinkDetected,
          blinkEvent: blinkResult.blinkEvent,
          alertLevel: this.alertLevel,
        });
      } catch {}
    }
  }

  _getTheme(nowMs) {
    const base = ALERT_THEMES[this.alertLevel] || ALERT_THEMES.normal;
    const pulse =
      this.alertLevel === 'alarm'
        ? 0.65 + 0.35 * Math.sin(nowMs * 0.016)
        : this.alertLevel === 'warning'
        ? 0.8 + 0.2 * Math.sin(nowMs * 0.008)
        : 0.92 + 0.08 * Math.sin(nowMs * 0.003);
    return { ...base, pulse };
  }

  _drawCornerBrackets(ctx, x, y, w, h, theme, nowMs) {
    const corner = Math.min(w, h) * 0.14;
    const expand = this.alertLevel === 'alarm' ? Math.sin(nowMs * 0.018) * 4 : Math.sin(nowMs * 0.003) * 1.5;
    const bx = x - expand;
    const by = y - expand;
    const bw = w + expand * 2;
    const bh = h + expand * 2;

    ctx.save();
    ctx.strokeStyle = theme.primary;
    ctx.lineWidth = 2;
    ctx.shadowColor = `rgba(${theme.rgb}, 0.75)`;
    ctx.shadowBlur = 10;

    // Top-left
    ctx.beginPath();
    ctx.moveTo(bx, by + corner);
    ctx.lineTo(bx, by);
    ctx.lineTo(bx + corner, by);
    // Top-right
    ctx.moveTo(bx + bw - corner, by);
    ctx.lineTo(bx + bw, by);
    ctx.lineTo(bx + bw, by + corner);
    // Bottom-right
    ctx.moveTo(bx + bw, by + bh - corner);
    ctx.lineTo(bx + bw, by + bh);
    ctx.lineTo(bx + bw - corner, by + bh);
    // Bottom-left
    ctx.moveTo(bx + corner, by + bh);
    ctx.lineTo(bx, by + bh);
    ctx.lineTo(bx, by + bh - corner);
    ctx.stroke();

    // Subtle mid-edge lock-on ticks
    ctx.shadowBlur = 0;
    ctx.lineWidth = 1;
    ctx.strokeStyle = `rgba(${theme.rgb}, 0.55)`;
    const tick = 6;
    ctx.beginPath();
    ctx.moveTo(bx + bw * 0.5, by - tick);
    ctx.lineTo(bx + bw * 0.5, by + 2);
    ctx.moveTo(bx + bw * 0.5, by + bh - 2);
    ctx.lineTo(bx + bw * 0.5, by + bh + tick);
    ctx.moveTo(bx - tick, by + bh * 0.5);
    ctx.lineTo(bx + 2, by + bh * 0.5);
    ctx.moveTo(bx + bw - 2, by + bh * 0.5);
    ctx.lineTo(bx + bw + tick, by + bh * 0.5);
    ctx.stroke();
    ctx.restore();
  }

  _drawPolyline(ctx, points, closed = false) {
    if (!points || points.length < 2) return;
    ctx.beginPath();
    ctx.moveTo(points[0].x, points[0].y);
    for (let i = 1; i < points.length; i++) {
      ctx.lineTo(points[i].x, points[i].y);
    }
    if (closed) ctx.closePath();
    ctx.stroke();
  }

  _drawEyeRing(ctx, contourPts, irisCenter, eyeScore, theme, label, alignRight, nowMs) {
    if (!contourPts || contourPts.length < 4) return;
    const closingBoost = Math.min(1, Math.max(0, eyeScore));
    const isClosing = closingBoost >= this.config.blinkCloseThreshold * 0.85;

    ctx.save();
    // Subtle luminous fill that brightens when closing
    ctx.beginPath();
    ctx.moveTo(contourPts[0].x, contourPts[0].y);
    for (let i = 1; i < contourPts.length; i++) {
      ctx.lineTo(contourPts[i].x, contourPts[i].y);
    }
    ctx.closePath();
    ctx.fillStyle = isClosing
      ? `rgba(${theme.rgb}, ${0.18 + closingBoost * 0.28})`
      : `rgba(${theme.rgb}, 0.08)`;
    ctx.fill();

    // Glowing eye contour ring
    ctx.strokeStyle = isClosing ? theme.bright : theme.primary;
    ctx.lineWidth = 1.6 + closingBoost * 1.4;
    ctx.shadowColor = `rgba(${theme.rgb}, ${0.55 + closingBoost * 0.45})`;
    ctx.shadowBlur = 8 + closingBoost * 14;
    ctx.stroke();

    // Iris crosshair reticle
    const center = irisCenter || centroidOfPoints(contourPts);
    if (center) {
      const openness = Math.max(0.15, 1 - closingBoost);
      const r = 7 + openness * 3;
      ctx.shadowBlur = 6;
      ctx.strokeStyle = `rgba(${theme.rgb}, ${0.35 + openness * 0.55})`;
      ctx.lineWidth = 1.1;

      ctx.beginPath();
      ctx.arc(center.x, center.y, r * Math.max(0.35, openness), 0, Math.PI * 2);
      ctx.stroke();

      // Rotating inner ticks
      const rot = nowMs * 0.0018;
      const tickIn = r * 0.45;
      const tickOut = r * 1.35;
      ctx.beginPath();
      for (let k = 0; k < 4; k++) {
        const a = rot + (k * Math.PI) / 2;
        ctx.moveTo(center.x + Math.cos(a) * tickIn, center.y + Math.sin(a) * tickIn);
        ctx.lineTo(center.x + Math.cos(a) * tickOut, center.y + Math.sin(a) * tickOut);
      }
      ctx.stroke();

      // Center pinpoint dot
      ctx.fillStyle = theme.bright;
      ctx.beginPath();
      ctx.arc(center.x, center.y, 1.8, 0, Math.PI * 2);
      ctx.fill();
    }

    // Small L/R blink readout ticks beside eye
    let minX = Infinity;
    let maxX = -Infinity;
    let minY = Infinity;
    let maxY = -Infinity;
    for (const p of contourPts) {
      if (p.x < minX) minX = p.x;
      if (p.x > maxX) maxX = p.x;
      if (p.y < minY) minY = p.y;
      if (p.y > maxY) maxY = p.y;
    }
    const midY = (minY + maxY) * 0.5;
    const anchorX = alignRight ? maxX + 12 : minX - 12;
    const dir = alignRight ? 1 : -1;

    ctx.shadowBlur = 0;
    ctx.strokeStyle = `rgba(${theme.rgb}, 0.6)`;
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(alignRight ? maxX + 3 : minX - 3, midY);
    ctx.lineTo(anchorX, midY);
    ctx.stroke();

    // Mini closure bar tick
    const barW = 28;
    const barH = 3.5;
    const barX = alignRight ? anchorX + 2 : anchorX - 2 - barW;
    ctx.fillStyle = 'rgba(15, 23, 42, 0.72)';
    ctx.fillRect(barX, midY + 4, barW, barH);
    ctx.fillStyle = isClosing ? theme.bright : theme.primary;
    ctx.fillRect(barX, midY + 4, barW * closingBoost, barH);

    ctx.font = '600 10px ui-monospace, SFMono-Regular, Menlo, Consolas, monospace';
    ctx.fillStyle = isClosing ? theme.bright : `rgba(${theme.rgb}, 0.92)`;
    ctx.textAlign = alignRight ? 'left' : 'right';
    ctx.textBaseline = 'bottom';
    const pct = Math.round(closingBoost * 100);
    ctx.fillText(`${label} ${String(pct).padStart(2, '0')}%`, anchorX + dir * 2, midY + 1);
    ctx.restore();
  }

  _drawBlinkRipple(ctx, cx, cy, baseRadius, theme, nowMs) {
    if (nowMs >= this._blinkFlashUntilMs) return;
    const duration = Math.max(1, this._blinkFlashUntilMs - this._blinkFlashStartMs);
    const p = Math.min(1, Math.max(0, (nowMs - this._blinkFlashStartMs) / duration));
    const alpha = (1 - p) * 0.75;
    const r = baseRadius * (0.85 + p * 0.95);

    ctx.save();
    ctx.strokeStyle = `rgba(${theme.rgb}, ${alpha})`;
    ctx.lineWidth = 2.2 * (1 - p * 0.5);
    ctx.shadowColor = `rgba(${theme.rgb}, ${alpha})`;
    ctx.shadowBlur = 14;
    ctx.beginPath();
    ctx.arc(cx, cy, r, 0, Math.PI * 2);
    ctx.stroke();
    ctx.restore();
  }

  _drawAlertEdgePulse(ctx, width, height, theme, nowMs) {
    if (this.alertLevel === 'normal') return;
    const intensity =
      this.alertLevel === 'alarm'
        ? 0.22 + 0.16 * (0.5 + 0.5 * Math.sin(nowMs * 0.018))
        : 0.1 + 0.06 * (0.5 + 0.5 * Math.sin(nowMs * 0.008));

    ctx.save();
    const grad = ctx.createRadialGradient(
      width * 0.5,
      height * 0.5,
      Math.min(width, height) * 0.28,
      width * 0.5,
      height * 0.5,
      Math.max(width, height) * 0.72
    );
    grad.addColorStop(0, 'rgba(0, 0, 0, 0)');
    grad.addColorStop(1, `rgba(${theme.rgb}, ${intensity})`);
    ctx.fillStyle = grad;
    ctx.fillRect(0, 0, width, height);
    ctx.restore();
  }

  _renderWebcamCanvas(ctx, width, height, video, ready, landmarks, blinkResult, nowMs) {
    const theme = this._getTheme(nowMs);
    ctx.clearRect(0, 0, width, height);
    ctx.fillStyle = '#060910';
    ctx.fillRect(0, 0, width, height);

    let drawW = width;
    let drawH = height;
    let offsetX = 0;
    let offsetY = 0;

    if (ready && video) {
      const vw = video.videoWidth;
      const vh = video.videoHeight;
      const videoAspect = vw / vh;
      const canvasAspect = width / height;

      if (videoAspect > canvasAspect) {
        drawH = height;
        drawW = height * videoAspect;
        offsetX = (width - drawW) * 0.5;
      } else {
        drawW = width;
        drawH = width / videoAspect;
        offsetY = (height - drawH) * 0.5;
      }

      // Mirror webcam smoothly
      ctx.save();
      ctx.translate(width, 0);
      ctx.scale(-1, 1);
      ctx.drawImage(video, offsetX, offsetY, drawW, drawH);
      ctx.restore();

      // Subtle tactical vignette so overlays pop cleanly
      const vig = ctx.createRadialGradient(
        width * 0.5,
        height * 0.5,
        Math.min(width, height) * 0.3,
        width * 0.5,
        height * 0.5,
        Math.max(width, height) * 0.72
      );
      vig.addColorStop(0, 'rgba(6, 10, 18, 0.04)');
      vig.addColorStop(1, 'rgba(4, 7, 14, 0.56)');
      ctx.fillStyle = vig;
      ctx.fillRect(0, 0, width, height);
    }

    const mapPoint = (lm) => ({
      x: offsetX + (1 - lm.x) * drawW,
      y: offsetY + lm.y * drawH,
    });

    if (landmarks && landmarks.length >= 388) {
      const ovalPts = FACE_OVAL.map((idx) => landmarks[idx]).filter(Boolean).map(mapPoint);
      const jawPts = JAWLINE_CONTOUR.map((idx) => landmarks[idx]).filter(Boolean).map(mapPoint);
      const leftBrowPts = LEFT_EYEBROW.map((idx) => landmarks[idx]).filter(Boolean).map(mapPoint);
      const rightBrowPts = RIGHT_EYEBROW.map((idx) => landmarks[idx]).filter(Boolean).map(mapPoint);
      const nosePts = NOSE_BRIDGE.map((idx) => landmarks[idx]).filter(Boolean).map(mapPoint);
      const leftEyePts = LEFT_EYE_CONTOUR.map((idx) => landmarks[idx]).filter(Boolean).map(mapPoint);
      const rightEyePts = RIGHT_EYE_CONTOUR.map((idx) => landmarks[idx]).filter(Boolean).map(mapPoint);

      // Compute face bounding box from oval
      let minX = Infinity;
      let maxX = -Infinity;
      let minY = Infinity;
      let maxY = -Infinity;
      for (const p of ovalPts) {
        if (p.x < minX) minX = p.x;
        if (p.x > maxX) maxX = p.x;
        if (p.y < minY) minY = p.y;
        if (p.y > maxY) maxY = p.y;
      }

      const padX = (maxX - minX) * 0.14;
      const padY = (maxY - minY) * 0.12;
      this._drawCornerBrackets(
        ctx,
        minX - padX,
        minY - padY,
        maxX - minX + padX * 2,
        maxY - minY + padY * 2,
        theme,
        nowMs
      );

      // Subtle jawline, brow, and nose bridge wireframe
      ctx.save();
      ctx.strokeStyle = `rgba(${theme.rgb}, 0.28)`;
      ctx.lineWidth = 1.1;
      this._drawPolyline(ctx, jawPts, false);
      ctx.strokeStyle = `rgba(${theme.rgb}, 0.42)`;
      ctx.lineWidth = 1.25;
      this._drawPolyline(ctx, leftBrowPts, false);
      this._drawPolyline(ctx, rightBrowPts, false);
      ctx.strokeStyle = `rgba(${theme.rgb}, 0.22)`;
      this._drawPolyline(ctx, nosePts, false);

      // Key tracking node dots
      ctx.fillStyle = `rgba(${theme.rgb}, 0.55)`;
      for (let i = 0; i < jawPts.length; i += 2) {
        ctx.beginPath();
        ctx.arc(jawPts[i].x, jawPts[i].y, 1.4, 0, Math.PI * 2);
        ctx.fill();
      }
      ctx.restore();

      const leftIris = landmarks[LEFT_IRIS_INDEX] ? mapPoint(landmarks[LEFT_IRIS_INDEX]) : null;
      const rightIris = landmarks[RIGHT_IRIS_INDEX] ? mapPoint(landmarks[RIGHT_IRIS_INDEX]) : null;

      // In mirrored view, MediaPipe 33..133 appears on canvas right; 362..263 on canvas left
      const leftEyeCenter = centroidOfPoints(leftEyePts);
      const rightEyeCenter = centroidOfPoints(rightEyePts);
      const leftEyeOnRightSide =
        leftEyeCenter && rightEyeCenter ? leftEyeCenter.x > rightEyeCenter.x : true;

      this._drawEyeRing(
        ctx,
        leftEyePts,
        leftIris,
        blinkResult.leftScore,
        theme,
        'L',
        leftEyeOnRightSide,
        nowMs
      );
      this._drawEyeRing(
        ctx,
        rightEyePts,
        rightIris,
        blinkResult.rightScore,
        theme,
        'R',
        !leftEyeOnRightSide,
        nowMs
      );

      if (leftEyeCenter && rightEyeCenter) {
        this._drawBlinkRipple(
          ctx,
          (leftEyeCenter.x + rightEyeCenter.x) * 0.5,
          (leftEyeCenter.y + rightEyeCenter.y) * 0.5,
          Math.max(40, Math.abs(leftEyeCenter.x - rightEyeCenter.x) * 0.85),
          theme,
          nowMs
        );
      }
    } else {
      // Searching reticle when no face is detected
      const cx = width * 0.5;
      const cy = height * 0.5;
      const r = Math.min(width, height) * 0.22;
      ctx.save();
      ctx.strokeStyle = `rgba(${theme.rgb}, 0.45)`;
      ctx.lineWidth = 1.5;
      ctx.setLineDash([8, 6]);
      ctx.beginPath();
      ctx.ellipse(cx, cy, r * 0.82, r * 1.05, 0, 0, Math.PI * 2);
      ctx.stroke();
      ctx.setLineDash([]);
      ctx.font = '600 11px ui-monospace, SFMono-Regular, Menlo, Consolas, monospace';
      ctx.fillStyle = `rgba(${theme.rgb}, 0.85)`;
      ctx.textAlign = 'center';
      ctx.fillText('SCANNING // ALIGN FACE IN FRAME', cx, cy + r * 1.25);
      ctx.restore();
    }

    this._drawAlertEdgePulse(ctx, width, height, theme, nowMs);
  }

  _renderDemoCanvas(ctx, width, height, sample, blinkResult, nowMs) {
    const theme = this._getTheme(nowMs);
    const { geometry } = sample;

    ctx.clearRect(0, 0, width, height);

    // 1. Tactical deep obsidian radial backdrop
    const bgGrad = ctx.createRadialGradient(
      width * 0.5,
      height * 0.48,
      20,
      width * 0.5,
      height * 0.5,
      Math.max(width, height) * 0.72
    );
    bgGrad.addColorStop(0, '#0d1624');
    bgGrad.addColorStop(0.55, '#070c14');
    bgGrad.addColorStop(1, '#04070c');
    ctx.fillStyle = bgGrad;
    ctx.fillRect(0, 0, width, height);

    // Subtle alert ambient core glow
    const ambient = ctx.createRadialGradient(
      width * 0.5,
      height * 0.48,
      10,
      width * 0.5,
      height * 0.48,
      Math.min(width, height) * 0.48
    );
    ambient.addColorStop(0, theme.bgGlow);
    ambient.addColorStop(1, 'rgba(0, 0, 0, 0)');
    ctx.fillStyle = ambient;
    ctx.fillRect(0, 0, width, height);

    // 2. Subtle tactical scanline grid & moving horizontal telemetry sweep
    ctx.save();
    const gridStep = 34;
    ctx.strokeStyle = `rgba(${theme.rgb}, 0.06)`;
    ctx.lineWidth = 1;
    ctx.beginPath();
    for (let x = (width % gridStep) * 0.5; x < width; x += gridStep) {
      ctx.moveTo(x, 0);
      ctx.lineTo(x, height);
    }
    for (let y = (height % gridStep) * 0.5; y < height; y += gridStep) {
      ctx.moveTo(0, y);
      ctx.lineTo(width, y);
    }
    ctx.stroke();

    // Horizontal scanlines
    ctx.fillStyle = 'rgba(0, 0, 0, 0.16)';
    for (let y = 0; y < height; y += 4) {
      ctx.fillRect(0, y, width, 1);
    }

    // Sweeping radar scanner bar
    const sweepY = ((nowMs * 0.055) % (height + 120)) - 60;
    const sweepGrad = ctx.createLinearGradient(0, sweepY - 36, 0, sweepY + 36);
    sweepGrad.addColorStop(0, 'rgba(0, 0, 0, 0)');
    sweepGrad.addColorStop(0.5, `rgba(${theme.rgb}, 0.11)`);
    sweepGrad.addColorStop(1, 'rgba(0, 0, 0, 0)');
    ctx.fillStyle = sweepGrad;
    ctx.fillRect(0, sweepY - 36, width, 72);
    ctx.restore();

    // Isotropic mapping so synthetic face never distorts at any aspect ratio
    const unitPx = Math.min(width, height) * 0.98;
    const cxScreen = width * 0.5;
    const cyScreen = height * 0.53;
    const mapPt = (pt) => ({
      x: cxScreen + (pt.x - 0.5) * unitPx,
      y: cyScreen + (pt.y - 0.5) * unitPx,
    });

    const ovalPts = geometry.oval.map(mapPt);
    const leftEarOuter = geometry.catEars.left.map(mapPt);
    const leftEarInner = geometry.catEars.leftInner.map(mapPt);
    const rightEarOuter = geometry.catEars.right.map(mapPt);
    const rightEarInner = geometry.catEars.rightInner.map(mapPt);
    const jawPts = geometry.jawline.map(mapPt);
    const leftBrowPts = geometry.leftBrow.map(mapPt);
    const rightBrowPts = geometry.rightBrow.map(mapPt);
    const leftEyePts = geometry.leftEye.map(mapPt);
    const rightEyePts = geometry.rightEye.map(mapPt);
    const leftIris = mapPt(geometry.leftIris);
    const rightIris = mapPt(geometry.rightIris);
    const noseBridgePts = geometry.noseBridge.map(mapPt);
    const noseDiamondPts = geometry.noseDiamond.map(mapPt);
    const mouthPts = geometry.mouth.map(mapPt);
    const landmarkPts = geometry.landmarks.map(mapPt);

    // 3. Outer tactical lock-on brackets around synthetic guardian head
    const bMin = mapPt({ x: geometry.bounds.minX, y: geometry.bounds.minY });
    const bMax = mapPt({ x: geometry.bounds.maxX, y: geometry.bounds.maxY });
    const pad = unitPx * 0.055;
    this._drawCornerBrackets(
      ctx,
      bMin.x - pad,
      bMin.y - pad * 0.7,
      bMax.x - bMin.x + pad * 2,
      bMax.y - bMin.y + pad * 1.6,
      theme,
      nowMs
    );

    // 4. Translucent cyber-visor silhouette fill
    ctx.save();
    ctx.beginPath();
    ctx.moveTo(ovalPts[0].x, ovalPts[0].y);
    for (let i = 1; i < ovalPts.length; i++) {
      ctx.lineTo(ovalPts[i].x, ovalPts[i].y);
    }
    ctx.closePath();
    const faceFill = ctx.createLinearGradient(0, bMin.y, 0, bMax.y);
    faceFill.addColorStop(0, `rgba(${theme.rgb}, 0.09)`);
    faceFill.addColorStop(0.55, `rgba(${theme.rgb}, 0.035)`);
    faceFill.addColorStop(1, `rgba(${theme.rgb}, 0.07)`);
    ctx.fillStyle = faceFill;
    ctx.fill();

    // Wireframe geometric cheek & forehead facets
    ctx.strokeStyle = `rgba(${theme.rgb}, 0.2)`;
    ctx.lineWidth = 1;
    for (const seg of geometry.cheekMesh) {
      this._drawPolyline(ctx, seg.map(mapPt), false);
    }

    // Subtle futuristic cat-guardian ears
    ctx.strokeStyle = `rgba(${theme.rgb}, 0.78)`;
    ctx.lineWidth = 1.8;
    ctx.shadowColor = `rgba(${theme.rgb}, 0.6)`;
    ctx.shadowBlur = 10;
    this._drawPolyline(ctx, leftEarOuter, false);
    this._drawPolyline(ctx, rightEarOuter, false);

    ctx.shadowBlur = 4;
    ctx.strokeStyle = `rgba(${theme.rgb}, 0.36)`;
    ctx.lineWidth = 1.1;
    this._drawPolyline(ctx, leftEarInner, false);
    this._drawPolyline(ctx, rightEarInner, false);

    // Face oval & crisp jawline highlight
    ctx.strokeStyle = `rgba(${theme.rgb}, 0.5)`;
    ctx.lineWidth = 1.4;
    this._drawPolyline(ctx, ovalPts, true);

    ctx.strokeStyle = `rgba(${theme.rgb}, 0.85)`;
    ctx.lineWidth = 1.8;
    this._drawPolyline(ctx, jawPts, false);

    // Expressive tactical brow arcs
    ctx.strokeStyle = theme.bright;
    ctx.lineWidth = 1.8;
    ctx.shadowBlur = 8;
    this._drawPolyline(ctx, leftBrowPts, false);
    this._drawPolyline(ctx, rightBrowPts, false);

    // Nose bridge, feline sensor nose diamond, mouth & cheek whiskers
    ctx.shadowBlur = 0;
    ctx.strokeStyle = `rgba(${theme.rgb}, 0.42)`;
    ctx.lineWidth = 1.2;
    this._drawPolyline(ctx, noseBridgePts, false);
    this._drawPolyline(ctx, noseDiamondPts, true);

    ctx.strokeStyle = `rgba(${theme.rgb}, 0.58)`;
    ctx.lineWidth = 1.4;
    this._drawPolyline(ctx, mouthPts, false);

    ctx.strokeStyle = `rgba(${theme.rgb}, 0.32)`;
    ctx.lineWidth = 1;
    for (const wSeg of geometry.whiskers) {
      this._drawPolyline(ctx, wSeg.map(mapPt), false);
    }

    // Live pulsing landmark vertices
    ctx.fillStyle = `rgba(${theme.rgb}, ${0.52 + 0.25 * theme.pulse})`;
    for (let i = 0; i < landmarkPts.length; i++) {
      const p = landmarkPts[i];
      ctx.beginPath();
      ctx.arc(p.x, p.y, 1.65, 0, Math.PI * 2);
      ctx.fill();
    }
    ctx.restore();

    // 5. Glowing blinking eyes with iris crosshairs & L/R closure readout ticks
    this._drawEyeRing(ctx, leftEyePts, leftIris, blinkResult.leftScore, theme, 'L', false, nowMs);
    this._drawEyeRing(ctx, rightEyePts, rightIris, blinkResult.rightScore, theme, 'R', true, nowMs);

    // Blink confirmation pulse ring
    this._drawBlinkRipple(
      ctx,
      (leftIris.x + rightIris.x) * 0.5,
      (leftIris.y + rightIris.y) * 0.5,
      Math.max(46, Math.abs(rightIris.x - leftIris.x) * 0.92),
      theme,
      nowMs
    );

    // 6. Subtle telemetry readout placed cleanly above the bottom HUD bar
    ctx.save();
    ctx.font = '500 10px ui-monospace, SFMono-Regular, Menlo, Consolas, monospace';
    ctx.fillStyle = `rgba(${theme.rgb}, 0.68)`;
    ctx.textAlign = 'left';
    ctx.textBaseline = 'bottom';
    ctx.fillText(
      `SYNTHETIC GUARDIAN // EAR ${sample.earAvg.toFixed(2)} // ${blinkResult.eyeState}`,
      18,
      Math.max(24, height - 74)
    );
    ctx.restore();

    this._drawAlertEdgePulse(ctx, width, height, theme, nowMs);
  }
}
