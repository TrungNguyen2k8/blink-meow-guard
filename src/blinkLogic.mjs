/**
 * Pure, zero-DOM blink detection, Eye Aspect Ratio (EAR) calculation,
 * and synthetic Demo Face simulator for Blink-to-Meow Face Guard.
 */

import { DEFAULT_CONFIG } from './contracts.mjs';

export const LEFT_EYE_EAR_INDICES = Object.freeze([33, 160, 158, 133, 153, 144]);
export const RIGHT_EYE_EAR_INDICES = Object.freeze([362, 385, 387, 263, 373, 380]);

const DEFAULT_EAR_FULLY_OPEN = 0.31;
const DEFAULT_EAR_FULLY_CLOSED = 0.11;
const DEFAULT_SMOOTHING_TAU_MS = 20;

function clamp(value, min, max) {
  if (!Number.isFinite(value)) return min;
  return Math.min(max, Math.max(min, value));
}

function clamp01(value) {
  return clamp(value, 0, 1);
}

function dist2D(a, b) {
  return Math.hypot(a.x - b.x, a.y - b.y);
}

function isValidPoint(pt) {
  return Boolean(pt && Number.isFinite(pt.x) && Number.isFinite(pt.y));
}

function singleEyeEAR(landmarks, indices) {
  const [i1, i2, i3, i4, i5, i6] = indices;
  const p1 = landmarks[i1];
  const p2 = landmarks[i2];
  const p3 = landmarks[i3];
  const p4 = landmarks[i4];
  const p5 = landmarks[i5];
  const p6 = landmarks[i6];

  if (
    !isValidPoint(p1) ||
    !isValidPoint(p2) ||
    !isValidPoint(p3) ||
    !isValidPoint(p4) ||
    !isValidPoint(p5) ||
    !isValidPoint(p6)
  ) {
    return null;
  }

  const horizontal = dist2D(p1, p4);
  if (horizontal <= 1e-6) {
    return null;
  }

  const verticalA = dist2D(p2, p6);
  const verticalB = dist2D(p3, p5);
  return (verticalA + verticalB) / (2 * horizontal);
}

function earToBlinkScore(ear, openEar = DEFAULT_EAR_FULLY_OPEN, closedEar = DEFAULT_EAR_FULLY_CLOSED) {
  if (!Number.isFinite(ear) || openEar <= closedEar) return 0;
  return clamp01((openEar - ear) / (openEar - closedEar));
}

/**
 * Computes left/right Eye Aspect Ratio (EAR) and normalized blink closure scores
 * from MediaPipe 478-point face landmarks.
 *
 * Standard landmark indices:
 * - left:  [33, 160, 158, 133, 153, 144]
 * - right: [362, 385, 387, 263, 373, 380]
 */
export function computeEAR(landmarks, options = {}) {
  const empty = {
    earLeft: 0,
    earRight: 0,
    earAvg: 0,
    blinkScoreLeft: 0,
    blinkScoreRight: 0,
  };

  if (!Array.isArray(landmarks) || landmarks.length === 0) {
    return empty;
  }

  const openEar = Number.isFinite(options.earFullyOpen)
    ? options.earFullyOpen
    : DEFAULT_EAR_FULLY_OPEN;
  const closedEar = Number.isFinite(options.earFullyClosed)
    ? options.earFullyClosed
    : DEFAULT_EAR_FULLY_CLOSED;

  const left = singleEyeEAR(landmarks, LEFT_EYE_EAR_INDICES);
  const right = singleEyeEAR(landmarks, RIGHT_EYE_EAR_INDICES);

  if (left === null && right === null) {
    return empty;
  }

  const earLeft = left ?? right;
  const earRight = right ?? left;
  const earAvg = (earLeft + earRight) / 2;

  return {
    earLeft,
    earRight,
    earAvg,
    blinkScoreLeft: earToBlinkScore(earLeft, openEar, closedEar),
    blinkScoreRight: earToBlinkScore(earRight, openEar, closedEar),
  };
}

/**
 * Hysteresis + exponential-smoothed blink detector that emits exactly ONE
 * blink event per deliberate blink or sustained eye closure, while rejecting
 * micro-jitter, single-eye artifacts, and refractory double-triggers.
 */
export class BlinkDetector {
  constructor(options = {}) {
    this.config = {
      blinkCloseThreshold: DEFAULT_CONFIG.blinkCloseThreshold,
      blinkOpenThreshold: DEFAULT_CONFIG.blinkOpenThreshold,
      blinkMinDurationMs: DEFAULT_CONFIG.blinkMinDurationMs,
      blinkMaxSingleHoldMs: DEFAULT_CONFIG.blinkMaxSingleHoldMs,
      blinkRefractoryMs: DEFAULT_CONFIG.blinkRefractoryMs,
      smoothingTauMs: DEFAULT_SMOOTHING_TAU_MS,
      smoothingAlpha: null,
    };

    this.setConfig(options);
    this.reset();
  }

  setConfig(partial = {}) {
    if (!partial || typeof partial !== 'object') return;

    const numericKeys = [
      'blinkCloseThreshold',
      'blinkOpenThreshold',
      'blinkMinDurationMs',
      'blinkMaxSingleHoldMs',
      'blinkRefractoryMs',
      'smoothingTauMs',
    ];

    for (const key of numericKeys) {
      if (Number.isFinite(partial[key])) {
        this.config[key] = partial[key];
      }
    }

    if (partial.smoothingAlpha === null) {
      this.config.smoothingAlpha = null;
    } else if (Number.isFinite(partial.smoothingAlpha)) {
      this.config.smoothingAlpha = clamp(partial.smoothingAlpha, 0.05, 1);
    }

    this.config.blinkCloseThreshold = clamp(this.config.blinkCloseThreshold, 0.15, 0.95);
    this.config.blinkOpenThreshold = clamp(this.config.blinkOpenThreshold, 0.02, 0.9);
    this.config.blinkMinDurationMs = Math.max(0, this.config.blinkMinDurationMs);
    this.config.blinkMaxSingleHoldMs = Math.max(
      this.config.blinkMinDurationMs,
      this.config.blinkMaxSingleHoldMs
    );
    this.config.blinkRefractoryMs = Math.max(0, this.config.blinkRefractoryMs);
    this.config.smoothingTauMs = Math.max(1, this.config.smoothingTauMs);
  }

  reset() {
    this._eyeState = 'OPEN';
    this._leftScore = 0;
    this._rightScore = 0;
    this._combinedScore = 0;
    this._facePresent = false;
    this._closedSinceMs = null;
    this._emittedForCurrentClosure = false;
    this._peakScore = 0;
    this._peakLeftScore = 0;
    this._peakRightScore = 0;
    this._lastBlinkAtMs = null;
    this._lastTimestampMs = null;
    this._blinkCount = 0;
    this._holdDurationMs = 0;
  }

  getState() {
    return {
      eyeState: this._eyeState,
      leftScore: this._leftScore,
      rightScore: this._rightScore,
      combinedScore: this._combinedScore,
      facePresent: this._facePresent,
      blinkCount: this._blinkCount,
      lastBlinkAtMs: this._lastBlinkAtMs,
      closedSinceMs: this._closedSinceMs,
      holdDurationMs: this._holdDurationMs,
      exceededMaxHold: this._holdDurationMs >= this.config.blinkMaxSingleHoldMs,
      config: { ...this.config },
    };
  }

  _getEffectiveOpenThreshold() {
    const close = this.config.blinkCloseThreshold;
    const open = this.config.blinkOpenThreshold;
    if (open < close) return open;
    return Math.max(0.05, close - 0.12);
  }

  _computeAlpha(dtMs) {
    if (Number.isFinite(this.config.smoothingAlpha)) {
      return this.config.smoothingAlpha;
    }
    if (dtMs <= 0) return 1;
    return clamp(1 - Math.exp(-dtMs / this.config.smoothingTauMs), 0.12, 0.95);
  }

  _combineScores(left, right) {
    // Weighted blend emphasizing bilateral agreement:
    // equal L & R -> exact identity; single-eye artifact is attenuated;
    // slightly asymmetric real blink still clears threshold reliably.
    const avg = (left + right) * 0.5;
    const min = Math.min(left, right);
    return 0.75 * avg + 0.25 * min;
  }

  update({ leftBlink = 0, rightBlink = 0, timestampMs = Date.now(), facePresent = true } = {}) {
    const nowMs = Number.isFinite(timestampMs) ? timestampMs : Date.now();

    if (!facePresent) {
      this._facePresent = false;
      this._eyeState = 'OPEN';
      this._closedSinceMs = null;
      this._emittedForCurrentClosure = false;
      this._peakScore = 0;
      this._peakLeftScore = 0;
      this._peakRightScore = 0;
      this._holdDurationMs = 0;
      this._lastTimestampMs = null;
      this._leftScore = 0;
      this._rightScore = 0;
      this._combinedScore = 0;

      return {
        blinkDetected: false,
        blinkEvent: null,
        eyeState: 'OPEN',
        leftScore: 0,
        rightScore: 0,
        combinedScore: 0,
      };
    }

    const rawLeft = clamp01(leftBlink);
    const rawRight = clamp01(rightBlink);

    if (this._lastTimestampMs === null) {
      this._leftScore = rawLeft;
      this._rightScore = rawRight;
    } else {
      const dtMs = Math.max(0, nowMs - this._lastTimestampMs);
      const alpha = this._computeAlpha(dtMs);
      this._leftScore = alpha * rawLeft + (1 - alpha) * this._leftScore;
      this._rightScore = alpha * rawRight + (1 - alpha) * this._rightScore;
    }

    this._lastTimestampMs = nowMs;
    this._facePresent = true;
    this._combinedScore = this._combineScores(this._leftScore, this._rightScore);

    const closeThreshold = this.config.blinkCloseThreshold;
    const openThreshold = this._getEffectiveOpenThreshold();
    const minDurationMs = this.config.blinkMinDurationMs;
    const maxHoldMs = this.config.blinkMaxSingleHoldMs;
    const refractoryMs = this.config.blinkRefractoryMs;

    let blinkDetected = false;
    let blinkEvent = null;

    const outsideRefractory =
      this._lastBlinkAtMs === null || nowMs - this._lastBlinkAtMs >= refractoryMs;

    if (this._eyeState === 'OPEN') {
      this._holdDurationMs = 0;
      if (this._combinedScore >= closeThreshold) {
        this._eyeState = 'CLOSED';
        this._closedSinceMs = nowMs;
        this._emittedForCurrentClosure = false;
        this._peakScore = this._combinedScore;
        this._peakLeftScore = this._leftScore;
        this._peakRightScore = this._rightScore;

        // Edge case: if minDurationMs is explicitly configured to 0
        if (minDurationMs === 0 && outsideRefractory) {
          blinkDetected = true;
          this._emittedForCurrentClosure = true;
          this._lastBlinkAtMs = nowMs;
          this._blinkCount += 1;
          blinkEvent = {
            timestampMs: nowMs,
            peakScore: this._peakScore,
            durationMs: 0,
            leftScore: this._peakLeftScore,
            rightScore: this._peakRightScore,
          };
        }
      }
    } else {
      // Currently CLOSED
      const durationMs = Math.max(0, nowMs - (this._closedSinceMs ?? nowMs));
      this._holdDurationMs = durationMs;

      if (this._combinedScore > this._peakScore) {
        this._peakScore = this._combinedScore;
      }
      if (this._leftScore > this._peakLeftScore) {
        this._peakLeftScore = this._leftScore;
      }
      if (this._rightScore > this._peakRightScore) {
        this._peakRightScore = this._rightScore;
      }

      if (this._combinedScore <= openThreshold) {
        // Reopening: if a crisp quick blink wasn't emitted yet and lasted >= minDurationMs, emit once now
        if (!this._emittedForCurrentClosure && durationMs >= minDurationMs && outsideRefractory) {
          blinkDetected = true;
          this._emittedForCurrentClosure = true;
          this._lastBlinkAtMs = nowMs;
          this._blinkCount += 1;
          blinkEvent = {
            timestampMs: nowMs,
            peakScore: this._peakScore,
            durationMs: Math.min(durationMs, maxHoldMs),
            leftScore: this._peakLeftScore,
            rightScore: this._peakRightScore,
          };
        }

        this._eyeState = 'OPEN';
        this._closedSinceMs = null;
        this._emittedForCurrentClosure = false;
        this._peakScore = 0;
        this._peakLeftScore = 0;
        this._peakRightScore = 0;
        this._holdDurationMs = 0;
      } else if (!this._emittedForCurrentClosure && durationMs >= minDurationMs) {
        // Confirmed sustained closure: emit ONCE immediately (prevents cheating by keeping eyes shut!)
        if (outsideRefractory) {
          blinkDetected = true;
          this._emittedForCurrentClosure = true;
          this._lastBlinkAtMs = nowMs;
          this._blinkCount += 1;
          blinkEvent = {
            timestampMs: nowMs,
            peakScore: this._peakScore,
            durationMs: Math.min(durationMs, maxHoldMs),
            leftScore: this._peakLeftScore,
            rightScore: this._peakRightScore,
          };
        }
      }
    }

    return {
      blinkDetected,
      blinkEvent,
      eyeState: this._eyeState,
      leftScore: this._leftScore,
      rightScore: this._rightScore,
      combinedScore: this._combinedScore,
    };
  }
}

/**
 * Generates realistic animated synthetic face telemetry, smooth 180ms blink curves,
 * and normalized futuristic face geometry for Demo Mode (no physical webcam required).
 */
export class DemoFaceSimulator {
  constructor(options = {}) {
    this.baselineBlink = Number.isFinite(options.baselineBlink) ? options.baselineBlink : 0.05;
    this.peakBlink = Number.isFinite(options.peakBlink) ? options.peakBlink : 0.92;
    this.blinkDurationMs = Number.isFinite(options.blinkDurationMs) ? options.blinkDurationMs : 180;
    this.autoBlink = Boolean(options.autoBlink);
    this.autoBlinkIntervalMs = Number.isFinite(options.autoBlinkIntervalMs)
      ? options.autoBlinkIntervalMs
      : 4800;

    this._blinkStartMs = null;
    this._lastSampleMs = null;
    this._nextAutoBlinkMs = null;
  }

  reset() {
    this._blinkStartMs = null;
    this._lastSampleMs = null;
    this._nextAutoBlinkMs = null;
  }

  triggerBlink(nowMs) {
    const t = Number.isFinite(nowMs)
      ? nowMs
      : this._lastSampleMs !== null
      ? this._lastSampleMs
      : Date.now();
    this._blinkStartMs = t;
    return t;
  }

  isBlinking(nowMs) {
    if (this._blinkStartMs === null) return false;
    const elapsed = nowMs - this._blinkStartMs;
    return elapsed >= 0 && elapsed <= this.blinkDurationMs;
  }

  _blinkEnvelope(elapsedMs) {
    if (elapsedMs < 0 || elapsedMs > this.blinkDurationMs) return 0;
    const progress = elapsedMs / this.blinkDurationMs;
    // Realistic human blink asymmetry: brisk closure (first 40%), smooth reopen (last 60%)
    const peakFraction = 0.4;
    if (progress <= peakFraction) {
      const u = progress / peakFraction;
      return 0.5 - 0.5 * Math.cos(Math.PI * u);
    }
    const u = (progress - peakFraction) / (1 - peakFraction);
    return 0.5 + 0.5 * Math.cos(Math.PI * u);
  }

  _buildEyeContour(cx, cy, rx, ry, openness, rollCos, rollSin, faceCx, faceCy) {
    // 16-point almond eye polygon whose vertical opening compresses smoothly as blink increases
    const openScale = clamp(openness, 0.06, 1);
    const pts = [];
    const steps = 16;
    for (let i = 0; i < steps; i++) {
      const angle = (i / steps) * Math.PI * 2;
      const cosA = Math.cos(angle);
      const sinA = Math.sin(angle);
      // Pinched almond corners near cosA = +/-1
      const cornerPinch = Math.pow(Math.max(0, 1 - cosA * cosA), 0.72);
      const dx = cosA * rx;
      // Upper lid drops further than lower lid rises during a realistic blink
      const lidBias = sinA < 0 ? 1.08 : 0.85;
      const dy = Math.sign(sinA) * cornerPinch * ry * openScale * lidBias;
      const px = cx + dx;
      const py = cy + dy;
      pts.push(this._rotateAround(px, py, faceCx, faceCy, rollCos, rollSin));
    }
    return pts;
  }

  _rotateAround(x, y, cx, cy, cosR, sinR) {
    const dx = x - cx;
    const dy = y - cy;
    return {
      x: cx + dx * cosR - dy * sinR,
      y: cy + dx * sinR + dy * cosR,
    };
  }

  sample(nowMs = Date.now()) {
    const tMs = Number.isFinite(nowMs) ? nowMs : Date.now();
    this._lastSampleMs = tMs;

    if (this.autoBlink) {
      if (this._nextAutoBlinkMs === null) {
        this._nextAutoBlinkMs = tMs + this.autoBlinkIntervalMs;
      } else if (tMs >= this._nextAutoBlinkMs && !this.isBlinking(tMs)) {
        this._blinkStartMs = tMs;
        this._nextAutoBlinkMs = tMs + this.autoBlinkIntervalMs;
      }
    }

    const tSec = tMs / 1000;

    // Gentle breathing and head sway
    const breath = Math.sin(tSec * 1.45);
    const swayX = Math.sin(tSec * 0.72) * 0.016 + Math.sin(tSec * 0.31) * 0.008;
    const swayY = breath * 0.011 + Math.cos(tSec * 0.53) * 0.006;
    const yaw = Math.sin(tSec * 0.65) * 0.09;
    const pitch = Math.sin(tSec * 0.9) * 0.05;
    const roll = Math.sin(tSec * 0.58) * 0.032;

    // Blink score computation
    let envelopeL = 0;
    let envelopeR = 0;
    let blinking = false;

    if (this._blinkStartMs !== null) {
      const elapsed = tMs - this._blinkStartMs;
      if (elapsed >= 0 && elapsed <= this.blinkDurationMs) {
        blinking = true;
        envelopeL = this._blinkEnvelope(elapsed);
        // Tiny 2ms natural ocular phase offset while reaching identical peak
        envelopeR = this._blinkEnvelope(clamp(elapsed - 1.5, 0, this.blinkDurationMs));
        if (Math.abs(elapsed - this.blinkDurationMs * 0.4) < 8) {
          envelopeR = Math.max(envelopeR, envelopeL * 0.995);
        }
      } else if (elapsed > this.blinkDurationMs) {
        this._blinkStartMs = null;
      }
    }

    // Subtle organic baseline flutter when open (kept tiny so it never approaches threshold)
    const microFlutter = blinking ? 0 : Math.sin(tSec * 2.3) * 0.006;
    const span = this.peakBlink - this.baselineBlink;
    const leftBlink = clamp01(this.baselineBlink + microFlutter + span * envelopeL);
    const rightBlink = clamp01(this.baselineBlink - microFlutter * 0.5 + span * envelopeR);

    const earLeft = DEFAULT_EAR_FULLY_OPEN - leftBlink * (DEFAULT_EAR_FULLY_OPEN - DEFAULT_EAR_FULLY_CLOSED);
    const earRight = DEFAULT_EAR_FULLY_OPEN - rightBlink * (DEFAULT_EAR_FULLY_OPEN - DEFAULT_EAR_FULLY_CLOSED);
    const earAvg = (earLeft + earRight) * 0.5;

    // Build normalized 0..1 futuristic cat-guardian / humanoid synthetic face geometry
    const cx = 0.5 + swayX;
    const cy = 0.51 + swayY;
    const scale = 1 + breath * 0.012;
    const cosR = Math.cos(roll);
    const sinR = Math.sin(roll);
    const pt = (dx, dy) =>
      this._rotateAround(
        cx + (dx + yaw * 0.14 * (1 - Math.abs(dx))) * scale,
        cy + (dy + pitch * 0.12) * scale,
        cx,
        cy,
        cosR,
        sinR
      );

    // Sleek sculpted head / visor oval (20 points)
    const ovalOffsets = [
      [0, -0.31],
      [0.095, -0.295],
      [0.165, -0.235],
      [0.202, -0.14],
      [0.212, -0.03],
      [0.198, 0.085],
      [0.158, 0.185],
      [0.092, 0.258],
      [0.038, 0.292],
      [0, 0.302],
      [-0.038, 0.292],
      [-0.092, 0.258],
      [-0.158, 0.185],
      [-0.198, 0.085],
      [-0.212, -0.03],
      [-0.202, -0.14],
      [-0.165, -0.235],
      [-0.095, -0.295],
    ];
    const oval = ovalOffsets.map(([dx, dy]) => pt(dx, dy));

    // Futuristic feline sentinel ears integrated into the upper tactical crest
    const catEars = {
      left: [pt(-0.185, -0.19), pt(-0.205, -0.405), pt(-0.072, -0.285)],
      leftInner: [pt(-0.165, -0.215), pt(-0.182, -0.35), pt(-0.098, -0.275)],
      right: [pt(0.072, -0.285), pt(0.205, -0.405), pt(0.185, -0.19)],
      rightInner: [pt(0.098, -0.275), pt(0.182, -0.35), pt(0.165, -0.215)],
    };

    const jawline = [
      pt(-0.208, -0.01),
      pt(-0.194, 0.095),
      pt(-0.154, 0.19),
      pt(-0.088, 0.26),
      pt(0, 0.302),
      pt(0.088, 0.26),
      pt(0.154, 0.19),
      pt(0.194, 0.095),
      pt(0.208, -0.01),
    ];

    const leftBrow = [
      pt(-0.148, -0.118),
      pt(-0.112, -0.136),
      pt(-0.068, -0.134),
      pt(-0.036, -0.118),
    ];
    const rightBrow = [
      pt(0.036, -0.118),
      pt(0.068, -0.134),
      pt(0.112, -0.136),
      pt(0.148, -0.118),
    ];

    const eyeY = cy + (-0.055 + pitch * 0.12) * scale;
    const leftEyeCenterX = cx + (-0.092 + yaw * 0.12) * scale;
    const rightEyeCenterX = cx + (0.092 + yaw * 0.12) * scale;
    const eyeRx = 0.056 * scale;
    const eyeRy = 0.031 * scale;

    const leftOpenness = 1 - clamp01((leftBlink - 0.04) / 0.88);
    const rightOpenness = 1 - clamp01((rightBlink - 0.04) / 0.88);

    const leftEye = this._buildEyeContour(
      leftEyeCenterX,
      eyeY,
      eyeRx,
      eyeRy,
      leftOpenness,
      cosR,
      sinR,
      cx,
      cy
    );
    const rightEye = this._buildEyeContour(
      rightEyeCenterX,
      eyeY,
      eyeRx,
      eyeRy,
      rightOpenness,
      cosR,
      sinR,
      cx,
      cy
    );

    const gazeX = Math.sin(tSec * 0.9) * 0.008 * scale;
    const gazeY = Math.cos(tSec * 0.6) * 0.004 * scale;
    const leftIrisPos = this._rotateAround(
      leftEyeCenterX + gazeX,
      eyeY + gazeY,
      cx,
      cy,
      cosR,
      sinR
    );
    const rightIrisPos = this._rotateAround(
      rightEyeCenterX + gazeX,
      eyeY + gazeY,
      cx,
      cy,
      cosR,
      sinR
    );

    const noseBridge = [
      pt(0, -0.105),
      pt(0, -0.045),
      pt(0, 0.02),
      pt(0, 0.072),
    ];
    const noseDiamond = [
      pt(0, 0.052),
      pt(0.028, 0.078),
      pt(0, 0.098),
      pt(-0.028, 0.078),
    ];

    const mouth = [
      pt(-0.072, 0.165),
      pt(-0.034, 0.175),
      pt(0, 0.163),
      pt(0.034, 0.175),
      pt(0.072, 0.165),
    ];

    const cheekMesh = [
      [pt(-0.198, -0.03), pt(-0.145, 0.04), pt(-0.028, 0.078)],
      [pt(0.198, -0.03), pt(0.145, 0.04), pt(0.028, 0.078)],
      [pt(-0.145, 0.04), pt(-0.092, 0.258)],
      [pt(0.145, 0.04), pt(0.092, 0.258)],
      [pt(-0.095, -0.295), pt(0, -0.105), pt(0.095, -0.295)],
      [pt(-0.165, -0.235), pt(-0.148, -0.118)],
      [pt(0.165, -0.235), pt(0.148, -0.118)],
    ];

    const whiskers = [
      [pt(-0.155, 0.058), pt(-0.245, 0.042)],
      [pt(-0.152, 0.092), pt(-0.242, 0.098)],
      [pt(0.155, 0.058), pt(0.245, 0.042)],
      [pt(0.152, 0.092), pt(0.242, 0.098)],
    ];

    const allBoundPoints = [...oval, ...catEars.left, ...catEars.right];
    let minX = 1;
    let maxX = 0;
    let minY = 1;
    let maxY = 0;
    for (const p of allBoundPoints) {
      if (p.x < minX) minX = p.x;
      if (p.x > maxX) maxX = p.x;
      if (p.y < minY) minY = p.y;
      if (p.y > maxY) maxY = p.y;
    }

    const landmarks = [
      ...oval,
      ...leftBrow,
      ...rightBrow,
      ...noseBridge,
      ...noseDiamond,
      ...mouth,
      leftIrisPos,
      rightIrisPos,
    ];

    return {
      facePresent: true,
      timestampMs: tMs,
      leftBlink,
      rightBlink,
      earLeft,
      earRight,
      earAvg,
      blinking,
      pose: {
        offsetX: swayX,
        offsetY: swayY,
        yaw,
        pitch,
        roll,
        breath,
      },
      geometry: {
        center: { x: cx, y: cy },
        bounds: {
          minX,
          maxX,
          minY,
          maxY,
          width: maxX - minX,
          height: maxY - minY,
        },
        oval,
        catEars,
        jawline,
        leftBrow,
        rightBrow,
        leftEye,
        rightEye,
        leftIris: { ...leftIrisPos, radius: 0.017 * scale, openness: leftOpenness },
        rightIris: { ...rightIrisPos, radius: 0.017 * scale, openness: rightOpenness },
        noseBridge,
        noseDiamond,
        mouth,
        cheekMesh,
        whiskers,
        landmarks,
      },
    };
  }

  // Convenience alias
  update(nowMs = Date.now()) {
    return this.sample(nowMs);
  }
}
