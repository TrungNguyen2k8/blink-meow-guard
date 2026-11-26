import { describe, it } from 'node:test';
import assert from 'node:assert/strict';

import { DEFAULT_CONFIG } from '../src/contracts.mjs';
import {
  computeEAR,
  BlinkDetector,
  DemoFaceSimulator,
  LEFT_EYE_EAR_INDICES,
  RIGHT_EYE_EAR_INDICES,
} from '../src/blinkLogic.mjs';
import { FaceTracker } from '../src/faceTracker.mjs';

/**
 * Helper to construct a 478-point MediaPipe landmark array with exact eye geometry.
 * Horizontal eye width is `width`; vertical distance between upper/lower pairs is `leftHeight`/`rightHeight`.
 */
function makeMockLandmarks({ leftHeight = 0.032, rightHeight = 0.032, width = 0.1 } = {}) {
  const landmarks = Array.from({ length: 478 }, () => ({ x: 0.5, y: 0.5, z: 0 }));

  const placeEye = (indices, cx, cy, w, h) => {
    const [p1, p2, p3, p4, p5, p6] = indices;
    const halfW = w / 2;
    const halfH = h / 2;
    landmarks[p1] = { x: cx - halfW, y: cy, z: 0 };
    landmarks[p4] = { x: cx + halfW, y: cy, z: 0 };
    landmarks[p2] = { x: cx - halfW * 0.35, y: cy - halfH, z: 0 };
    landmarks[p6] = { x: cx - halfW * 0.35, y: cy + halfH, z: 0 };
    landmarks[p3] = { x: cx + halfW * 0.35, y: cy - halfH, z: 0 };
    landmarks[p5] = { x: cx + halfW * 0.35, y: cy + halfH, z: 0 };
  };

  placeEye(LEFT_EYE_EAR_INDICES, 0.38, 0.45, width, leftHeight);
  placeEye(RIGHT_EYE_EAR_INDICES, 0.62, 0.45, width, rightHeight);
  return landmarks;
}

describe('computeEAR', () => {
  it('returns zeroed fallback safely for missing, empty, or malformed landmarks', () => {
    for (const input of [null, undefined, [], new Array(10).fill({ x: 0, y: 0 })]) {
      const res = computeEAR(input);
      assert.deepEqual(res, {
        earLeft: 0,
        earRight: 0,
        earAvg: 0,
        blinkScoreLeft: 0,
        blinkScoreRight: 0,
      });
    }

    // Zero-width degenerate eyes should not produce NaN or Infinity
    const degenerate = makeMockLandmarks({ leftHeight: 0.02, rightHeight: 0.02, width: 0 });
    const res = computeEAR(degenerate);
    assert.equal(Number.isFinite(res.earAvg), true);
    assert.equal(res.earAvg, 0);
  });

  it('computes accurate EAR and low blink scores for wide-open eyes', () => {
    const landmarks = makeMockLandmarks({ leftHeight: 0.032, rightHeight: 0.032, width: 0.1 });
    const res = computeEAR(landmarks);

    assert.ok(Math.abs(res.earLeft - 0.32) < 1e-6);
    assert.ok(Math.abs(res.earRight - 0.32) < 1e-6);
    assert.ok(Math.abs(res.earAvg - 0.32) < 1e-6);
    assert.equal(res.blinkScoreLeft, 0);
    assert.equal(res.blinkScoreRight, 0);
  });

  it('computes accurate EAR and high blink scores for closed eyes', () => {
    const landmarks = makeMockLandmarks({ leftHeight: 0.01, rightHeight: 0.01, width: 0.1 });
    const res = computeEAR(landmarks);

    assert.ok(Math.abs(res.earLeft - 0.1) < 1e-6);
    assert.ok(Math.abs(res.earRight - 0.1) < 1e-6);
    assert.equal(res.blinkScoreLeft, 1);
    assert.equal(res.blinkScoreRight, 1);
  });

  it('maps EAR thresholds consistently with DEFAULT_CONFIG hysteresis', () => {
    const openThreshLm = makeMockLandmarks({
      leftHeight: DEFAULT_CONFIG.earOpenThreshold * 0.1,
      rightHeight: DEFAULT_CONFIG.earOpenThreshold * 0.1,
      width: 0.1,
    });
    const openRes = computeEAR(openThreshLm);
    assert.ok(openRes.blinkScoreLeft <= DEFAULT_CONFIG.blinkOpenThreshold);

    const closeThreshLm = makeMockLandmarks({
      leftHeight: DEFAULT_CONFIG.earCloseThreshold * 0.1,
      rightHeight: DEFAULT_CONFIG.earCloseThreshold * 0.1,
      width: 0.1,
    });
    const closeRes = computeEAR(closeThreshLm);
    assert.ok(closeRes.blinkScoreLeft >= DEFAULT_CONFIG.blinkCloseThreshold);
  });

  it('handles asymmetric left/right eyes accurately', () => {
    const landmarks = makeMockLandmarks({ leftHeight: 0.03, rightHeight: 0.014, width: 0.1 });
    const res = computeEAR(landmarks);
    assert.ok(Math.abs(res.earLeft - 0.3) < 1e-6);
    assert.ok(Math.abs(res.earRight - 0.14) < 1e-6);
    assert.ok(Math.abs(res.earAvg - 0.22) < 1e-6);
    assert.ok(res.blinkScoreRight > res.blinkScoreLeft);
  });
});

describe('BlinkDetector', () => {
  it('uses DEFAULT_CONFIG defaults and supports getState, setConfig, and reset', () => {
    const detector = new BlinkDetector();
    const initial = detector.getState();

    assert.equal(initial.eyeState, 'OPEN');
    assert.equal(initial.config.blinkCloseThreshold, DEFAULT_CONFIG.blinkCloseThreshold);
    assert.equal(initial.config.blinkOpenThreshold, DEFAULT_CONFIG.blinkOpenThreshold);
    assert.equal(initial.config.blinkMinDurationMs, DEFAULT_CONFIG.blinkMinDurationMs);
    assert.equal(initial.config.blinkMaxSingleHoldMs, DEFAULT_CONFIG.blinkMaxSingleHoldMs);
    assert.equal(initial.config.blinkRefractoryMs, DEFAULT_CONFIG.blinkRefractoryMs);

    detector.setConfig({ blinkCloseThreshold: 0.55, blinkRefractoryMs: 300 });
    assert.equal(detector.getState().config.blinkCloseThreshold, 0.55);
    assert.equal(detector.getState().config.blinkRefractoryMs, 300);

    detector.update({ leftBlink: 0.9, rightBlink: 0.9, timestampMs: 100 });
    detector.reset();
    const afterReset = detector.getState();
    assert.equal(afterReset.eyeState, 'OPEN');
    assert.equal(afterReset.combinedScore, 0);
    assert.equal(afterReset.blinkCount, 0);
  });

  it('fires cleanly ONCE for a normal blink and returns full blinkEvent shape', () => {
    const detector = new BlinkDetector();
    const events = [];

    // Open -> close -> hold 120ms -> reopen
    const timeline = [
      [0, 0.05],
      [20, 0.06],
      [40, 0.4],
      [60, 0.82],
      [80, 0.92],
      [100, 0.9],
      [120, 0.85],
      [140, 0.65],
      [160, 0.3],
      [180, 0.1],
      [200, 0.05],
      [220, 0.05],
    ];

    let sawClosed = false;
    for (const [ts, val] of timeline) {
      const out = detector.update({ leftBlink: val, rightBlink: val, timestampMs: ts });
      if (out.eyeState === 'CLOSED') sawClosed = true;
      if (out.blinkDetected) {
        events.push(out.blinkEvent);
      }
    }

    assert.equal(sawClosed, true);
    assert.equal(events.length, 1);
    assert.equal(detector.getState().eyeState, 'OPEN');

    const ev = events[0];
    assert.equal(typeof ev.timestampMs, 'number');
    assert.ok(ev.peakScore >= DEFAULT_CONFIG.blinkCloseThreshold);
    assert.ok(ev.durationMs >= DEFAULT_CONFIG.blinkMinDurationMs);
    assert.ok(ev.leftScore >= DEFAULT_CONFIG.blinkCloseThreshold);
    assert.ok(ev.rightScore >= DEFAULT_CONFIG.blinkCloseThreshold);
  });

  it('emits cleanly once on eye reopen after a quick valid blink', () => {
    const detector = new BlinkDetector({
      blinkMinDurationMs: 40,
      smoothingAlpha: 1, // direct response to test exact timing boundary
    });
    const events = [];

    // Open at t=0, closes at t=100, still closed at t=125 (25ms < 40ms), reopens at t=145 (45ms >= 40ms)
    const frames = [
      [0, 0.05],
      [100, 0.85],
      [125, 0.88],
      [145, 0.1],
      [170, 0.05],
    ];

    for (const [ts, val] of frames) {
      const res = detector.update({ leftBlink: val, rightBlink: val, timestampMs: ts });
      if (res.blinkDetected) events.push(res.blinkEvent);
    }

    assert.equal(events.length, 1);
    assert.equal(events[0].timestampMs, 145);
    assert.equal(events[0].durationMs, 45);
    assert.equal(detector.getState().eyeState, 'OPEN');
  });

  it('ignores sub-threshold jitter, single-frame micro-spikes, and single-eye noise', () => {
    const detector = new BlinkDetector();
    let detections = 0;

    // 1. Sub-threshold oscillation / squint jitter
    for (let t = 0; t <= 500; t += 20) {
      const val = 0.15 + (t % 40 === 0 ? 0.2 : 0.05); // peaks at 0.35 < 0.46
      const res = detector.update({ leftBlink: val, rightBlink: val, timestampMs: t });
      if (res.blinkDetected) detections += 1;
    }

    // 2. Ultra-brief single-frame spike (< blinkMinDurationMs = 40ms)
    const spikeFrames = [
      [600, 0.05],
      [616, 0.95],
      [632, 0.05],
      [648, 0.05],
      [664, 0.05],
    ];
    for (const [ts, val] of spikeFrames) {
      const res = detector.update({ leftBlink: val, rightBlink: val, timestampMs: ts });
      if (res.blinkDetected) detections += 1;
    }

    // 3. Single-eye artifact / wink (left 0.85, right 0.04 -> combined ~ 0.34 < 0.46)
    for (let t = 700; t <= 1000; t += 20) {
      const res = detector.update({ leftBlink: 0.85, rightBlink: 0.04, timestampMs: t });
      if (res.blinkDetected) detections += 1;
    }

    assert.equal(detections, 0);
  });

  it('triggers ONCE immediately on sustained closure and does NOT spam while eyes stay shut', () => {
    const detector = new BlinkDetector();
    const events = [];

    // Open baseline
    detector.update({ leftBlink: 0.05, rightBlink: 0.05, timestampMs: 0 });

    // Eyes shut continuously for 3000ms (user trying to cheat by keeping eyes closed)
    for (let t = 20; t <= 3000; t += 20) {
      const res = detector.update({ leftBlink: 0.92, rightBlink: 0.91, timestampMs: t });
      if (res.blinkDetected) {
        events.push(res.blinkEvent);
      }
    }

    // Must trigger promptly upon confirmed closure (well before eyes ever reopen)
    assert.equal(events.length, 1);
    assert.ok(events[0].timestampMs <= 140, `Expected prompt trigger, got ${events[0].timestampMs}ms`);
    assert.equal(detector.getState().eyeState, 'CLOSED');
    assert.equal(detector.getState().exceededMaxHold, true);

    // Reopening after 3 seconds must NOT fire a second blink event
    for (let t = 3020; t <= 3200; t += 20) {
      const res = detector.update({ leftBlink: 0.04, rightBlink: 0.04, timestampMs: t });
      if (res.blinkDetected) events.push(res.blinkEvent);
    }

    assert.equal(events.length, 1);
    assert.equal(detector.getState().eyeState, 'OPEN');
  });

  it('enforces blinkRefractoryMs to block rapid double-triggers while allowing later blinks', () => {
    const detector = new BlinkDetector({
      blinkRefractoryMs: 260,
      blinkMinDurationMs: 40,
      smoothingAlpha: 1,
    });
    const events = [];

    // Blink 1: closes at 100, confirmed at 140, reopens at 160
    const seq1 = [
      [0, 0.05],
      [100, 0.88],
      [140, 0.9],
      [160, 0.05],
      // Noisy bounce within refractory (< 140 + 260 = 400ms): 220..280
      [220, 0.85],
      [270, 0.85],
      [290, 0.05],
      // Genuine Blink 2 after refractory (>= 400ms): closes at 420, confirmed at 460
      [420, 0.88],
      [460, 0.9],
      [500, 0.05],
    ];

    for (const [ts, val] of seq1) {
      const res = detector.update({ leftBlink: val, rightBlink: val, timestampMs: ts });
      if (res.blinkDetected) events.push(res.blinkEvent);
    }

    assert.equal(events.length, 2);
    assert.equal(events[0].timestampMs, 140);
    assert.equal(events[1].timestampMs, 460);
    assert.ok(events[1].timestampMs - events[0].timestampMs >= 260);
  });

  it('pauses detection cleanly when facePresent is false and prevents phantom triggers', () => {
    const detector = new BlinkDetector({ smoothingAlpha: 1 });
    let detections = 0;

    // Start closing eyes
    let res = detector.update({ leftBlink: 0.05, rightBlink: 0.05, timestampMs: 0, facePresent: true });
    assert.equal(res.blinkDetected, false);
    res = detector.update({ leftBlink: 0.85, rightBlink: 0.85, timestampMs: 20, facePresent: true });
    assert.equal(res.eyeState, 'CLOSED');

    // Face lost before blinkMinDurationMs (40ms) completes
    res = detector.update({ leftBlink: 0.95, rightBlink: 0.95, timestampMs: 60, facePresent: false });
    assert.equal(res.blinkDetected, false);
    assert.equal(res.eyeState, 'OPEN');
    assert.equal(res.combinedScore, 0);

    // Continued absent frames should never fire
    for (let t = 80; t <= 300; t += 20) {
      res = detector.update({ leftBlink: 0.95, rightBlink: 0.95, timestampMs: t, facePresent: false });
      if (res.blinkDetected) detections += 1;
    }

    // Face returns open -> still no phantom blink
    res = detector.update({ leftBlink: 0.06, rightBlink: 0.06, timestampMs: 320, facePresent: true });
    if (res.blinkDetected) detections += 1;

    assert.equal(detections, 0);
    assert.equal(detector.getState().facePresent, true);
  });
});

describe('DemoFaceSimulator', () => {
  it('generates smooth animated face telemetry and realistic 180ms blink curve peaking near 0.92', () => {
    const sim = new DemoFaceSimulator();

    // Resting open state
    const openA = sim.sample(1000);
    const openB = sim.sample(1500);
    assert.equal(openA.facePresent, true);
    assert.equal(openA.blinking, false);
    assert.ok(openA.leftBlink >= 0.03 && openA.leftBlink <= 0.08);
    assert.ok(openA.rightBlink >= 0.03 && openA.rightBlink <= 0.08);
    assert.ok(openA.geometry.oval.length >= 12);
    assert.ok(openA.geometry.leftEye.length >= 12);
    assert.ok(openA.geometry.rightEye.length >= 12);
    assert.ok(openA.geometry.catEars.left.length === 3);

    // Gentle head sway / breathing moves synthetic center smoothly over time
    assert.notEqual(openA.geometry.center.x, openB.geometry.center.x);

    // Trigger blink at t = 2000ms and sample curve across 0..220ms
    sim.triggerBlink(2000);

    let peakLeft = 0;
    let peakRight = 0;
    let peakSample = null;
    for (let dt = 0; dt <= 220; dt += 4) {
      const s = sim.sample(2000 + dt);
      if (s.leftBlink > peakLeft) {
        peakLeft = s.leftBlink;
        peakSample = s;
      }
      if (s.rightBlink > peakRight) {
        peakRight = s.rightBlink;
      }
    }

    assert.ok(peakLeft >= 0.91 && peakLeft <= 0.93, `Expected left peak ~0.92, got ${peakLeft}`);
    assert.ok(peakRight >= 0.91 && peakRight <= 0.93, `Expected right peak ~0.92, got ${peakRight}`);

    // Eye polygon compresses vertically when blinking closed vs open
    const eyeHeight = (pts) => {
      const ys = pts.map((p) => p.y);
      return Math.max(...ys) - Math.min(...ys);
    };
    assert.ok(eyeHeight(peakSample.geometry.leftEye) < eyeHeight(openA.geometry.leftEye) * 0.35);

    // Returns smoothly to ~0.05 baseline after 180ms
    const after = sim.sample(2200);
    assert.equal(after.blinking, false);
    assert.ok(after.leftBlink >= 0.03 && after.leftBlink <= 0.08);
    assert.ok(after.rightBlink >= 0.03 && after.rightBlink <= 0.08);
  });

  it('integrates end-to-end with BlinkDetector at 60fps with zero false positives and exact 1-to-1 blink triggers', () => {
    const sim = new DemoFaceSimulator();
    const detector = new BlinkDetector();
    const blinks = [];

    const stepMs = 16.67;
    // 2 seconds of idle breathing/sway: zero false blinks
    for (let t = 0; t < 2000; t += stepMs) {
      const frame = sim.sample(t);
      const res = detector.update({
        leftBlink: frame.leftBlink,
        rightBlink: frame.rightBlink,
        timestampMs: t,
        facePresent: frame.facePresent,
      });
      if (res.blinkDetected) blinks.push(res.blinkEvent);
    }
    assert.equal(blinks.length, 0);

    // Trigger Blink #1 at t=2000ms
    sim.triggerBlink(2000);
    for (let t = 2000; t < 2500; t += stepMs) {
      const frame = sim.sample(t);
      const res = detector.update({
        leftBlink: frame.leftBlink,
        rightBlink: frame.rightBlink,
        timestampMs: t,
        facePresent: frame.facePresent,
      });
      if (res.blinkDetected) blinks.push(res.blinkEvent);
    }
    assert.equal(blinks.length, 1);

    // Trigger Blink #2 at t=2600ms (outside refractory)
    sim.triggerBlink(2600);
    for (let t = 2600; t < 3100; t += stepMs) {
      const frame = sim.sample(t);
      const res = detector.update({
        leftBlink: frame.leftBlink,
        rightBlink: frame.rightBlink,
        timestampMs: t,
        facePresent: frame.facePresent,
      });
      if (res.blinkDetected) blinks.push(res.blinkEvent);
    }
    assert.equal(blinks.length, 2);
  });
});

describe('FaceTracker (headless demo lifecycle)', () => {
  it('starts cleanly in demo mode, emits simulated blink, updates alert level/config, and stops cleanly', async () => {
    const frames = [];
    const blinks = [];
    const statuses = [];

    const tracker = new FaceTracker({
      onFrame: (f) => frames.push(f),
      onBlink: (b) => blinks.push(b),
      onStatus: (s) => statuses.push(s),
    });

    const startRes = await tracker.start({ mode: 'demo' });
    assert.deepEqual(startRes, { ok: true, mode: 'demo', trackingSource: 'demo' });
    assert.equal(tracker.getStatus().running, true);
    assert.equal(tracker.getStatus().mode, 'demo');
    assert.equal(tracker.getStatus().trackingSource, 'demo');
    assert.equal(tracker.getStatus().modelReady, true);

    tracker.setAlertLevel('warning');
    tracker.setAlertLevel('alarm');
    tracker.setConfig({ blinkCloseThreshold: 0.44 });
    tracker.triggerSimulatedBlink();

    await new Promise((r) => setTimeout(r, 220));
    tracker.stop();

    assert.equal(tracker.getStatus().running, false);
    assert.ok(frames.length >= 3, `Expected demo frames, got ${frames.length}`);
    assert.equal(blinks.length, 1, `Expected 1 blink from simulated demo blink, got ${blinks.length}`);
    assert.ok(statuses.some((s) => s.state === 'running'));
    assert.ok(statuses.some((s) => s.state === 'stopped'));
  });

  it('handles unavailable webcam gracefully without throwing, supports manual test blink and setMode', async () => {
    const blinks = [];
    const statuses = [];
    const tracker = new FaceTracker({
      onBlink: (b) => blinks.push(b),
      onStatus: (s) => statuses.push(s),
    });

    const webcamRes = await tracker.start({ mode: 'webcam' });
    assert.equal(webcamRes.ok, false);
    assert.equal(webcamRes.mode, 'webcam');
    assert.equal(webcamRes.trackingSource, 'mediapipe');
    assert.equal(typeof webcamRes.error, 'string');
    assert.ok(webcamRes.error.length > 0);
    assert.ok(statuses.some((s) => s.state === 'error'));

    // Manual simulated blink works even outside demo mode
    const simRes = tracker.triggerSimulatedBlink();
    assert.equal(simRes.ok, true);
    assert.equal(blinks.length, 1);
    assert.equal(blinks[0].simulated, true);

    // Switching to demo via setMode succeeds cleanly
    const demoRes = await tracker.setMode('demo');
    assert.deepEqual(demoRes, { ok: true, mode: 'demo', trackingSource: 'demo' });
    assert.equal(tracker.getStatus().running, true);
    tracker.stop();
    assert.equal(tracker.getStatus().running, false);
  });
});
