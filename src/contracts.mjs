/**
 * Shared constants, default configuration, and cross-module contracts
 * for Blink-to-Meow Face Guard.
 */

export const GUARD_STATES = Object.freeze({
  IDLE: 'IDLE',
  MONITORING: 'MONITORING',
  AWAITING_MEOW: 'AWAITING_MEOW',
  ALARM: 'ALARM',
});

export const MEOW_SENSITIVITY_MODES = Object.freeze({
  SMART: 'smart',
  STRICT: 'strict',
  FORGIVING: 'forgiving',
});

export const DEFAULT_CONFIG = Object.freeze({
  // Core rule: every blink must be replied with a meow within 2 seconds
  deadlineMs: 2000,

  // Blink detection hysteresis thresholds (0..1 blendshape / normalized closure)
  blinkCloseThreshold: 0.46,
  blinkOpenThreshold: 0.26,
  blinkMinDurationMs: 40,
  blinkMaxSingleHoldMs: 1800,
  blinkRefractoryMs: 260,
  earCloseThreshold: 0.21,
  earOpenThreshold: 0.26,

  // Meow detection
  meowSensitivity: MEOW_SENSITIVITY_MODES.SMART,
  enableSpeechBoost: true,

  // Siren & alarm safety
  sirenVolume: 0.72,
  alarmGraceMs: 900,
  cueGateMs: 160,
});

export const MEDIAPIPE_ASSETS = Object.freeze({
  localBundleUrl: '/vendor/mediapipe/vision_bundle.mjs',
  localWasmDir: '/vendor/mediapipe/wasm',
  localModelUrl: '/models/face_landmarker.task',
  cdnBundleUrl: 'https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.18/vision_bundle.mjs',
  cdnWasmDir: 'https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.18/wasm',
  cdnModelUrl: 'https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task',
});
