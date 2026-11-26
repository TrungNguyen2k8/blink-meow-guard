import { GUARD_STATES, DEFAULT_CONFIG, MEOW_SENSITIVITY_MODES } from './contracts.mjs';
import { BlinkMeowGuard } from './guardState.mjs';
import { FaceTracker } from './faceTracker.mjs';
import { AudioEngine } from './audioEngine.mjs';

const RING_RADIUS = 54;
const RING_CIRCUMFERENCE = 2 * Math.PI * RING_RADIUS;

const dom = {
  body: document.body,
  statusPill: document.getElementById('status-pill'),
  statusPillText: document.getElementById('status-pill-text'),

  btnArm: document.getElementById('btn-arm'),
  btnArmLabel: document.getElementById('btn-arm-label'),
  btnDemo: document.getElementById('btn-demo'),
  btnDemoLabel: document.getElementById('btn-demo-label'),
  btnMute: document.getElementById('btn-mute'),
  btnMuteIcon: document.getElementById('btn-mute-icon'),
  btnMuteLabel: document.getElementById('btn-mute-label'),

  videoEl: document.getElementById('camera-video'),
  trackingCanvas: document.getElementById('tracking-canvas'),
  monitorFrame: document.getElementById('monitor-frame'),

  trackingSourceDot: document.getElementById('tracking-source-dot'),
  trackingSourceText: document.getElementById('tracking-source-text'),
  trackingFpsText: document.getElementById('tracking-fps-text'),
  graceChip: document.getElementById('grace-chip'),
  faceLockChip: document.getElementById('face-lock-chip'),
  faceLockText: document.getElementById('face-lock-text'),

  noticeBanner: document.getElementById('notice-banner'),
  noticeText: document.getElementById('notice-text'),
  btnNoticeDemo: document.getElementById('btn-notice-demo'),
  btnNoticeClose: document.getElementById('btn-notice-close'),

  meowToast: document.getElementById('meow-toast'),
  meowToastText: document.getElementById('meow-toast-text'),

  idleDeadlineLabel: document.getElementById('idle-deadline-label'),
  btnIdleArm: document.getElementById('btn-idle-arm'),
  btnIdleDemo: document.getElementById('btn-idle-demo'),

  leftEyeVal: document.getElementById('left-eye-val'),
  leftEyeBar: document.getElementById('left-eye-bar'),
  leftEyeTick: document.getElementById('left-eye-tick'),
  rightEyeVal: document.getElementById('right-eye-val'),
  rightEyeBar: document.getElementById('right-eye-bar'),
  rightEyeTick: document.getElementById('right-eye-tick'),
  eyeStateBadge: document.getElementById('eye-state-badge'),

  simModeHint: document.getElementById('sim-mode-hint'),
  btnSimBlink: document.getElementById('btn-sim-blink'),
  btnSimMeow: document.getElementById('btn-sim-meow'),
  btnTestAlarm: document.getElementById('btn-test-alarm'),

  reactorTitleSec: document.getElementById('reactor-title-sec'),
  pendingPill: document.getElementById('pending-pill'),
  pendingPillText: document.getElementById('pending-pill-text'),
  countdownArc: document.getElementById('countdown-arc'),
  countdownTime: document.getElementById('countdown-time'),
  countdownUnit: document.getElementById('countdown-unit'),
  reactorHeadline: document.getElementById('reactor-headline'),
  reactorSub: document.getElementById('reactor-sub'),
  debtPills: document.getElementById('debt-pills'),

  micBadge: document.getElementById('mic-badge'),
  speechBadge: document.getElementById('speech-badge'),
  audioCanvas: document.getElementById('audio-canvas'),
  pitchReadout: document.getElementById('pitch-readout'),
  voicedReadout: document.getElementById('voiced-readout'),
  meowConfVal: document.getElementById('meow-conf-val'),
  meowConfBar: document.getElementById('meow-conf-bar'),
  transcriptChip: document.getElementById('transcript-chip'),
  transcriptText: document.getElementById('transcript-text'),
  sensitivityGroup: document.getElementById('sensitivity-group'),

  avgReactionBadge: document.getElementById('avg-reaction-badge'),
  statStreak: document.getElementById('stat-streak'),
  statBlinks: document.getElementById('stat-blinks'),
  statBest: document.getElementById('stat-best'),
  statViolations: document.getElementById('stat-violations'),
  eventLog: document.getElementById('event-log'),

  sliderBlinkThr: document.getElementById('slider-blink-thr'),
  valBlinkThr: document.getElementById('val-blink-thr'),
  sliderDeadline: document.getElementById('slider-deadline'),
  valDeadline: document.getElementById('val-deadline'),
  sliderSirenVol: document.getElementById('slider-siren-vol'),
  valSirenVol: document.getElementById('val-siren-vol'),

  alarmOverlay: document.getElementById('alarm-overlay'),
  alarmSirenBadge: document.getElementById('alarm-siren-badge'),
  alarmSirenText: document.getElementById('alarm-siren-text'),
  alarmSubline: document.getElementById('alarm-subline'),
  alarmOverdue: document.getElementById('alarm-overdue'),
  btnAckAlarm: document.getElementById('btn-ack-alarm'),
  btnAlarmMute: document.getElementById('btn-alarm-mute'),
  btnAlarmMuteLabel: document.getElementById('btn-alarm-mute-label'),
};

const appState = {
  activeMode: null, // null | 'webcam' | 'demo'
  muted: false,
  sensitivity: DEFAULT_CONFIG.meowSensitivity,
  blinkCloseThreshold: DEFAULT_CONFIG.blinkCloseThreshold,
  sirenVolume: DEFAULT_CONFIG.sirenVolume,
  lastGuardState: GUARD_STATES.IDLE,
  lastRenderedEventKey: '',
  lastAlertLevel: 'normal',

  // Suppression windows so manual simulated triggers animate without double-counting
  suppressTrackerBlinkUntil: 0,
  suppressSimMeowUntil: 0,
  simMeowPulseUntil: 0,
  meowToastTimer: null,
  meowFlashTimer: null,
  transcriptResetTimer: null,

  // Latest audio telemetry snapshot for 60fps scope rendering
  audioTelemetry: {
    rms: 0,
    confidence: 0,
    pitchHz: 0,
    voiced: false,
    waveform: null,
    spectrum: null,
    micActive: false,
    speechActive: false,
    sirenActive: false,
    muted: false,
    gated: false,
    reason: 'idle',
  },
};

const guard = new BlinkMeowGuard({
  deadlineMs: DEFAULT_CONFIG.deadlineMs,
  alarmGraceMs: DEFAULT_CONFIG.alarmGraceMs,
});

const faceTracker = new FaceTracker({
  videoEl: dom.videoEl,
  canvasEl: dom.trackingCanvas,
  config: {
    blinkCloseThreshold: appState.blinkCloseThreshold,
  },
  onFrame: handleFaceFrame,
  onBlink: handleTrackerBlink,
  onStatus: handleFaceStatus,
});

const audioEngine = new AudioEngine({
  config: {
    meowSensitivity: appState.sensitivity,
    sirenVolume: appState.sirenVolume,
    enableSpeechBoost: DEFAULT_CONFIG.enableSpeechBoost,
  },
  onTelemetry: handleAudioTelemetry,
  onMeow: handleAudioMeow,
  onTranscript: handleTranscript,
  onStatus: handleAudioStatus,
});

// ======================== HELPERS ========================
function clamp(val, min, max) {
  return Math.min(max, Math.max(min, val));
}

function formatClock(timestampMs) {
  const d = new Date(timestampMs);
  const hh = String(d.getHours()).padStart(2, '0');
  const mm = String(d.getMinutes()).padStart(2, '0');
  const ss = String(d.getSeconds()).padStart(2, '0');
  return `${hh}:${mm}:${ss}`;
}

function showNotice(message, showDemoCta = true) {
  dom.noticeText.textContent = message;
  dom.btnNoticeDemo.classList.toggle('hidden', !showDemoCta);
  dom.noticeBanner.classList.remove('hidden');
}

function hideNotice() {
  dom.noticeBanner.classList.add('hidden');
}

function showMeowAcceptedFeedback(reactionMs) {
  const secs = (reactionMs / 1000).toFixed(2);
  dom.meowToastText.textContent = `MEOW ACCEPTED • ${secs}s`;
  dom.meowToast.classList.add('visible');

  clearTimeout(appState.meowToastTimer);
  appState.meowToastTimer = setTimeout(() => {
    dom.meowToast.classList.remove('visible');
  }, 1500);

  dom.body.classList.add('meow-flash');
  clearTimeout(appState.meowFlashTimer);
  appState.meowFlashTimer = setTimeout(() => {
    dom.body.classList.remove('meow-flash');
  }, 420);
}

function syncAlertLevel(guardState) {
  const level =
    guardState === GUARD_STATES.ALARM
      ? 'alarm'
      : guardState === GUARD_STATES.AWAITING_MEOW
        ? 'warning'
        : 'normal';

  if (level !== appState.lastAlertLevel) {
    appState.lastAlertLevel = level;
    if (typeof faceTracker.setAlertLevel === 'function') {
      faceTracker.setAlertLevel(level);
    }
  }
}

function activateAlarmVisualsAndSiren() {
  dom.body.classList.add('alarm-active');
  dom.alarmOverlay.classList.add('visible');
  dom.alarmOverlay.setAttribute('aria-hidden', 'false');
  syncAlertLevel(GUARD_STATES.ALARM);
  audioEngine.startSiren();
  syncMuteControls();
}

function deactivateAlarmVisualsAndSiren() {
  dom.body.classList.remove('alarm-active');
  dom.alarmOverlay.classList.remove('visible');
  dom.alarmOverlay.setAttribute('aria-hidden', 'true');
  audioEngine.stopSiren();
  syncMuteControls();
}

function syncModeButtons() {
  const isWebcam = appState.activeMode === 'webcam';
  const isDemo = appState.activeMode === 'demo';

  dom.btnArm.classList.toggle('active-disarm', isWebcam);
  dom.btnArmLabel.textContent = isWebcam ? 'DISARM CAMERA' : 'ARM CAMERA & MIC';

  dom.btnDemo.classList.toggle('active', isDemo);
  dom.btnDemoLabel.textContent = isDemo ? 'STOP DEMO' : 'DEMO MODE';

  if (isDemo) {
    dom.simModeHint.textContent = 'Demo active — press [B] to blink, [Space] to meow';
  } else if (isWebcam) {
    dom.simModeHint.textContent = 'Live camera & mic armed — simulation buttons also available';
  } else {
    dom.simModeHint.textContent = 'Click any trigger to auto-start Demo Mode';
  }
}

function syncMuteControls() {
  const muted = appState.muted;
  dom.btnMute.classList.toggle('muted', muted);
  dom.btnMute.setAttribute('aria-pressed', String(muted));
  dom.btnMuteIcon.textContent = muted ? '🔇' : '🔊';
  dom.btnMuteLabel.textContent = muted ? 'SIREN MUTED' : 'MUTE SIREN';

  dom.btnAlarmMuteLabel.textContent = muted ? 'UNMUTE SIREN' : 'MUTE SIREN';
  dom.alarmSirenBadge.classList.toggle('muted', muted);
  dom.alarmSirenText.textContent = muted ? 'SIREN MUTED' : 'SIREN ACTIVE';
}

function syncDeadlineLabels(deadlineMs) {
  const sec2 = (deadlineMs / 1000).toFixed(2);
  const sec1 = (deadlineMs / 1000).toFixed(1);
  dom.reactorTitleSec.textContent = `${sec2}s`;
  dom.idleDeadlineLabel.textContent = `${sec2}s`;
  dom.valDeadline.textContent = `${sec1}s`;
  dom.alarmSubline.textContent = `UNANSWERED BLINK — ${sec2}s MEOW DEADLINE EXCEEDED`;
}

// ======================== TRACKER & AUDIO CALLBACKS ========================
function handleFaceFrame(frame = {}) {
  const left = clamp(
    Number(frame.leftScore ?? frame.leftBlink ?? frame.blinkScoreLeft ?? 0),
    0,
    1
  );
  const right = clamp(
    Number(frame.rightScore ?? frame.rightBlink ?? frame.blinkScoreRight ?? 0),
    0,
    1
  );
  const combined = clamp(
    Number(frame.combinedScore ?? (left + right) * 0.5),
    0,
    1
  );
  const eyeState =
    frame.eyeState || (combined >= appState.blinkCloseThreshold ? 'CLOSED' : 'OPEN');
  const facePresent = frame.facePresent !== false;

  const status = typeof faceTracker.getStatus === 'function' ? faceTracker.getStatus() : {};
  const fps = Math.round(Number(frame.fps ?? status.fps ?? 0));
  const source = frame.trackingSource || status.trackingSource || appState.activeMode;

  const leftPct = Math.round(left * 100);
  const rightPct = Math.round(right * 100);
  dom.leftEyeVal.textContent = `${leftPct}%`;
  dom.rightEyeVal.textContent = `${rightPct}%`;
  dom.leftEyeBar.style.width = `${leftPct}%`;
  dom.rightEyeBar.style.width = `${rightPct}%`;

  const thr = appState.blinkCloseThreshold;
  dom.leftEyeBar.classList.toggle('closing', left >= thr);
  dom.rightEyeBar.classList.toggle('closing', right >= thr);

  dom.eyeStateBadge.textContent = eyeState === 'CLOSED' ? 'BLINK / CLOSED' : 'EYES OPEN';
  dom.eyeStateBadge.classList.toggle('closed', eyeState === 'CLOSED');

  dom.trackingFpsText.textContent = `${fps} FPS`;
  if (source === 'mediapipe') {
    dom.trackingSourceText.textContent = 'MEDIAPIPE 478-PT';
    dom.trackingSourceDot.className = 'hud-dot live';
  } else if (source === 'demo') {
    dom.trackingSourceText.textContent = 'DEMO SIMULATOR';
    dom.trackingSourceDot.className = 'hud-dot demo';
  }

  dom.faceLockChip.classList.toggle('locked', facePresent);
  dom.faceLockText.textContent = facePresent ? 'FACE LOCKED' : 'NO FACE DETECTED';
}

function handleTrackerBlink(blinkEvent = {}) {
  const now = Date.now();
  if (now < appState.suppressTrackerBlinkUntil) {
    return;
  }
  acceptGuardBlink(now, {
    source: appState.activeMode === 'demo' ? 'demo_auto' : 'vision',
    peakScore: blinkEvent.peakScore,
    durationMs: blinkEvent.durationMs,
  });
}

function acceptGuardBlink(nowMs, meta = {}) {
  const res = guard.onBlink(nowMs, meta);
  if (res.accepted) {
    audioEngine.triggerBlinkCue();
    syncAlertLevel(res.state);
    renderGuardSnapshot(nowMs);
  }
  return res;
}

function handleFaceStatus(status = {}) {
  if (status.error) {
    const errMsg = typeof status.error === 'string' ? status.error : status.message || status.error.message;
    showNotice(`Camera/Vision: ${errMsg}`, appState.activeMode !== 'demo');
  } else if (status.state === 'starting' || status.stage === 'loading' || status.stage === 'initializing') {
    dom.trackingSourceText.textContent = (status.message || 'LOADING MEDIAPIPE...').toUpperCase();
  }
}

function handleAudioTelemetry(telemetry = {}) {
  appState.audioTelemetry = {
    ...appState.audioTelemetry,
    ...telemetry,
  };
}

function handleAudioMeow(meowEvent = {}) {
  const now = Date.now();
  if (meowEvent.source === 'simulated' && now < appState.suppressSimMeowUntil) {
    return;
  }
  processGuardMeow(now, meowEvent);
}

function processGuardMeow(nowMs, meowEvent = {}) {
  const res = guard.onMeow(nowMs, {
    source: meowEvent.source || 'acoustic',
    confidence: meowEvent.confidence ?? 0.9,
    transcript: meowEvent.transcript || '',
  });

  if (res.matchedBlink) {
    audioEngine.triggerMeowCue();
    showMeowAcceptedFeedback(res.reactionMs);
    syncAlertLevel(res.state);
    renderGuardSnapshot(nowMs);
  } else if (res.expired && res.state === GUARD_STATES.ALARM) {
    activateAlarmVisualsAndSiren();
    renderGuardSnapshot(nowMs);
  }

  return res;
}

function handleTranscript(info = {}) {
  const text = (info.text || '').trim();
  if (!text) return;

  dom.transcriptText.textContent = `"${text}"`;
  dom.transcriptChip.classList.toggle('matched', Boolean(info.matched));

  clearTimeout(appState.transcriptResetTimer);
  appState.transcriptResetTimer = setTimeout(() => {
    dom.transcriptChip.classList.remove('matched');
    if (appState.activeMode) {
      dom.transcriptText.textContent = 'Listening for "meow"...';
    }
  }, 2400);
}

function handleAudioStatus(status = {}) {
  const isCriticalMicError =
    status.stage === 'mic_error' ||
    status.stage === 'mic_unavailable' ||
    status.stage === 'audio_context_error';
  if (status.error && isCriticalMicError && appState.activeMode === 'webcam') {
    const msg = status.message || status.error?.message || String(status.error);
    showNotice(`Microphone: ${msg}`, false);
  }
}

// ======================== CORE ACTIONS ========================
async function startWebcamMode() {
  hideNotice();
  if (appState.activeMode === 'webcam') {
    stopAll();
    return;
  }

  stopAll({ keepNotice: true });
  dom.trackingSourceText.textContent = 'INITIALIZING CAMERA...';

  const [faceRes, audioRes] = await Promise.all([
    faceTracker.start({ mode: 'webcam' }),
    audioEngine.start({ enableMic: true }),
  ]);

  if (!faceRes || !faceRes.ok) {
    faceTracker.stop();
    audioEngine.stop();
    appState.activeMode = null;
    syncModeButtons();
    showNotice(
      faceRes?.error || 'Unable to access webcam. Switch to Demo Mode to run without hardware.',
      true
    );
    dom.trackingSourceText.textContent = 'CAMERA UNAVAILABLE';
    dom.trackingSourceDot.className = 'hud-dot';
    return { ok: false, error: faceRes?.error || 'Camera unavailable' };
  }

  if (audioRes && !audioRes.micActive && audioRes.error) {
    showNotice(
      `Camera active, but microphone unavailable (${audioRes.error}). Use Simulate Meow [Space] or check mic permissions.`,
      false
    );
  }

  appState.activeMode = 'webcam';
  const now = Date.now();
  guard.start(now);
  syncAlertLevel(GUARD_STATES.MONITORING);
  syncModeButtons();
  renderGuardSnapshot(now);
  return { ok: true, mode: 'webcam' };
}

async function startDemoMode() {
  hideNotice();
  if (appState.activeMode === 'demo') {
    return guard.getSnapshot(Date.now());
  }

  stopAll({ keepNotice: true });

  await Promise.all([
    faceTracker.start({ mode: 'demo' }),
    audioEngine.start({ enableMic: false }),
  ]);

  appState.activeMode = 'demo';
  const now = Date.now();
  guard.start(now);
  syncAlertLevel(GUARD_STATES.MONITORING);
  syncModeButtons();
  renderGuardSnapshot(now);
  return guard.getSnapshot(now);
}

function stopAll({ keepNotice = false } = {}) {
  deactivateAlarmVisualsAndSiren();
  faceTracker.stop();
  audioEngine.stop();
  guard.stop(Date.now());
  appState.activeMode = null;
  appState.lastAlertLevel = 'normal';

  if (!keepNotice) hideNotice();

  // Clear tracking canvas cleanly on standby
  const ctx = dom.trackingCanvas.getContext('2d');
  if (ctx) {
    ctx.clearRect(0, 0, dom.trackingCanvas.width, dom.trackingCanvas.height);
  }

  dom.trackingSourceDot.className = 'hud-dot';
  dom.trackingSourceText.textContent = 'OPTICAL FEED OFFLINE';
  dom.trackingFpsText.textContent = '0 FPS';
  dom.faceLockChip.classList.remove('locked');
  dom.faceLockText.textContent = 'NO TARGET';
  dom.leftEyeVal.textContent = '0%';
  dom.rightEyeVal.textContent = '0%';
  dom.leftEyeBar.style.width = '0%';
  dom.rightEyeBar.style.width = '0%';
  dom.eyeStateBadge.textContent = 'EYES OPEN';
  dom.eyeStateBadge.classList.remove('closed');
  dom.transcriptText.textContent = 'Listening for "meow"...';
  dom.transcriptChip.classList.remove('matched');

  syncModeButtons();
  renderGuardSnapshot(Date.now());
}

async function ensureActiveForSimulation() {
  if (!appState.activeMode || guard.state === GUARD_STATES.IDLE) {
    await startDemoMode();
  }
}

function triggerBlinkAction() {
  const now = Date.now();
  if (guard.state === GUARD_STATES.IDLE) {
    guard.start(now);
  }
  appState.suppressTrackerBlinkUntil = now + 450;
  if (typeof faceTracker.triggerSimulatedBlink === 'function') {
    faceTracker.triggerSimulatedBlink();
  }
  return acceptGuardBlink(now, { source: 'simulated' });
}

function triggerMeowAction() {
  const now = Date.now();
  appState.simMeowPulseUntil = now + 480;
  appState.suppressSimMeowUntil = now + 350;

  // Trigger audio cue / synthetic meow chirp via AudioEngine
  if (typeof audioEngine.triggerSimulatedMeow === 'function') {
    audioEngine.triggerSimulatedMeow();
  }

  dom.transcriptText.textContent = '"meow (simulated)"';
  dom.transcriptChip.classList.add('matched');
  clearTimeout(appState.transcriptResetTimer);
  appState.transcriptResetTimer = setTimeout(() => {
    dom.transcriptChip.classList.remove('matched');
    dom.transcriptText.textContent = 'Listening for "meow"...';
  }, 1800);

  return processGuardMeow(now, {
    source: 'simulated',
    confidence: 0.98,
    transcript: 'meow (simulated)',
  });
}

async function triggerTestAlarmAction() {
  await ensureActiveForSimulation();
  const now = Date.now();
  if (guard.state === GUARD_STATES.ALARM) {
    activateAlarmVisualsAndSiren();
    return guard.getSnapshot(now);
  }
  // Queue a blink whose deadline has just elapsed so the state machine enters ALARM cleanly
  const expiredAt = now - guard.config.deadlineMs - 25;
  guard.graceUntilMs = 0;
  guard.onBlink(expiredAt, { source: 'test_alarm' });
  const tickRes = guard.tick(now);
  if (tickRes.enteredAlarm) {
    activateAlarmVisualsAndSiren();
  }
  renderGuardSnapshot(now);
  return guard.getSnapshot(now);
}

function acknowledgeAlarmAction() {
  const now = Date.now();
  const res = guard.acknowledgeAlarm(now);
  if (res.exitedAlarm) {
    deactivateAlarmVisualsAndSiren();
    syncAlertLevel(res.state);
    renderGuardSnapshot(now);
  }
  return res;
}

function toggleMuteAction() {
  appState.muted = !appState.muted;
  audioEngine.setMuted(appState.muted);
  syncMuteControls();
}

function setDeadlineMsAction(ms) {
  const clamped = clamp(Math.round(Number(ms) || DEFAULT_CONFIG.deadlineMs), 250, 10000);
  guard.setConfig({ deadlineMs: clamped });
  const secVal = clamp(clamped / 1000, 1.0, 4.0);
  dom.sliderDeadline.value = secVal.toFixed(1);
  syncDeadlineLabels(clamped);
  renderGuardSnapshot(Date.now());
  return clamped;
}

// ======================== UI RENDERING LOOP ========================
function renderGuardSnapshot(nowMs) {
  const snap = guard.getSnapshot(nowMs);
  dom.body.dataset.state = snap.state;

  const isUrgentCritical =
    snap.state === GUARD_STATES.AWAITING_MEOW &&
    snap.earliestRemainingMs !== null &&
    snap.earliestRemainingMs <= 650;
  dom.body.classList.toggle('urgent-critical', isUrgentCritical);

  // Sync ALARM overlay cleanly if state changed via hook or tick
  if (snap.state === GUARD_STATES.ALARM && appState.lastGuardState !== GUARD_STATES.ALARM) {
    activateAlarmVisualsAndSiren();
  } else if (snap.state !== GUARD_STATES.ALARM && appState.lastGuardState === GUARD_STATES.ALARM) {
    deactivateAlarmVisualsAndSiren();
  }
  appState.lastGuardState = snap.state;
  syncAlertLevel(snap.state);

  // Top Status Pill
  if (snap.state === GUARD_STATES.IDLE) {
    dom.statusPillText.textContent = 'STANDBY';
  } else if (snap.state === GUARD_STATES.MONITORING) {
    dom.statusPillText.textContent = 'ARMED & TRACKING';
  } else if (snap.state === GUARD_STATES.AWAITING_MEOW) {
    dom.statusPillText.textContent = 'MEOW REQUIRED';
  } else {
    dom.statusPillText.textContent = 'CRITICAL WARNING';
  }

  // Grace indicator
  dom.graceChip.classList.toggle('hidden', !snap.inGracePeriod);

  // Countdown Reactor SVG + Digital Timer
  dom.countdownArc.style.strokeDasharray = String(RING_CIRCUMFERENCE);
  if (snap.state === GUARD_STATES.AWAITING_MEOW && snap.earliestRemainingMs !== null) {
    const offset = RING_CIRCUMFERENCE * clamp(snap.earliestProgress, 0, 1);
    dom.countdownArc.style.strokeDashoffset = offset.toFixed(2);
    dom.countdownTime.textContent = `${(snap.earliestRemainingMs / 1000).toFixed(2)}s`;
    dom.countdownUnit.textContent = 'REMAINING';
  } else if (snap.state === GUARD_STATES.ALARM) {
    dom.countdownArc.style.strokeDashoffset = String(RING_CIRCUMFERENCE);
    dom.countdownTime.textContent = '0.00s';
    dom.countdownUnit.textContent = 'EXPIRED';
  } else {
    dom.countdownArc.style.strokeDashoffset = '0';
    dom.countdownTime.textContent = `${(snap.deadlineMs / 1000).toFixed(2)}s`;
    dom.countdownUnit.textContent = snap.state === GUARD_STATES.MONITORING ? 'ARMED' : 'DEADLINE';
  }

  // Reactor Headline & Subtitle
  const deadlineSec = (snap.deadlineMs / 1000).toFixed(2);
  if (snap.state === GUARD_STATES.IDLE) {
    dom.reactorHeadline.textContent = 'SYSTEM STANDBY';
    dom.reactorSub.textContent = `Arm camera & mic or launch Demo Mode to enforce the ${deadlineSec}s meow deadline.`;
  } else if (snap.state === GUARD_STATES.MONITORING) {
    dom.reactorHeadline.textContent = 'EYES TRACKED — STANDING BY';
    if (snap.inGracePeriod) {
      dom.reactorSub.textContent = `Post-alarm grace active (${Math.ceil(snap.graceRemainingMs)}ms remaining).`;
    } else if (snap.stats.lastReactionMs !== null) {
      dom.reactorSub.textContent = `Clear. Last meow reaction: ${(snap.stats.lastReactionMs / 1000).toFixed(2)}s. Blink starts ${deadlineSec}s timer.`;
    } else {
      dom.reactorSub.textContent = `Monitoring active. Every blink requires an audible "meow" within ${deadlineSec}s.`;
    }
  } else if (snap.state === GUARD_STATES.AWAITING_MEOW) {
    dom.reactorHeadline.textContent = 'BLINK DETECTED — MEOW NOW!';
    dom.reactorSub.textContent =
      snap.pendingCount > 1
        ? `${snap.pendingCount} blinks queued in FIFO debt! Say "meow" once per queued blink.`
        : `Respond audibly with "meow" before the ${deadlineSec}s countdown hits 0.00s!`;
  } else {
    dom.reactorHeadline.textContent = 'DEADLINE EXCEEDED — WARNING!';
    dom.reactorSub.textContent = 'Emergency red alert & siren active. Press Acknowledge [Space] to reset.';
  }

  // Pending Debt Pill & FIFO Queue Chips
  dom.pendingPill.classList.toggle('has-debt', snap.pendingCount > 0);
  dom.pendingPillText.textContent = `${snap.pendingCount} PENDING`;

  if (snap.pendingBlinks.length === 0) {
    dom.debtPills.innerHTML = '<span class="debt-empty">CLEAR</span>';
  } else {
    dom.debtPills.innerHTML = snap.pendingBlinks
      .slice(0, 4)
      .map(
        (b, idx) =>
          `<span class="debt-chip">#${idx + 1} · ${(b.remainingMs / 1000).toFixed(2)}s</span>`
      )
      .join('');
  }

  // Alarm Overlay Overdue Counter
  if (snap.state === GUARD_STATES.ALARM) {
    dom.alarmOverdue.textContent = `+${(snap.alarmElapsedMs / 1000).toFixed(2)}s`;
  }

  // KPI Tiles
  dom.statStreak.textContent = String(snap.stats.streak);
  dom.statStreak.classList.toggle('positive', snap.stats.streak > 0);
  dom.statBlinks.textContent = String(snap.stats.totalBlinks);
  dom.statBest.textContent =
    snap.stats.bestReactionMs !== null ? `${(snap.stats.bestReactionMs / 1000).toFixed(2)}s` : '—';
  dom.statViolations.textContent = String(snap.stats.violations);
  dom.statViolations.classList.toggle('danger', snap.stats.violations > 0);
  dom.avgReactionBadge.textContent =
    snap.stats.avgReactionMs !== null
      ? `AVG: ${(snap.stats.avgReactionMs / 1000).toFixed(2)}s`
      : 'AVG: —';

  // Incident Log (only re-render when top event changes)
  const topEvent = snap.events[0];
  const eventKey = topEvent ? `${topEvent.id}:${snap.events.length}` : 'empty';
  if (eventKey !== appState.lastRenderedEventKey) {
    appState.lastRenderedEventKey = eventKey;
    renderEventLog(snap.events);
  }
}

function renderEventLog(events) {
  if (!events || events.length === 0) return;

  const recent = events.slice(0, 12);
  dom.eventLog.innerHTML = recent
    .map((ev) => {
      let cls = 'event-sys';
      let tag = 'SYS';
      if (ev.type === 'blink_detected') {
        cls = 'event-blink';
        tag = 'BLINK';
      } else if (ev.type === 'meow_accepted') {
        cls = 'event-meow';
        tag = 'MEOW';
      } else if (ev.type === 'alarm_triggered') {
        cls = 'event-alarm';
        tag = 'ALARM';
      } else if (ev.type === 'alarm_acknowledged') {
        cls = 'event-sys';
        tag = 'RESET';
      }

      return `<li class="event-item ${cls}">
        <span class="event-time">${formatClock(ev.timestampMs)}</span>
        <span class="event-tag">${tag}</span>
        <span class="event-msg" title="${escapeHtml(ev.message)}">${escapeHtml(ev.message)}</span>
      </li>`;
    })
    .join('');
}

function escapeHtml(str) {
  return String(str)
    .replaceAll('&', '&amp;')
    .replaceAll('<', '&lt;')
    .replaceAll('>', '&gt;')
    .replaceAll('"', '&quot;');
}

function renderAudioScope(nowMs) {
  const canvas = dom.audioCanvas;
  const ctx = canvas.getContext('2d');
  if (!ctx) return;

  const w = canvas.width;
  const h = canvas.height;
  const t = appState.audioTelemetry;
  const simPulse = nowMs < appState.simMeowPulseUntil ? (appState.simMeowPulseUntil - nowMs) / 480 : 0;

  // Update Audio Status Badges & Confidence Bar
  const engineStatus = typeof audioEngine.getStatus === 'function' ? audioEngine.getStatus() : {};
  const micActive = Boolean(t.micActive ?? engineStatus.micActive);
  const speechActive = Boolean(t.speechActive ?? engineStatus.speechActive);
  const gated = Boolean(t.gated);

  if (gated) {
    dom.micBadge.textContent = 'MIC GATED';
    dom.micBadge.className = 'mini-badge gated';
  } else if (micActive) {
    dom.micBadge.textContent = 'MIC LIVE';
    dom.micBadge.className = 'mini-badge on';
  } else {
    dom.micBadge.textContent = appState.activeMode === 'demo' ? 'DEMO AUDIO' : 'MIC OFF';
    dom.micBadge.className = 'mini-badge';
  }

  dom.speechBadge.textContent = speechActive ? 'STT ON' : 'STT OFF';
  dom.speechBadge.className = speechActive ? 'mini-badge on' : 'mini-badge';

  const displayConf = clamp(Math.max(Number(t.confidence || 0), simPulse * 0.98), 0, 1);
  const confPct = Math.round(displayConf * 100);
  dom.meowConfVal.textContent = `${confPct}%`;
  dom.meowConfBar.style.width = `${confPct}%`;
  dom.meowConfBar.classList.toggle('hot', confPct >= 60);

  const pitch = simPulse > 0.05 ? Math.round(420 + Math.sin(simPulse * Math.PI) * 210) : Math.round(Number(t.pitchHz || 0));
  dom.pitchReadout.textContent = pitch > 40 ? `PITCH: ${pitch} Hz` : 'PITCH: — Hz';
  dom.voicedReadout.textContent = gated
    ? 'GATED (ANTI-FEEDBACK)'
    : simPulse > 0.05
      ? 'MEOW DETECTED'
      : t.voiced
        ? 'VOICED'
        : micActive
          ? 'LISTENING'
          : 'STANDBY';

  // Draw Scope Background & Subtle Centerline
  ctx.clearRect(0, 0, w, h);
  ctx.fillStyle = '#070a0f';
  ctx.fillRect(0, 0, w, h);

  ctx.strokeStyle = 'rgba(148, 163, 184, 0.12)';
  ctx.lineWidth = 1;
  ctx.beginPath();
  ctx.moveTo(0, h * 0.5);
  ctx.lineTo(w, h * 0.5);
  ctx.stroke();

  // Draw Spectrum Bars
  const barCount = 44;
  const barW = w / barCount;
  const spectrum = t.spectrum;
  const hasLiveSpectrum = Boolean(
    spectrum && spectrum.length > 0 && (micActive || t.reason === 'simulated_meow') && !gated
  );

  for (let i = 0; i < barCount; i++) {
    let mag = 0.04;
    if (hasLiveSpectrum) {
      const idx = Math.floor((i / barCount) * Math.min(spectrum.length * 0.45, spectrum.length));
      const raw = spectrum[idx] || 0;
      mag = raw > 1 ? raw / 255 : clamp(raw, 0, 1);
    } else if (simPulse > 0) {
      const bell = Math.exp(-Math.pow((i - 14) / 7, 2));
      mag = clamp(bell * simPulse * (0.7 + 0.3 * Math.sin(nowMs * 0.04 + i)), 0.04, 1);
    } else if (appState.activeMode) {
      mag = 0.04 + 0.03 * Math.sin(nowMs * 0.004 + i * 0.55);
    }

    const barH = Math.max(2, mag * (h - 14));
    const x = i * barW + 1;
    const y = h - barH;

    if (simPulse > 0.1 || displayConf >= 0.65) {
      ctx.fillStyle = `rgba(16, 185, 129, ${0.28 + mag * 0.65})`;
    } else if (guard.state === GUARD_STATES.AWAITING_MEOW) {
      ctx.fillStyle = `rgba(245, 158, 11, ${0.22 + mag * 0.65})`;
    } else if (guard.state === GUARD_STATES.ALARM) {
      ctx.fillStyle = `rgba(255, 30, 56, ${0.35 + mag * 0.6})`;
    } else {
      ctx.fillStyle = `rgba(34, 211, 238, ${0.18 + mag * 0.55})`;
    }

    ctx.fillRect(x, y, Math.max(2, barW - 2), barH);
  }

  // Draw Overlaid Waveform Trace
  const waveform = t.waveform;
  const hasLiveWaveform = Boolean(
    waveform && waveform.length > 0 && (micActive || t.reason === 'simulated_meow') && !gated
  );
  ctx.beginPath();
  ctx.lineWidth = 1.6;
  ctx.strokeStyle =
    simPulse > 0.1 || displayConf >= 0.65
      ? '#34d399'
      : guard.state === GUARD_STATES.ALARM
        ? '#ff4d62'
        : guard.state === GUARD_STATES.AWAITING_MEOW
          ? '#fbbf24'
          : '#22d3ee';

  const points = 96;
  for (let i = 0; i < points; i++) {
    const x = (i / (points - 1)) * w;
    let sample = 0;
    if (hasLiveWaveform) {
      const idx = Math.floor((i / points) * waveform.length);
      sample = clamp(waveform[idx] || 0, -1, 1);
    } else if (simPulse > 0) {
      sample =
        Math.sin(i * 0.45 + nowMs * 0.06) *
        Math.sin((i / points) * Math.PI) *
        simPulse *
        0.75;
    } else if (guard.state === GUARD_STATES.ALARM) {
      sample = Math.sin(i * 0.7 + nowMs * 0.08) * 0.48;
    } else {
      sample = Math.sin(i * 0.2 + nowMs * 0.005) * 0.05;
    }

    const y = h * 0.5 + sample * (h * 0.38);
    if (i === 0) ctx.moveTo(x, y);
    else ctx.lineTo(x, y);
  }
  ctx.stroke();
}

function frameLoop() {
  const now = Date.now();
  const tickRes = guard.tick(now);
  if (tickRes.enteredAlarm) {
    activateAlarmVisualsAndSiren();
  }
  renderGuardSnapshot(now);
  renderAudioScope(now);
  requestAnimationFrame(frameLoop);
}

// ======================== EVENT LISTENERS ========================
dom.btnArm.addEventListener('click', () => {
  startWebcamMode();
});

dom.btnIdleArm.addEventListener('click', () => {
  startWebcamMode();
});

dom.btnDemo.addEventListener('click', () => {
  if (appState.activeMode === 'demo') {
    stopAll();
  } else {
    startDemoMode();
  }
});

dom.btnIdleDemo.addEventListener('click', () => {
  startDemoMode();
});

dom.btnNoticeDemo.addEventListener('click', () => {
  startDemoMode();
});

dom.btnNoticeClose.addEventListener('click', () => {
  hideNotice();
});

dom.btnMute.addEventListener('click', () => {
  toggleMuteAction();
});

dom.btnAlarmMute.addEventListener('click', () => {
  toggleMuteAction();
});

dom.btnAckAlarm.addEventListener('click', () => {
  acknowledgeAlarmAction();
});

dom.btnSimBlink.addEventListener('click', async () => {
  await ensureActiveForSimulation();
  triggerBlinkAction();
});

dom.btnSimMeow.addEventListener('click', async () => {
  await ensureActiveForSimulation();
  triggerMeowAction();
});

dom.btnTestAlarm.addEventListener('click', () => {
  triggerTestAlarmAction();
});

// Sensitivity preset selector
dom.sensitivityGroup.addEventListener('click', (event) => {
  const btn = event.target.closest('.sens-btn');
  if (!btn) return;
  const preset = btn.dataset.sensitivity;
  if (!Object.values(MEOW_SENSITIVITY_MODES).includes(preset)) return;

  appState.sensitivity = preset;
  audioEngine.setSensitivity(preset);
  for (const el of dom.sensitivityGroup.querySelectorAll('.sens-btn')) {
    el.classList.toggle('active', el === btn);
  }
});

// Tuning Sliders
dom.sliderBlinkThr.addEventListener('input', (e) => {
  const val = clamp(Number(e.target.value), 0.25, 0.75);
  appState.blinkCloseThreshold = val;
  dom.valBlinkThr.textContent = val.toFixed(2);
  const pct = `${Math.round(val * 100)}%`;
  dom.leftEyeTick.style.left = pct;
  dom.rightEyeTick.style.left = pct;
  faceTracker.setConfig({
    blinkCloseThreshold: val,
    blinkOpenThreshold: clamp(val - 0.18, 0.1, val - 0.05),
  });
});

dom.sliderDeadline.addEventListener('input', (e) => {
  const secs = clamp(Number(e.target.value), 1.0, 4.0);
  setDeadlineMsAction(Math.round(secs * 1000));
});

dom.sliderSirenVol.addEventListener('input', (e) => {
  const pct = clamp(Number(e.target.value), 0, 100);
  appState.sirenVolume = pct / 100;
  dom.valSirenVol.textContent = `${Math.round(pct)}%`;
  audioEngine.setSirenVolume(appState.sirenVolume);
});

// Keyboard Shortcuts
window.addEventListener('keydown', (event) => {
  const tag = event.target?.tagName;
  const isTextInput = tag === 'INPUT' && event.target.type !== 'range' || tag === 'TEXTAREA';

  if (guard.state === GUARD_STATES.ALARM) {
    if (event.code === 'Space' || event.code === 'Escape') {
      event.preventDefault();
      acknowledgeAlarmAction();
      return;
    }
    if (event.code === 'KeyM') {
      event.preventDefault();
      toggleMuteAction();
      return;
    }
    return;
  }

  if (isTextInput) return;

  if (event.code === 'KeyM') {
    event.preventDefault();
    toggleMuteAction();
  } else if (event.code === 'KeyB' && appState.activeMode === 'demo') {
    event.preventDefault();
    triggerBlinkAction();
  } else if (
    event.code === 'Space' &&
    appState.activeMode === 'demo' &&
    guard.state === GUARD_STATES.AWAITING_MEOW
  ) {
    event.preventDefault();
    triggerMeowAction();
  } else if (event.code === 'Escape') {
    hideNotice();
  }
});

// ======================== AUTOMATED E2E VERIFICATION HOOK ========================
window.__BLINK_MEOW_APP__ = {
  getSnapshot: () => guard.getSnapshot(Date.now()),
  startDemo: () => startDemoMode(),
  triggerBlink: () => triggerBlinkAction(),
  triggerMeow: () => triggerMeowAction(),
  acknowledgeAlarm: () => acknowledgeAlarmAction(),
  stop: () => stopAll(),
  setDeadlineMs: (ms) => setDeadlineMsAction(ms),
  isSirenActive: () => audioEngine.isSirenActive(),
  getAudioStatus: () => audioEngine.getStatus(),
};

// ======================== INIT ========================
syncDeadlineLabels(DEFAULT_CONFIG.deadlineMs);
syncMuteControls();
syncModeButtons();
renderGuardSnapshot(Date.now());
requestAnimationFrame(frameLoop);
