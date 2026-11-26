import test from 'node:test';
import assert from 'node:assert/strict';

import {
  MEOW_PRESETS,
  MeowDetector,
  estimatePitchHz,
  computeSpectralFeatures,
  matchMeowTranscript,
} from '../src/meowAnalyzer.mjs';
import { AudioEngine } from '../src/audioEngine.mjs';

const SAMPLE_RATE = 48000;
const FFT_SIZE = 2048;

/**
 * Deterministic PRNG (Mulberry32) so noise/clap tests are 100% reproducible.
 */
function createRng(seed = 1337) {
  let s = seed >>> 0;
  return () => {
    s = (s + 0x6d2b79f5) >>> 0;
    let t = Math.imul(s ^ (s >>> 15), 1 | s);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/**
 * In-place radix-2 Cooley-Tukey FFT for power-of-2 real/imag arrays.
 */
function fftRadix2(re, im) {
  const n = re.length;
  for (let i = 1, j = 0; i < n; i++) {
    let bit = n >> 1;
    for (; j & bit; bit >>= 1) {
      j ^= bit;
    }
    j ^= bit;
    if (i < j) {
      const tr = re[i];
      re[i] = re[j];
      re[j] = tr;
      const ti = im[i];
      im[i] = im[j];
      im[j] = ti;
    }
  }

  for (let len = 2; len <= n; len <<= 1) {
    const ang = (-2 * Math.PI) / len;
    const wlenRe = Math.cos(ang);
    const wlenIm = Math.sin(ang);
    for (let i = 0; i < n; i += len) {
      let wRe = 1;
      let wIm = 0;
      const half = len >> 1;
      for (let j = 0; j < half; j++) {
        const uRe = re[i + j];
        const uIm = im[i + j];
        const vRe = re[i + j + half] * wRe - im[i + j + half] * wIm;
        const vIm = re[i + j + half] * wIm + im[i + j + half] * wRe;
        re[i + j] = uRe + vRe;
        im[i + j] = uIm + vIm;
        re[i + j + half] = uRe - vRe;
        im[i + j + half] = uIm - vIm;
        const nextWRe = wRe * wlenRe - wIm * wlenIm;
        wIm = wRe * wlenIm + wIm * wlenRe;
        wRe = nextWRe;
      }
    }
  }
}

/**
 * Computes Web-Audio-like Uint8Array byte frequency data (0..255 mapped from -100..-30 dB)
 * from a time-domain PCM frame using a Hann-windowed FFT.
 */
function computeByteSpectrum(timeDomain, minDb = -100, maxDb = -30) {
  const n = timeDomain.length;
  const re = new Float64Array(n);
  const im = new Float64Array(n);

  for (let i = 0; i < n; i++) {
    const win = 0.5 * (1 - Math.cos((2 * Math.PI * i) / (n - 1)));
    re[i] = timeDomain[i] * win;
  }

  fftRadix2(re, im);

  const bins = n >> 1;
  const out = new Uint8Array(bins);
  const scale = 2 / n;

  for (let i = 0; i < bins; i++) {
    const mag = Math.hypot(re[i], im[i]) * scale;
    const db = 20 * Math.log10(Math.max(mag, 1e-12));
    const norm = (db - minDb) / (maxDb - minDb);
    out[i] = Math.max(0, Math.min(255, Math.round(norm * 255)));
  }

  return out;
}

/**
 * Generates a continuous synthetic pitch-swept harmonic "meee-ooow" PCM stream:
 * F0 arches 450 Hz -> 620 Hz (peak ~38% in) -> 310 Hz over durationMs,
 * with harmonic overtones shaped by a downward-gliding vowel formant (2000 Hz -> 750 Hz).
 */
function synthesizeMeowPcm({
  durationMs = 400,
  sampleRate = SAMPLE_RATE,
  startHz = 450,
  peakHz = 620,
  endHz = 310,
  amplitude = 0.28,
} = {}) {
  const totalSamples = Math.round((durationMs / 1000) * sampleRate);
  const pcm = new Float32Array(totalSamples);
  let phase = 0;

  for (let i = 0; i < totalSamples; i++) {
    const t = i / Math.max(1, totalSamples - 1);

    // Smooth arch contour: 450 -> 620 -> 310 Hz
    let f0;
    if (t < 0.38) {
      const u = t / 0.38;
      f0 = startHz + (peakHz - startHz) * Math.sin((u * Math.PI) / 2);
    } else {
      const u = (t - 0.38) / 0.62;
      f0 = peakHz + (endHz - peakHz) * (0.5 - 0.5 * Math.cos(u * Math.PI));
    }

    // Downward formant center ("eee" ~2100 Hz -> "ooow" ~750 Hz)
    const formantHz = 2100 - 1350 * t;
    const bw = 420;

    // Soft attack & release envelope
    const env = Math.min(1, t / 0.08) * Math.min(1, (1 - t) / 0.12);

    phase += (2 * Math.PI * f0) / sampleRate;

    let sample = 0;
    for (let h = 1; h <= 5; h++) {
      const hf = f0 * h;
      const formantWeight = 0.35 + 1.15 * Math.exp(-Math.pow((hf - formantHz) / bw, 2));
      sample += (formantWeight / Math.pow(h, 0.7)) * Math.sin(phase * h);
    }

    pcm[i] = amplitude * env * sample * 0.48;
  }

  return pcm;
}

/**
 * Streams a PCM signal through MeowDetector at realistic frame intervals (20ms hop, 2048-sample window).
 */
function feedPcmToDetector(detector, pcm, { startMs = 1000, hopMs = 20, gated = false } = {}) {
  const hopSamples = Math.round((hopMs / 1000) * SAMPLE_RATE);
  const events = [];
  const results = [];

  for (let pos = 0; pos < pcm.length; pos += hopSamples) {
    const frame = new Float32Array(FFT_SIZE);
    // Align latest samples to the right end of the 2048-sample rolling buffer
    const endSample = Math.min(pcm.length, pos + hopSamples);
    const copyLen = Math.min(FFT_SIZE, endSample);
    const srcStart = endSample - copyLen;
    const dstStart = FFT_SIZE - copyLen;
    for (let i = 0; i < copyLen; i++) {
      frame[dstStart + i] = pcm[srcStart + i];
    }

    const freqData = computeByteSpectrum(frame);
    const timestampMs = startMs + Math.round((endSample / SAMPLE_RATE) * 1000);
    const res = detector.processFrame({
      timeDomain: frame,
      freqData,
      sampleRate: SAMPLE_RATE,
      timestampMs,
      gated,
      fftSize: FFT_SIZE,
    });

    results.push({ timestampMs, res });
    if (res.meowDetected && res.meowEvent) {
      events.push(res.meowEvent);
    }
  }

  return { events, results };
}

test('estimatePitchHz tracks harmonic vocal fundamentals and rejects silence/noise', () => {
  // 440 Hz harmonic signal
  const tone = new Float32Array(FFT_SIZE);
  for (let i = 0; i < FFT_SIZE; i++) {
    const t = i / SAMPLE_RATE;
    tone[i] =
      0.22 * Math.sin(2 * Math.PI * 440 * t) +
      0.12 * Math.sin(2 * Math.PI * 880 * t) +
      0.06 * Math.sin(2 * Math.PI * 1320 * t);
  }
  const pitch = estimatePitchHz(tone, SAMPLE_RATE);
  assert.ok(Math.abs(pitch.pitchHz - 440) < 6, `expected ~440Hz, got ${pitch.pitchHz}`);
  assert.ok(pitch.clarity > 0.9, `expected clarity > 0.9, got ${pitch.clarity}`);
  assert.ok(pitch.rms > 0.15);
  assert.ok(pitch.zcr < 0.12);

  // Silence
  const silence = new Float32Array(FFT_SIZE);
  const silentPitch = estimatePitchHz(silence, SAMPLE_RATE);
  assert.equal(silentPitch.rms, 0);
  assert.equal(silentPitch.pitchHz, 0);
  assert.equal(silentPitch.clarity, 0);

  // White noise
  const rng = createRng(42);
  const noise = new Float32Array(FFT_SIZE);
  for (let i = 0; i < FFT_SIZE; i++) {
    noise[i] = (rng() * 2 - 1) * 0.25;
  }
  const noisePitch = estimatePitchHz(noise, SAMPLE_RATE);
  assert.ok(noisePitch.clarity < 0.28, `white noise clarity should be low, got ${noisePitch.clarity}`);
  assert.ok(noisePitch.zcr > 0.4, `white noise ZCR should be ~0.5, got ${noisePitch.zcr}`);
});

test('computeSpectralFeatures handles Uint8Array and Float32Array and separates tonal voice from noise', () => {
  // Harmonic vocal signal around 500 Hz + 1000 Hz + 1500 Hz
  const vocal = new Float32Array(FFT_SIZE);
  for (let i = 0; i < FFT_SIZE; i++) {
    const t = i / SAMPLE_RATE;
    vocal[i] =
      0.25 * Math.sin(2 * Math.PI * 500 * t) +
      0.18 * Math.sin(2 * Math.PI * 1000 * t) +
      0.12 * Math.sin(2 * Math.PI * 1500 * t);
  }
  const vocalByteSpec = computeByteSpectrum(vocal);
  const vocalFeat = computeSpectralFeatures(vocalByteSpec, SAMPLE_RATE, FFT_SIZE);
  assert.ok(vocalFeat.midEnergyRatio > 0.75, `expected high midEnergyRatio, got ${vocalFeat.midEnergyRatio}`);
  assert.ok(vocalFeat.tonalRatio > 0.65, `expected high tonalRatio, got ${vocalFeat.tonalRatio}`);
  assert.ok(vocalFeat.centroidHz > 450 && vocalFeat.centroidHz < 1600);

  // Flat white noise Float32Array (linear magnitudes)
  const rng = createRng(99);
  const flatNoise = new Float32Array(FFT_SIZE / 2);
  for (let i = 1; i < flatNoise.length; i++) {
    flatNoise[i] = 0.4 + rng() * 0.1;
  }
  const noiseFeat = computeSpectralFeatures(flatNoise, SAMPLE_RATE, FFT_SIZE);
  assert.ok(noiseFeat.tonalRatio < 0.2, `expected low tonalRatio for noise, got ${noiseFeat.tonalRatio}`);

  // Float32Array dB scale (negative values)
  const dbSpec = new Float32Array(FFT_SIZE / 2).fill(-95);
  const bin500 = Math.round((500 * FFT_SIZE) / SAMPLE_RATE);
  const bin1000 = Math.round((1000 * FFT_SIZE) / SAMPLE_RATE);
  dbSpec[bin500] = -25;
  dbSpec[bin1000] = -32;
  const dbFeat = computeSpectralFeatures(dbSpec, SAMPLE_RATE, FFT_SIZE);
  assert.ok(dbFeat.midEnergyRatio > 0.7);
  assert.ok(dbFeat.tonalRatio > 0.6);
});

test('synthetic pitch-swept harmonic "meee-ooow" is detected in smart, strict, and forgiving presets', () => {
  const meowPcm = synthesizeMeowPcm({
    durationMs: 400,
    startHz: 450,
    peakHz: 620,
    endHz: 310,
  });

  for (const mode of ['smart', 'strict', 'forgiving']) {
    assert.ok(MEOW_PRESETS[mode], `preset ${mode} should exist`);
    const detector = new MeowDetector({ sensitivity: mode });
    const { events } = feedPcmToDetector(detector, meowPcm, { startMs: 1000, hopMs: 20 });

    assert.equal(events.length, 1, `expected exactly 1 meow in '${mode}' mode, got ${events.length}`);
    const ev = events[0];
    assert.equal(ev.source, 'acoustic');
    assert.equal(ev.transcript, null);
    assert.ok(ev.confidence >= 0.56 && ev.confidence <= 1, `unexpected confidence ${ev.confidence}`);
    assert.ok(ev.peakPitchHz >= 430 && ev.peakPitchHz <= 660, `unexpected peakPitchHz ${ev.peakPitchHz}`);
    assert.ok(ev.durationMs >= 160 && ev.durationMs <= 420, `unexpected durationMs ${ev.durationMs}`);
    // Low latency check: triggered well within 450ms of start
    const latencyMs = ev.timestampMs - 1000;
    assert.ok(latencyMs <= 440, `expected low latency <= 440ms in '${mode}', got ${latencyMs}ms`);
  }
});

test('sharp percussive clap and desk bang (< 60ms broadband burst) are rejected in all presets', () => {
  const rng = createRng(2026);
  const totalMs = 300;
  const totalSamples = Math.round((totalMs / 1000) * SAMPLE_RATE);

  // 1. Sharp 45ms percussive hand clap (broadband noise burst with exponential decay)
  const clapPcm = new Float32Array(totalSamples);
  const clapStart = Math.round(0.06 * SAMPLE_RATE);
  const clapLen = Math.round(0.045 * SAMPLE_RATE);
  for (let i = 0; i < clapLen; i++) {
    const decay = Math.exp(-i / (0.012 * SAMPLE_RATE));
    clapPcm[clapStart + i] = (rng() * 2 - 1) * 0.85 * decay;
  }

  // 2. Sharp 55ms desk bang (low-frequency thud + broadband transient)
  const bangPcm = new Float32Array(totalSamples);
  const bangLen = Math.round(0.055 * SAMPLE_RATE);
  for (let i = 0; i < bangLen; i++) {
    const t = i / SAMPLE_RATE;
    const decay = Math.exp(-t / 0.018);
    bangPcm[clapStart + i] =
      (0.65 * Math.sin(2 * Math.PI * 95 * t) + (rng() * 2 - 1) * 0.35) * decay;
  }

  for (const mode of ['smart', 'strict', 'forgiving']) {
    const dClap = new MeowDetector({ sensitivity: mode });
    const clapRes = feedPcmToDetector(dClap, clapPcm, { startMs: 1000, hopMs: 15 });
    assert.equal(clapRes.events.length, 0, `clap must be rejected in '${mode}' mode`);

    const dBang = new MeowDetector({ sensitivity: mode });
    const bangRes = feedPcmToDetector(dBang, bangPcm, { startMs: 2000, hopMs: 15 });
    assert.equal(bangRes.events.length, 0, `desk bang must be rejected in '${mode}' mode`);
  }
});

test('sustained white noise and silence are rejected in all presets', () => {
  const rng = createRng(777);
  const totalSamples = Math.round(0.7 * SAMPLE_RATE);
  const whiteNoise = new Float32Array(totalSamples);
  for (let i = 0; i < totalSamples; i++) {
    whiteNoise[i] = (rng() * 2 - 1) * 0.3;
  }
  const silence = new Float32Array(totalSamples);

  for (const mode of ['smart', 'strict', 'forgiving']) {
    const dNoise = new MeowDetector({ sensitivity: mode });
    const noiseRes = feedPcmToDetector(dNoise, whiteNoise, { startMs: 1000, hopMs: 20 });
    assert.equal(noiseRes.events.length, 0, `white noise must be rejected in '${mode}' mode`);

    const dSilent = new MeowDetector({ sensitivity: mode });
    const silentRes = feedPcmToDetector(dSilent, silence, { startMs: 1000, hopMs: 20 });
    assert.equal(silentRes.events.length, 0, `silence must be rejected in '${mode}' mode`);
  }
});

test('monotone flat vocalization is rejected in strict mode but accepted in forgiving mode', () => {
  const totalSamples = Math.round(0.42 * SAMPLE_RATE);
  const monotone = new Float32Array(totalSamples);
  for (let i = 0; i < totalSamples; i++) {
    const t = i / SAMPLE_RATE;
    monotone[i] =
      0.22 * Math.sin(2 * Math.PI * 360 * t) +
      0.11 * Math.sin(2 * Math.PI * 720 * t) +
      0.06 * Math.sin(2 * Math.PI * 1080 * t);
  }

  const strictDet = new MeowDetector({ sensitivity: 'strict' });
  const strictRes = feedPcmToDetector(strictDet, monotone, { startMs: 1000, hopMs: 20 });
  assert.equal(strictRes.events.length, 0, 'flat monotone hum should be rejected in strict mode');

  const forgivingDet = new MeowDetector({ sensitivity: 'forgiving' });
  const forgivingRes = feedPcmToDetector(forgivingDet, monotone, { startMs: 1000, hopMs: 20 });
  assert.equal(forgivingRes.events.length, 1, 'sustained harmonic voice >= 160ms should pass in forgiving mode');
});

test('gated frames (active siren) NEVER emit a meow and clear active vocal buffer', () => {
  const meowPcm = synthesizeMeowPcm({ durationMs: 420 });

  // 1. Fully gated perfect meow signal
  const det = new MeowDetector({ sensitivity: 'forgiving' });
  const { events, results } = feedPcmToDetector(det, meowPcm, {
    startMs: 5000,
    hopMs: 20,
    gated: true,
  });
  assert.equal(events.length, 0, 'gated frames must never emit a meow');
  for (const { res } of results) {
    assert.equal(res.meowDetected, false);
    assert.equal(res.meowEvent, null);
    assert.equal(res.confidence, 0);
    assert.equal(res.pitchHz, 0);
    assert.equal(res.voiced, false);
    assert.equal(res.reason, 'gated');
  }

  // 2. Speech transcript while gated must also never trigger
  const speechWhileGated = det.processTranscript('meow', 5200, true);
  assert.equal(speechWhileGated.meowDetected, false);
  assert.equal(speechWhileGated.reason, 'gated');

  // 3. Partial vocal segment followed by a gated frame immediately wipes the buffer
  const detMid = new MeowDetector({ sensitivity: 'smart' });
  const partialPcm = synthesizeMeowPcm({ durationMs: 150 });
  const firstHalf = feedPcmToDetector(detMid, partialPcm, { startMs: 1000, hopMs: 20, gated: false });
  assert.equal(firstHalf.events.length, 0);

  // Inject one gated frame (e.g., blink cue / siren starts)
  const gateRes = detMid.processFrame({
    timeDomain: new Float32Array(FFT_SIZE),
    freqData: new Uint8Array(FFT_SIZE / 2),
    sampleRate: SAMPLE_RATE,
    timestampMs: 1170,
    gated: true,
  });
  assert.equal(gateRes.reason, 'gated');

  // Feed a short 80ms burst right after un-gating: must NOT combine with pre-gate segment!
  const shortBurst = synthesizeMeowPcm({ durationMs: 80 });
  const afterGate = feedPcmToDetector(detMid, shortBurst, { startMs: 1190, hopMs: 20, gated: false });
  assert.equal(afterGate.events.length, 0, 'gated frame must clear previous vocal buffer');
});

test('matchMeowTranscript matches human/cat meow variants and rejects non-meows', () => {
  const positives = [
    'meow',
    'MEOW!',
    'mew',
    'miau',
    'miaow',
    'meeeow',
    'meo',
    'mao',
    'mow',
    'meew',
    'me-ow',
    'me ow',
    'nya',
    'nyan',
    'me out',
    'okay meow now',
  ];
  for (const phrase of positives) {
    const res = matchMeowTranscript(phrase);
    assert.equal(res.matched, true, `expected '${phrase}' to match`);
    assert.ok(res.score >= 0.75, `expected score >= 0.75 for '${phrase}', got ${res.score}`);
    assert.ok(res.matchedToken, `expected matchedToken for '${phrase}'`);
  }

  const negatives = ['', '   ', 'hello world', 'stop', 'tomorrow', 'homeowner', 'how are you', 'cat'];
  for (const phrase of negatives) {
    const res = matchMeowTranscript(phrase);
    assert.equal(res.matched, false, `expected '${phrase}' to be rejected, matched '${res.matchedToken}'`);
    assert.equal(res.score, 0);
    assert.equal(res.matchedToken, null);
  }
});

test('MeowDetector.processTranscript provides instant speech boost and respects refractory & vocal pairing', () => {
  const det = new MeowDetector({ sensitivity: 'smart' });

  // Clear match triggers immediately with source 'speech'
  const r1 = det.processTranscript('meow', 2000, false);
  assert.equal(r1.meowDetected, true);
  assert.equal(r1.meowEvent.source, 'speech');
  assert.equal(r1.meowEvent.transcript, 'meow');

  // Repeated interim/final inside refractory (450ms) does not double-trigger
  const r2 = det.processTranscript('meow', 2200, true);
  assert.equal(r2.meowDetected, false);
  assert.equal(r2.reason, 'refractory');

  // Near-miss ("me out") without recent voice is rejected in smart mode
  const r3 = det.processTranscript('me out', 5000, true);
  assert.equal(r3.meowDetected, false);
  assert.equal(r3.reason, 'near_miss_no_voice');

  // Pair near-miss with recent voiced frames -> triggers as 'hybrid'!
  const shortVoice = synthesizeMeowPcm({ durationMs: 100 });
  feedPcmToDetector(det, shortVoice, { startMs: 6000, hopMs: 20 });
  const r4 = det.processTranscript('me out', 6150, true);
  assert.equal(r4.meowDetected, true);
  assert.equal(r4.meowEvent.source, 'hybrid');
});

test('refractory prevents a single drawn-out meow from triggering twice while allowing two distinct meows', () => {
  // Single drawn-out 950ms "meeeeeeeeeeeooooow"
  const longMeow = synthesizeMeowPcm({ durationMs: 950 });
  const det = new MeowDetector({ sensitivity: 'smart' });
  const longRes = feedPcmToDetector(det, longMeow, { startMs: 1000, hopMs: 20 });
  assert.equal(
    longRes.events.length,
    1,
    `drawn-out 950ms meow must count as ONE meow, got ${longRes.events.length}`,
  );

  // Two distinct 360ms meows separated by 520ms of silence -> MUST trigger twice!
  const det2 = new MeowDetector({ sensitivity: 'smart' });
  const meowA = synthesizeMeowPcm({ durationMs: 360 });
  const silenceGap = new Float32Array(Math.round(0.52 * SAMPLE_RATE));
  const meowB = synthesizeMeowPcm({ durationMs: 360 });
  const combined = new Float32Array(meowA.length + silenceGap.length + meowB.length);
  combined.set(meowA, 0);
  combined.set(silenceGap, meowA.length);
  combined.set(meowB, meowA.length + silenceGap.length);

  const pairRes = feedPcmToDetector(det2, combined, { startMs: 1000, hopMs: 20 });
  assert.equal(
    pairRes.events.length,
    2,
    `two separate meows should trigger twice, got ${pairRes.events.length}`,
  );
  assert.ok(pairRes.events[1].timestampMs - pairRes.events[0].timestampMs >= 450);
});

test('AudioEngine safely handles headless/non-DOM invocation and simulated meow/siren gating', async () => {
  const receivedMeows = [];
  const engine = new AudioEngine({
    onMeow: (ev) => receivedMeows.push(ev),
  });

  const startRes = await engine.start({ enableMic: false });
  assert.equal(startRes.ok, true);
  assert.equal(startRes.micActive, false);
  assert.equal(startRes.speechActive, false);

  engine.setSensitivity('strict');
  engine.setMuted(true);
  engine.setSirenVolume(0.5);
  engine.startSiren();
  assert.equal(engine.isSirenActive(), true);
  assert.equal(engine.getStatus().sirenActive, true);
  assert.equal(engine.getStatus().muted, true);
  assert.equal(engine.getStatus().sensitivity, 'strict');

  engine.stopSiren();
  assert.equal(engine.isSirenActive(), false);

  const sim = engine.triggerSimulatedMeow();
  assert.equal(sim.source, 'simulated');
  assert.equal(sim.confidence, 0.98);
  assert.equal(sim.transcript, 'meow (simulated)');
  assert.equal(receivedMeows.length, 1);

  engine.stop();
  assert.equal(engine.getStatus().running, false);
});
