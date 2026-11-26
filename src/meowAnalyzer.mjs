/**
 * Pure, zero-DOM ESM DSP & Real-Time Meow Classifier.
 * Runs identically in Node tests and the browser Web Audio analysis loop.
 */

import { DEFAULT_CONFIG, MEOW_SENSITIVITY_MODES } from './contracts.mjs';

const MIN_PITCH_HZ = 130;
const MAX_PITCH_HZ = 1200;

export const MEOW_PRESETS = Object.freeze({
  [MEOW_SENSITIVITY_MODES.FORGIVING]: Object.freeze({
    name: MEOW_SENSITIVITY_MODES.FORGIVING,
    minRms: 0.015,
    noiseFloorMultiplier: 2.0,
    minClarity: 0.36,
    maxZcr: 0.36,
    minPitchHz: MIN_PITCH_HZ,
    maxPitchHz: MAX_PITCH_HZ,
    minMidEnergyRatio: 0.34,
    minTonalRatio: 0.2,
    minDurationMs: 160,
    minVoicedFrames: 4,
    minContourScore: 0.0,
    triggerConfidence: 0.56,
    refractoryMs: 450,
    maxGapMs: 85,
    nearMissRequiresVoice: false,
  }),
  [MEOW_SENSITIVITY_MODES.SMART]: Object.freeze({
    name: MEOW_SENSITIVITY_MODES.SMART,
    minRms: 0.022,
    noiseFloorMultiplier: 2.4,
    minClarity: 0.46,
    maxZcr: 0.3,
    minPitchHz: MIN_PITCH_HZ,
    maxPitchHz: MAX_PITCH_HZ,
    minMidEnergyRatio: 0.44,
    minTonalRatio: 0.3,
    minDurationMs: 180,
    minVoicedFrames: 4,
    minContourScore: 0.22,
    triggerConfidence: 0.64,
    refractoryMs: 450,
    maxGapMs: 75,
    nearMissRequiresVoice: true,
  }),
  [MEOW_SENSITIVITY_MODES.STRICT]: Object.freeze({
    name: MEOW_SENSITIVITY_MODES.STRICT,
    minRms: 0.028,
    noiseFloorMultiplier: 2.8,
    minClarity: 0.54,
    maxZcr: 0.25,
    minPitchHz: MIN_PITCH_HZ,
    maxPitchHz: MAX_PITCH_HZ,
    minMidEnergyRatio: 0.52,
    minTonalRatio: 0.38,
    minDurationMs: 220,
    minVoicedFrames: 5,
    minContourScore: 0.46,
    triggerConfidence: 0.72,
    refractoryMs: 480,
    maxGapMs: 65,
    nearMissRequiresVoice: true,
  }),
});

function clamp(value, min, max) {
  return value < min ? min : value > max ? max : value;
}

/**
 * Compute RMS level, Zero-Crossing Rate, fundamental pitch (Hz), and harmonic clarity (0..1)
 * using normalized autocorrelation over the vocal/feline F0 range (130 Hz – 1200 Hz).
 *
 * @param {Float32Array | number[]} timeDomainFloat32
 * @param {number} [sampleRate=48000]
 * @returns {{ rms: number, zcr: number, pitchHz: number, clarity: number }}
 */
export function estimatePitchHz(timeDomainFloat32, sampleRate = 48000) {
  if (!timeDomainFloat32 || timeDomainFloat32.length < 32 || !sampleRate || sampleRate <= 0) {
    return { rms: 0, zcr: 0, pitchHz: 0, clarity: 0 };
  }

  const n = timeDomainFloat32.length;

  // 1. Compute DC mean over full frame
  let mean = 0;
  for (let i = 0; i < n; i++) {
    mean += timeDomainFloat32[i];
  }
  mean /= n;

  // 2. Compute mean-removed RMS and Zero-Crossing Rate
  let sumSq = 0;
  let zeroCrossings = 0;
  let prev = timeDomainFloat32[0] - mean;
  sumSq += prev * prev;

  for (let i = 1; i < n; i++) {
    const cur = timeDomainFloat32[i] - mean;
    sumSq += cur * cur;
    if ((prev >= 0 && cur < 0) || (prev < 0 && cur >= 0)) {
      zeroCrossings++;
    }
    prev = cur;
  }

  const rms = Math.sqrt(sumSq / n);
  const zcr = zeroCrossings / (n - 1);

  if (rms < 1e-4) {
    return { rms, zcr, pitchHz: 0, clarity: 0 };
  }

  // 3. Select a ~26ms analysis window from the newest samples so fast pitch glides stay coherent.
  const targetWindow = Math.max(512, Math.round(sampleRate * 0.026));
  const winLen = Math.min(n, targetWindow);
  let startOffset = n - winLen;

  // Copy & remove local DC mean for the autocorrelation window
  const buf = new Float32Array(winLen);
  let localMean = 0;
  for (let i = 0; i < winLen; i++) {
    localMean += timeDomainFloat32[startOffset + i];
  }
  localMean /= winLen;

  let localEnergy = 0;
  for (let i = 0; i < winLen; i++) {
    const v = timeDomainFloat32[startOffset + i] - localMean;
    buf[i] = v;
    localEnergy += v * v;
  }

  // If the trailing slice is unexpectedly silent compared to the frame, inspect the start slice
  if (localEnergy / winLen < rms * rms * 0.15 && startOffset > 0) {
    startOffset = 0;
    localMean = 0;
    for (let i = 0; i < winLen; i++) {
      localMean += timeDomainFloat32[i];
    }
    localMean /= winLen;
    localEnergy = 0;
    for (let i = 0; i < winLen; i++) {
      const v = timeDomainFloat32[i] - localMean;
      buf[i] = v;
      localEnergy += v * v;
    }
  }

  if (localEnergy < 1e-8) {
    return { rms, zcr, pitchHz: 0, clarity: 0 };
  }

  // Lag bounds for 130 Hz – 1200 Hz
  const minLag = Math.max(2, Math.floor(sampleRate / MAX_PITCH_HZ));
  const maxLag = Math.min(Math.floor(winLen * 0.6), Math.ceil(sampleRate / MIN_PITCH_HZ));

  if (maxLag <= minLag + 2) {
    return { rms, zcr, pitchHz: 0, clarity: 0 };
  }

  // Prefix sum of squares for O(1) sliding window energy norms
  const prefixSq = new Float64Array(winLen + 1);
  for (let i = 0; i < winLen; i++) {
    prefixSq[i + 1] = prefixSq[i] + buf[i] * buf[i];
  }

  // Compute normalized autocorrelation over [minLag - 1, maxLag + 1]
  const lagStart = Math.max(1, minLag - 1);
  const lagEnd = Math.min(winLen - 4, maxLag + 1);
  const corrLen = lagEnd - lagStart + 1;
  const corr = new Float32Array(corrLen);

  for (let lag = lagStart; lag <= lagEnd; lag++) {
    const overlap = winLen - lag;
    let dot = 0;
    for (let i = 0; i < overlap; i++) {
      dot += buf[i] * buf[i + lag];
    }
    const e1 = prefixSq[overlap];
    const e2 = prefixSq[winLen] - prefixSq[lag];
    const denom = Math.sqrt(e1 * e2);
    corr[lag - lagStart] = denom > 1e-12 ? dot / denom : 0;
  }

  // Collect positive local maxima (strictly rejecting the lag-0 descending lobe)
  const peaks = [];
  let maxPeakVal = 0;

  for (let lag = minLag; lag <= maxLag; lag++) {
    const idx = lag - lagStart;
    const prevVal = corr[idx - 1];
    const curVal = corr[idx];
    const nextVal = corr[idx + 1];

    if (curVal > 0 && curVal > prevVal && curVal >= nextVal) {
      peaks.push({ lag, idx, val: curVal });
      if (curVal > maxPeakVal) {
        maxPeakVal = curVal;
      }
    }
  }

  if (peaks.length === 0 || maxPeakVal <= 0.05) {
    return { rms, zcr, pitchHz: 0, clarity: clamp(maxPeakVal, 0, 1) };
  }

  // MPM key-maximum rule: choose the earliest peak reaching >= 88% of the global maximum
  // to avoid octave-down (2*T0) ambiguity while rejecting weak harmonic ripples.
  const threshold = maxPeakVal * 0.88;
  let chosen = peaks[0];
  for (let i = 0; i < peaks.length; i++) {
    if (peaks[i].val >= threshold) {
      chosen = peaks[i];
      break;
    }
  }

  // Parabolic interpolation for sub-sample pitch precision
  const left = corr[chosen.idx - 1];
  const center = corr[chosen.idx];
  const right = corr[chosen.idx + 1];
  const denom = 2 * (left - 2 * center + right);
  let refinedLag = chosen.lag;
  if (Math.abs(denom) > 1e-9) {
    const shift = clamp((left - right) / denom, -0.5, 0.5);
    refinedLag = chosen.lag + shift;
  }

  const clarity = clamp(chosen.val, 0, 1);
  const rawPitch = refinedLag > 0 ? sampleRate / refinedLag : 0;
  const pitchHz =
    clarity >= 0.2 && rawPitch >= MIN_PITCH_HZ * 0.95 && rawPitch <= MAX_PITCH_HZ * 1.05
      ? rawPitch
      : 0;

  return {
    rms,
    zcr,
    pitchHz,
    clarity,
  };
}

/**
 * Compute spectral features from FFT magnitude data (`Uint8Array` 0..255 or `Float32Array`).
 *
 * @param {Uint8Array | Float32Array | number[]} freqData
 * @param {number} [sampleRate=48000]
 * @param {number} [fftSize]
 * @returns {{ centroidHz: number, midEnergyRatio: number, tonalRatio: number, bandLow: number, bandMid: number, bandHigh: number }}
 */
export function computeSpectralFeatures(freqData, sampleRate = 48000, fftSize) {
  if (!freqData || freqData.length < 4 || !sampleRate || sampleRate <= 0) {
    return {
      centroidHz: 0,
      midEnergyRatio: 0,
      tonalRatio: 0,
      bandLow: 0,
      bandMid: 0,
      bandHigh: 0,
    };
  }

  const binCount = freqData.length;
  const resolvedFftSize = fftSize && fftSize > 0 ? fftSize : binCount * 2;
  const binHz = sampleRate / resolvedFftSize;

  // Detect whether Float32Array input is in dB (negative values from getFloatFrequencyData)
  const isByte = freqData instanceof Uint8Array;
  let isDecibels = false;
  if (!isByte) {
    let negCount = 0;
    const probeLen = Math.min(binCount, 64);
    for (let i = 0; i < probeLen; i++) {
      if (freqData[i] < 0) negCount++;
    }
    isDecibels = negCount > probeLen * 0.25;
  }

  let lowE = 0;
  let midE = 0;
  let highE = 0;
  let centroidNum = 0;
  let centroidDen = 0;

  // Collect vocal-band bin powers (150 Hz – 4500 Hz) for tonal concentration
  const vocalPowers = [];
  let vocalTotalPower = 0;

  for (let i = 1; i < binCount; i++) {
    const freq = i * binHz;
    if (freq < 60) continue;

    let power;
    const raw = freqData[i];
    if (!Number.isFinite(raw)) {
      power = 0;
    } else if (isByte) {
      if (raw <= 0) {
        power = 0;
      } else {
        // Invert Web Audio getByteFrequencyData mapping (-100 dB .. -30 dB -> 0 .. 255) to linear power
        const db = -100 + (raw / 255) * 70;
        const amp = Math.pow(10, (db + 30) / 20);
        power = amp * amp;
      }
    } else if (isDecibels) {
      if (raw <= -120) {
        power = 0;
      } else {
        const amp = Math.pow(10, clamp(raw, -120, 0) / 20);
        power = amp * amp;
      }
    } else {
      const mag = raw > 0 ? raw : 0;
      power = mag * mag;
    }

    if (freq < 250) {
      lowE += power;
    } else if (freq <= 3200) {
      midE += power;
    } else {
      highE += power;
    }

    if (freq <= 8000) {
      centroidNum += freq * power;
      centroidDen += power;
    }

    if (freq >= 150 && freq <= 4500) {
      vocalPowers.push(power);
      vocalTotalPower += power;
    }
  }

  const totalE = lowE + midE + highE;
  if (totalE <= 1e-18) {
    return {
      centroidHz: 0,
      midEnergyRatio: 0,
      tonalRatio: 0,
      bandLow: 0,
      bandMid: 0,
      bandHigh: 0,
    };
  }

  const bandLow = lowE / totalE;
  const bandMid = midE / totalE;
  const bandHigh = highE / totalE;
  const centroidHz = centroidDen > 1e-18 ? centroidNum / centroidDen : 0;

  // Tonal peakiness via linear-power Spectral Flatness Measure (Wiener entropy) in the vocal band.
  // Remains high even when harmonic peaks glide across multiple FFT bins during a pitch-swept meow,
  // while staying near 0 for flat broadband noise and sharp percussive claps.
  let tonalRatio = 0;
  if (vocalPowers.length >= 4 && vocalTotalPower > 1e-18) {
    const meanPower = vocalTotalPower / vocalPowers.length;
    const floor = meanPower * 1e-4;
    let logSum = 0;
    for (let i = 0; i < vocalPowers.length; i++) {
      logSum += Math.log(vocalPowers[i] + floor);
    }
    const geomMean = Math.exp(logSum / vocalPowers.length);
    const sfm = geomMean / (meanPower + floor);
    // Exponentially distributed white-noise power has SFM ~= e^(-gamma) ~= 0.56; flat noise = 1.0.
    // Harmonic vocalizations (even gliding) have SFM in 0.001..0.28.
    tonalRatio = clamp((0.52 - sfm) / 0.45, 0, 1);
  }

  return {
    centroidHz,
    midEnergyRatio: bandMid,
    tonalRatio,
    bandLow,
    bandMid,
    bandHigh,
  };
}

const MEOW_TRANSCRIPT_RULES = [
  { regex: /\bm+e+o+w+s?\b/i, score: 1.0 },
  { regex: /\bm+[iy]+a+[ou]+w*s?\b/i, score: 0.98 },
  { regex: /\bm+e+y+o+w+s?\b/i, score: 0.96 },
  { regex: /\bm+e+w+s?\b/i, score: 0.95 },
  { regex: /\bm+e+a+w+s?\b/i, score: 0.95 },
  { regex: /\bm+i+e+w+s?\b/i, score: 0.94 },
  { regex: /\bm+[iy]+o+w+s?\b/i, score: 0.94 },
  { regex: /\bme[\s-]+ow+s?\b/i, score: 0.94 },
  { regex: /\bmi[\s-]+ow+s?\b/i, score: 0.92 },
  { regex: /\bn+y+a+n*s?\b/i, score: 0.92 },
  { regex: /\bm+e+o+s?\b/i, score: 0.9 },
  { regex: /\bm+a+o+w*s?\b/i, score: 0.9 },
  { regex: /\bm+o+w+s?\b/i, score: 0.86 },
  // Common Web Speech API near-misses for a quick human "meow"
  { regex: /\bme[\s-]+out\b/i, score: 0.78 },
  { regex: /\bme[\s-]+how\b/i, score: 0.76 },
  { regex: /\bme[\s-]+al\b/i, score: 0.75 },
];

/**
 * Fuzzy matches Web Speech API transcripts for human or cat meows.
 *
 * @param {string} text
 * @returns {{ matched: boolean, score: number, matchedToken: string | null }}
 */
export function matchMeowTranscript(text) {
  if (typeof text !== 'string') {
    return { matched: false, score: 0, matchedToken: null };
  }

  const normalized = text
    .toLowerCase()
    .replace(/[^a-z\s-]/g, ' ')
    .replace(/\s+/g, ' ')
    .trim();

  if (!normalized) {
    return { matched: false, score: 0, matchedToken: null };
  }

  let bestScore = 0;
  let bestToken = null;

  for (let i = 0; i < MEOW_TRANSCRIPT_RULES.length; i++) {
    const rule = MEOW_TRANSCRIPT_RULES[i];
    const match = normalized.match(rule.regex);
    if (match && rule.score > bestScore) {
      bestScore = rule.score;
      bestToken = match[0];
    }
  }

  if (bestScore > 0) {
    return {
      matched: true,
      score: bestScore,
      matchedToken: bestToken,
    };
  }

  return { matched: false, score: 0, matchedToken: null };
}

function percentileSorted(sorted, q) {
  if (sorted.length === 0) return 0;
  if (sorted.length === 1) return sorted[0];
  const idx = clamp(q * (sorted.length - 1), 0, sorted.length - 1);
  const lo = Math.floor(idx);
  const hi = Math.ceil(idx);
  const frac = idx - lo;
  return sorted[lo] * (1 - frac) + sorted[hi] * frac;
}

function quickRms(timeDomain) {
  if (!timeDomain || timeDomain.length === 0) return 0;
  let sumSq = 0;
  for (let i = 0; i < timeDomain.length; i++) {
    const v = timeDomain[i];
    sumSq += v * v;
  }
  return Math.sqrt(sumSq / timeDomain.length);
}

/**
 * Real-time acoustic + speech-boost meow detector with anti-feedback gating
 * and percussive/noise rejection.
 */
export class MeowDetector {
  constructor(options = {}) {
    const initialPreset = options.sensitivity || DEFAULT_CONFIG.meowSensitivity;
    this._preset = MEOW_PRESETS[initialPreset] || MEOW_PRESETS[MEOW_SENSITIVITY_MODES.SMART];
    this._refractoryOverrideMs =
      typeof options.refractoryMs === 'number' && options.refractoryMs >= 0
        ? options.refractoryMs
        : null;

    this._noiseFloorRms = 0.008;
    this._segment = null;
    this._refractoryUntilMs = -Infinity;
    this._lastVoicedAtMs = -Infinity;
    this._lastPeakPitchHz = 0;
    this._lastConfidence = 0;
    this._isGated = false;
    this._smoothedConfidence = 0;
  }

  getPreset() {
    return this._preset;
  }

  setSensitivity(preset) {
    if (preset && MEOW_PRESETS[preset]) {
      this._preset = MEOW_PRESETS[preset];
    } else {
      this._preset = MEOW_PRESETS[MEOW_SENSITIVITY_MODES.SMART];
    }
  }

  clearActiveSegment() {
    this._segment = null;
    this._smoothedConfidence = 0;
  }

  reset() {
    this._noiseFloorRms = 0.008;
    this._segment = null;
    this._refractoryUntilMs = -Infinity;
    this._lastVoicedAtMs = -Infinity;
    this._lastPeakPitchHz = 0;
    this._lastConfidence = 0;
    this._isGated = false;
    this._smoothedConfidence = 0;
  }

  _getRefractoryMs() {
    return this._refractoryOverrideMs !== null
      ? this._refractoryOverrideMs
      : this._preset.refractoryMs;
  }

  /**
   * Process one real-time audio analysis frame.
   *
   * @param {{
   *   timeDomain: Float32Array | number[],
   *   freqData?: Uint8Array | Float32Array | number[] | null,
   *   sampleRate?: number,
   *   timestampMs?: number,
   *   gated?: boolean,
   *   fftSize?: number,
   * }} frame
   */
  processFrame({
    timeDomain,
    freqData = null,
    sampleRate = 48000,
    timestampMs = Date.now(),
    gated = false,
    fftSize,
  } = {}) {
    this._isGated = Boolean(gated);

    // CRITICAL ANTI-FEEDBACK RULE: gated frames immediately clear vocal state and never trigger.
    if (gated) {
      const rms = quickRms(timeDomain);
      this._segment = null;
      this._smoothedConfidence = 0;
      return {
        meowDetected: false,
        meowEvent: null,
        confidence: 0,
        rms,
        pitchHz: 0,
        voiced: false,
        reason: 'gated',
      };
    }

    const preset = this._preset;
    const pitchInfo = estimatePitchHz(timeDomain, sampleRate);
    const { rms, zcr, pitchHz, clarity } = pitchInfo;

    const resolvedFftSize =
      fftSize || (freqData ? freqData.length * 2 : timeDomain ? timeDomain.length : 2048);
    const hasSpectrum = Boolean(freqData && freqData.length >= 4);
    const spec = hasSpectrum
      ? computeSpectralFeatures(freqData, sampleRate, resolvedFftSize)
      : {
          centroidHz: pitchHz * 2,
          midEnergyRatio: 0.7,
          tonalRatio: clarity,
          bandLow: 0.15,
          bandMid: 0.7,
          bandHigh: 0.15,
        };

    const rmsThreshold = Math.max(preset.minRms, this._noiseFloorRms * preset.noiseFloorMultiplier);
    const loudEnough = rms >= rmsThreshold;
    const harmonicEnough = clarity >= preset.minClarity && zcr <= preset.maxZcr;
    const pitchInRange = pitchHz >= preset.minPitchHz && pitchHz <= preset.maxPitchHz;
    const spectralOk =
      !hasSpectrum ||
      (spec.midEnergyRatio >= preset.minMidEnergyRatio && spec.tonalRatio >= preset.minTonalRatio);

    const voiced = loudEnough && harmonicEnough && pitchInRange && spectralOk;

    // Adapt background noise floor only on non-voiced frames so a loud meow does not raise it.
    if (!voiced) {
      if (rms < this._noiseFloorRms) {
        this._noiseFloorRms = this._noiseFloorRms * 0.85 + rms * 0.15;
      } else if (rms < this._noiseFloorRms * 2.5 || clarity < 0.25) {
        this._noiseFloorRms = this._noiseFloorRms * 0.96 + rms * 0.04;
      }
      this._noiseFloorRms = clamp(this._noiseFloorRms, 0.003, 0.075);
    }

    if (!voiced) {
      let reason = 'silence';
      if (loudEnough) {
        if (zcr > preset.maxZcr || clarity < preset.minClarity) {
          reason = 'unvoiced_noise';
        } else if (!pitchInRange) {
          reason = 'pitch_out_of_range';
        } else {
          reason = 'non_vocal_spectrum';
        }
      }

      if (this._segment && timestampMs - this._segment.lastVoicedAtMs > preset.maxGapMs) {
        this._segment = null;
      }

      this._smoothedConfidence = Math.max(0, this._smoothedConfidence * 0.72 - 0.02);

      return {
        meowDetected: false,
        meowEvent: null,
        confidence: Number(this._smoothedConfidence.toFixed(3)),
        rms,
        pitchHz,
        voiced: false,
        reason,
      };
    }

    // Voiced vocal frame: create or extend active segment
    this._lastVoicedAtMs = timestampMs;

    if (!this._segment || timestampMs - this._segment.lastVoicedAtMs > preset.maxGapMs) {
      this._segment = {
        startMs: timestampMs,
        lastVoicedAtMs: timestampMs,
        triggered: false,
        peakPitchHz: pitchHz,
        frames: [],
      };
    } else {
      this._segment.lastVoicedAtMs = timestampMs;
      if (pitchHz > this._segment.peakPitchHz) {
        this._segment.peakPitchHz = pitchHz;
      }
    }

    const seg = this._segment;
    seg.frames.push({
      timestampMs,
      rms,
      pitchHz,
      clarity,
      centroidHz: spec.centroidHz,
      midEnergyRatio: spec.midEnergyRatio,
      tonalRatio: spec.tonalRatio,
    });
    if (seg.frames.length > 80) {
      seg.frames.shift();
    }

    this._lastPeakPitchHz = seg.peakPitchHz;

    // Already triggered on this continuous vocalization -> prevent multi-triggering on long meows
    if (seg.triggered) {
      this._smoothedConfidence = Math.max(this._smoothedConfidence * 0.88, 0.25);
      return {
        meowDetected: false,
        meowEvent: null,
        confidence: Number(this._smoothedConfidence.toFixed(3)),
        rms,
        pitchHz,
        voiced: true,
        reason: 'segment_already_triggered',
      };
    }

    const durationMs = Math.max(0, timestampMs - seg.startMs);
    const frameCount = seg.frames.length;

    // Aggregate acoustic features across the voiced segment
    let sumClarity = 0;
    let sumMid = 0;
    let sumTonal = 0;
    const pitches = new Array(frameCount);
    const centroids = new Array(frameCount);

    for (let i = 0; i < frameCount; i++) {
      const f = seg.frames[i];
      sumClarity += f.clarity;
      sumMid += f.midEnergyRatio;
      sumTonal += f.tonalRatio;
      pitches[i] = f.pitchHz;
      centroids[i] = f.centroidHz;
    }

    const avgClarity = sumClarity / frameCount;
    const avgMid = sumMid / frameCount;
    const avgTonal = sumTonal / frameCount;

    // Contour modulation (pitch glissando/arch in semitones + spectral centroid shift)
    const sortedPitches = pitches.slice().sort((a, b) => a - b);
    const pLow = percentileSorted(sortedPitches, 0.1);
    const pHigh = percentileSorted(sortedPitches, 0.9);
    const pitchRangeSemitones = pLow > 0 ? 12 * Math.log2(pHigh / pLow) : 0;

    const sortedCentroids = centroids.slice().sort((a, b) => a - b);
    const cLow = percentileSorted(sortedCentroids, 0.1);
    const cHigh = percentileSorted(sortedCentroids, 0.9);
    const cMean =
      sortedCentroids.reduce((acc, v) => acc + v, 0) / Math.max(1, sortedCentroids.length);
    const centroidShiftRatio = cMean > 0 ? (cHigh - cLow) / Math.max(250, cMean) : 0;

    const pitchModScore = clamp(pitchRangeSemitones / 3.8, 0, 1);
    const centroidModScore = clamp(centroidShiftRatio / 0.28, 0, 1);
    const contourScore = clamp(
      Math.max(pitchModScore, centroidModScore, 0.65 * pitchModScore + 0.55 * centroidModScore),
      0,
      1,
    );

    const durationScore = clamp(durationMs / (preset.minDurationMs * 1.1), 0, 1);
    const harmonicScore = clamp((avgClarity - 0.25) / 0.55, 0, 1);
    const spectralScore = clamp(
      0.55 * clamp((avgMid - 0.28) / 0.5, 0, 1) + 0.45 * clamp((avgTonal - 0.15) / 0.6, 0, 1),
      0,
      1,
    );

    let confidence;
    if (preset.name === MEOW_SENSITIVITY_MODES.FORGIVING) {
      confidence = clamp(
        0.4 * durationScore +
          0.35 * harmonicScore +
          0.25 * spectralScore +
          0.08 * contourScore,
        0,
        1,
      );
    } else if (preset.name === MEOW_SENSITIVITY_MODES.STRICT) {
      confidence = clamp(
        0.2 * durationScore +
          0.25 * harmonicScore +
          0.2 * spectralScore +
          0.35 * contourScore,
        0,
        1,
      );
    } else {
      confidence = clamp(
        0.25 * durationScore +
          0.28 * harmonicScore +
          0.22 * spectralScore +
          0.25 * contourScore,
        0,
        1,
      );
    }

    this._lastConfidence = confidence;
    this._smoothedConfidence = Math.max(
      confidence,
      this._smoothedConfidence * 0.55 + confidence * 0.45,
    );

    // Check refractory window
    if (timestampMs < this._refractoryUntilMs) {
      return {
        meowDetected: false,
        meowEvent: null,
        confidence: Number(this._smoothedConfidence.toFixed(3)),
        rms,
        pitchHz,
        voiced: true,
        reason: 'refractory',
      };
    }

    // Must be sustained long enough to reject brief percussive claps/clicks
    if (durationMs < preset.minDurationMs || frameCount < preset.minVoicedFrames) {
      return {
        meowDetected: false,
        meowEvent: null,
        confidence: Number(this._smoothedConfidence.toFixed(3)),
        rms,
        pitchHz,
        voiced: true,
        reason: 'sustaining',
      };
    }

    if (contourScore < preset.minContourScore) {
      return {
        meowDetected: false,
        meowEvent: null,
        confidence: Number(this._smoothedConfidence.toFixed(3)),
        rms,
        pitchHz,
        voiced: true,
        reason: 'low_contour_modulation',
      };
    }

    if (confidence < preset.triggerConfidence) {
      return {
        meowDetected: false,
        meowEvent: null,
        confidence: Number(this._smoothedConfidence.toFixed(3)),
        rms,
        pitchHz,
        voiced: true,
        reason: 'below_confidence',
      };
    }

    // Confirmed meow!
    seg.triggered = true;
    this._refractoryUntilMs = timestampMs + this._getRefractoryMs();

    const meowEvent = {
      timestampMs,
      confidence: Number(confidence.toFixed(3)),
      source: 'acoustic',
      peakPitchHz: Math.round(seg.peakPitchHz),
      durationMs: Math.round(durationMs),
      transcript: null,
    };

    return {
      meowDetected: true,
      meowEvent,
      confidence: meowEvent.confidence,
      rms,
      pitchHz,
      voiced: true,
      reason: 'acoustic_meow',
    };
  }

  /**
   * Process a Web Speech API transcript for instant speech-boost meow detection.
   *
   * @param {string} text
   * @param {number} [timestampMs=Date.now()]
   * @param {boolean} [isFinal=false]
   * @param {{ gated?: boolean }} [options]
   */
  processTranscript(text, timestampMs = Date.now(), isFinal = false, options = {}) {
    const gated = Boolean(options.gated ?? this._isGated);
    const match = matchMeowTranscript(text);

    if (gated) {
      return {
        meowDetected: false,
        meowEvent: null,
        matched: false,
        score: 0,
        matchedToken: null,
        isFinal: Boolean(isFinal),
        reason: 'gated',
      };
    }

    if (!match.matched) {
      return {
        meowDetected: false,
        meowEvent: null,
        matched: false,
        score: 0,
        matchedToken: null,
        isFinal: Boolean(isFinal),
        reason: 'no_match',
      };
    }

    if (timestampMs < this._refractoryUntilMs) {
      return {
        meowDetected: false,
        meowEvent: null,
        matched: true,
        score: match.score,
        matchedToken: match.matchedToken,
        isFinal: Boolean(isFinal),
        reason: 'refractory',
      };
    }

    const recentVocal =
      this._segment !== null || timestampMs - this._lastVoicedAtMs <= 1600;

    // Near-misses (e.g., "me out") require recent vocal activity in smart/strict modes
    if (match.score < 0.85 && this._preset.nearMissRequiresVoice && !recentVocal) {
      return {
        meowDetected: false,
        meowEvent: null,
        matched: true,
        score: match.score,
        matchedToken: match.matchedToken,
        isFinal: Boolean(isFinal),
        reason: 'near_miss_no_voice',
      };
    }

    if (this._segment) {
      this._segment.triggered = true;
    }
    this._refractoryUntilMs = timestampMs + this._getRefractoryMs();

    const source = recentVocal ? 'hybrid' : 'speech';
    const confidence = Number(
      clamp(Math.max(match.score, recentVocal ? this._lastConfidence : 0), 0, 1).toFixed(3),
    );
    const durationMs = this._segment
      ? Math.round(Math.max(0, timestampMs - this._segment.startMs))
      : 0;

    const meowEvent = {
      timestampMs,
      confidence,
      source,
      peakPitchHz: recentVocal ? Math.round(this._lastPeakPitchHz) : 0,
      durationMs,
      transcript: typeof text === 'string' ? text.trim() : null,
    };

    return {
      meowDetected: true,
      meowEvent,
      matched: true,
      score: match.score,
      matchedToken: match.matchedToken,
      isFinal: Boolean(isFinal),
      reason: source === 'hybrid' ? 'speech_hybrid' : 'speech_match',
    };
  }
}
