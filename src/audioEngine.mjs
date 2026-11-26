/**
 * Browser Web Audio Engine: Real-Time Mic Capture, Parallel Speech Boost,
 * Sci-Fi Audio Cues, Anti-Feedback Gating, and Emergency Siren Synthesizer.
 */

import { DEFAULT_CONFIG, MEOW_SENSITIVITY_MODES } from './contracts.mjs';
import { MeowDetector, matchMeowTranscript } from './meowAnalyzer.mjs';

const FFT_SIZE = 2048;
const ANALYSER_SMOOTHING = 0.45;
const SIREN_TAIL_GATE_MS = 180;
const SIMULATED_MEOW_GATE_MS = 280;
const SIREN_MAX_GAIN = 0.46;

function clamp(v, min, max) {
  return v < min ? min : v > max ? max : v;
}

function createSoftClipCurve(drive = 2.4, samples = 256) {
  const curve = new Float32Array(samples);
  for (let i = 0; i < samples; i++) {
    const x = (i * 2) / (samples - 1) - 1;
    curve[i] = Math.tanh(x * drive);
  }
  return curve;
}

function countMeowTokens(text) {
  if (typeof text !== 'string') return 0;
  const normalized = text
    .toLowerCase()
    .replace(/[^a-z\s-]/g, ' ')
    .replace(/\s+/g, ' ')
    .trim();
  if (!normalized) return 0;
  const matches = normalized.match(
    /\b(?:m+e+o+w+s?|m+[iy]+a+[ou]+w*s?|m+e+y+o+w+s?|m+e+w+s?|m+e+a+w+s?|m+i+e+w+s?|m+[iy]+o+w+s?|me[\s-]+ow+s?|mi[\s-]+ow+s?|n+y+a+n*s?|m+e+o+s?|m+a+o+w*s?|m+o+w+s?|me[\s-]+out|me[\s-]+how|me[\s-]+al)\b/gi,
  );
  return matches ? matches.length : 0;
}

export class AudioEngine {
  constructor({ onTelemetry, onMeow, onTranscript, onStatus, config = {} } = {}) {
    this._onTelemetry = typeof onTelemetry === 'function' ? onTelemetry : null;
    this._onMeow = typeof onMeow === 'function' ? onMeow : null;
    this._onTranscript = typeof onTranscript === 'function' ? onTranscript : null;
    this._onStatus = typeof onStatus === 'function' ? onStatus : null;

    this.config = {
      ...DEFAULT_CONFIG,
      ...config,
    };

    this._detector = new MeowDetector({
      sensitivity: this.config.meowSensitivity,
    });

    this._ctx = null;
    this._masterGain = null;
    this._softClipCurve = createSoftClipCurve();

    // Mic capture nodes & reusable buffers
    this._stream = null;
    this._sourceNode = null;
    this._analyser = null;
    this._timeDomain = new Float32Array(FFT_SIZE);
    this._freqData = new Uint8Array(FFT_SIZE / 2);

    // Speech recognition state
    this._recognition = null;
    this._speechRestartTimer = null;
    this._speechFatalError = false;
    this._speechResultCounts = new Map();

    // Siren graph nodes
    this._sirenNodes = null;
    this._sirenStopTimer = null;

    // Runtime flags
    this._running = false;
    this._micActive = false;
    this._speechActive = false;
    this._sirenActive = false;
    this._muted = false;
    this._sirenVolume = clamp(
      typeof this.config.sirenVolume === 'number' ? this.config.sirenVolume : DEFAULT_CONFIG.sirenVolume,
      0,
      1,
    );
    this._enableSpeechBoost = Boolean(this.config.enableSpeechBoost);
    this._gateUntilMs = 0;

    // Animation loop & demo telemetry pulse
    this._rafId = null;
    this._simPulseStartMs = 0;
    this._simPulseEndMs = 0;
  }

  _emitStatus(stage, message, error = null) {
    if (this._onStatus) {
      try {
        this._onStatus({ stage, message, error });
      } catch {
        // Never allow UI listener errors to break audio engine loop
      }
    }
  }

  _isGated(nowMs = Date.now()) {
    return this._sirenActive || nowMs < this._gateUntilMs;
  }

  _gateFor(durationMs) {
    const target = Date.now() + Math.max(0, durationMs);
    if (target > this._gateUntilMs) {
      this._gateUntilMs = target;
    }
    this._detector.clearActiveSegment();
  }

  _ensureAudioContext() {
    if (this._ctx && this._ctx.state !== 'closed') {
      if (this._ctx.state === 'suspended') {
        this._ctx.resume().catch(() => {});
      }
      return this._ctx;
    }

    const AudioCtx =
      typeof globalThis !== 'undefined'
        ? globalThis.AudioContext || globalThis.webkitAudioContext
        : null;
    if (!AudioCtx) {
      return null;
    }

    try {
      this._ctx = new AudioCtx();
      this._masterGain = this._ctx.createGain();
      this._masterGain.gain.setValueAtTime(this._muted ? 0 : 1, this._ctx.currentTime);
      this._masterGain.connect(this._ctx.destination);

      if (this._ctx.state === 'suspended') {
        this._ctx.resume().catch(() => {});
      }
      return this._ctx;
    } catch (err) {
      this._emitStatus('audio_context_error', 'Web Audio context unavailable', err);
      return null;
    }
  }

  async _resumeAudioContext() {
    const ctx = this._ensureAudioContext();
    if (!ctx) return null;
    if (ctx.state === 'suspended') {
      try {
        await ctx.resume();
      } catch {
        // Browser autoplay policy may defer resume until a user gesture
      }
    }
    return ctx;
  }

  _teardownMic() {
    if (this._sourceNode) {
      try {
        this._sourceNode.disconnect();
      } catch {
        // ignore
      }
      this._sourceNode = null;
    }
    if (this._analyser) {
      try {
        this._analyser.disconnect();
      } catch {
        // ignore
      }
      this._analyser = null;
    }
    if (this._stream) {
      try {
        for (const track of this._stream.getTracks()) {
          track.stop();
        }
      } catch {
        // ignore
      }
      this._stream = null;
    }
    this._micActive = false;
  }

  _stopSpeechRecognition() {
    if (this._speechRestartTimer !== null) {
      clearTimeout(this._speechRestartTimer);
      this._speechRestartTimer = null;
    }
    if (this._recognition) {
      const rec = this._recognition;
      this._recognition = null;
      rec.onresult = null;
      rec.onerror = null;
      rec.onend = null;
      rec.onstart = null;
      try {
        rec.abort();
      } catch {
        try {
          rec.stop();
        } catch {
          // ignore
        }
      }
    }
    this._speechResultCounts.clear();
    this._speechActive = false;
  }

  _startSpeechRecognition() {
    this._stopSpeechRecognition();
    this._speechFatalError = false;

    if (!this._enableSpeechBoost || !this._micActive || !this._running) {
      return false;
    }

    const SpeechRec =
      typeof globalThis !== 'undefined'
        ? globalThis.SpeechRecognition || globalThis.webkitSpeechRecognition
        : null;

    if (!SpeechRec) {
      this._speechActive = false;
      this._emitStatus(
        'speech_unsupported',
        'Web Speech API unavailable; using real-time acoustic meow detector',
        null,
      );
      return false;
    }

    try {
      const recognition = new SpeechRec();
      recognition.continuous = true;
      recognition.interimResults = true;
      recognition.maxAlternatives = 3;
      recognition.lang = 'en-US';

      recognition.onstart = () => {
        if (this._recognition === recognition) {
          this._speechActive = true;
          this._speechResultCounts.clear();
          this._emitStatus('speech_ready', 'Speech meow boost active', null);
        }
      };

      recognition.onresult = (event) => {
        if (!this._running || this._recognition !== recognition) return;

        const nowMs = Date.now();
        // CRITICAL ANTI-FEEDBACK RULE: ignore all speech matches while siren/cue is gated!
        if (this._isGated(nowMs)) {
          return;
        }

        const startIdx = typeof event.resultIndex === 'number' ? event.resultIndex : 0;
        for (let i = startIdx; i < event.results.length; i++) {
          const result = event.results[i];
          if (!result || result.length === 0) continue;

          const isFinal = Boolean(result.isFinal);
          let bestText = String(result[0]?.transcript || '').trim();
          let bestMatch = matchMeowTranscript(bestText);

          // Inspect alternative hypotheses in case Chrome put "meow" as alternative #2/#3
          for (let alt = 1; alt < result.length; alt++) {
            const altText = String(result[alt]?.transcript || '').trim();
            const altMatch = matchMeowTranscript(altText);
            if (altMatch.score > bestMatch.score) {
              bestMatch = altMatch;
              bestText = altText;
            }
          }

          if (!bestText) continue;

          const prevCount = this._speechResultCounts.get(i) || 0;
          const tokenCount = bestMatch.matched ? Math.max(1, countMeowTokens(bestText)) : 0;
          let emittedEvent = null;

          if (bestMatch.matched && tokenCount > prevCount) {
            const res = this._detector.processTranscript(bestText, nowMs, isFinal, {
              gated: false,
            });
            if (res.meowDetected && res.meowEvent) {
              this._speechResultCounts.set(i, tokenCount);
              emittedEvent = res.meowEvent;
            }
          }

          if (this._onTranscript) {
            try {
              this._onTranscript({
                text: bestText,
                isFinal,
                matched: bestMatch.matched,
                timestampMs: nowMs,
              });
            } catch {
              // ignore UI errors
            }
          }

          if (emittedEvent && this._onMeow) {
            try {
              this._onMeow(emittedEvent);
            } catch {
              // ignore UI errors
            }
          }
        }
      };

      recognition.onerror = (event) => {
        const errCode = event?.error || 'unknown';
        if (errCode === 'not-allowed' || errCode === 'service-not-allowed') {
          this._speechFatalError = true;
          this._speechActive = false;
          this._emitStatus(
            'speech_denied',
            'Speech boost permission denied; acoustic meow detector remains active',
            errCode,
          );
        } else if (errCode !== 'no-speech' && errCode !== 'aborted') {
          this._emitStatus('speech_warning', `Speech boost hiccup (${errCode}); retrying`, errCode);
        }
      };

      recognition.onend = () => {
        if (this._recognition !== recognition) return;
        this._speechActive = false;
        if (
          this._running &&
          this._micActive &&
          this._enableSpeechBoost &&
          !this._speechFatalError
        ) {
          this._speechRestartTimer = setTimeout(() => {
            this._speechRestartTimer = null;
            if (
              this._running &&
              this._micActive &&
              this._enableSpeechBoost &&
              !this._speechFatalError &&
              this._recognition === recognition
            ) {
              try {
                recognition.start();
              } catch {
                // Retry fresh instance if browser invalidated the old one
                this._startSpeechRecognition();
              }
            }
          }, 260);
        }
      };

      this._recognition = recognition;
      recognition.start();
      this._speechActive = true;
      return true;
    } catch (err) {
      this._recognition = null;
      this._speechActive = false;
      this._emitStatus(
        'speech_error',
        'Could not start speech boost; acoustic meow detector active',
        err,
      );
      return false;
    }
  }

  _startLoop() {
    if (this._rafId !== null) return;

    const raf =
      typeof globalThis !== 'undefined' && typeof globalThis.requestAnimationFrame === 'function'
        ? globalThis.requestAnimationFrame.bind(globalThis)
        : (fn) => setTimeout(fn, 16);

    const step = () => {
      if (!this._running) {
        this._rafId = null;
        return;
      }

      const nowMs = Date.now();
      const gated = this._isGated(nowMs);

      if (this._micActive && this._analyser && this._ctx) {
        this._analyser.getFloatTimeDomainData(this._timeDomain);
        this._analyser.getByteFrequencyData(this._freqData);

        const result = this._detector.processFrame({
          timeDomain: this._timeDomain,
          freqData: this._freqData,
          sampleRate: this._ctx.sampleRate || 48000,
          timestampMs: nowMs,
          gated,
          fftSize: this._analyser.fftSize,
        });

        if (result.meowDetected && result.meowEvent && !gated && this._onMeow) {
          try {
            this._onMeow(result.meowEvent);
          } catch {
            // ignore UI errors
          }
        }

        if (this._onTelemetry) {
          try {
            this._onTelemetry({
              rms: result.rms,
              confidence: result.confidence,
              pitchHz: result.pitchHz,
              voiced: result.voiced,
              waveform: this._timeDomain,
              spectrum: this._freqData,
              micActive: this._micActive,
              speechActive: this._speechActive,
              sirenActive: this._sirenActive,
              muted: this._muted,
              gated,
              reason: result.reason,
            });
          } catch {
            // ignore UI errors
          }
        }
      } else if (this._onTelemetry) {
        // Demo / mic-less telemetry (with animated pulse during simulated meows)
        const pulseActive = nowMs < this._simPulseEndMs && !this._sirenActive;
        let rms = 0;
        let confidence = 0;
        let pitchHz = 0;
        let voiced = false;
        let reason = gated ? 'gated' : 'mic_inactive';

        if (pulseActive) {
          const t = clamp(
            (nowMs - this._simPulseStartMs) / Math.max(1, this._simPulseEndMs - this._simPulseStartMs),
            0,
            1,
          );
          const env = Math.sin(Math.PI * t);
          pitchHz = Math.round(460 + 180 * Math.sin(Math.PI * t) - 110 * t);
          rms = 0.24 * env;
          confidence = Number((0.98 * env).toFixed(3));
          voiced = true;
          reason = 'simulated_meow';

          const phaseBase = nowMs * 0.04;
          for (let i = 0; i < this._timeDomain.length; i++) {
            const p = phaseBase + (i / this._timeDomain.length) * Math.PI * 16;
            this._timeDomain[i] =
              env * (0.55 * Math.sin(p) + 0.28 * Math.sin(2 * p) + 0.14 * Math.sin(3 * p));
          }
          this._freqData.fill(4);
          const peakBin = clamp(Math.round((pitchHz / 24000) * this._freqData.length), 4, 200);
          for (let h = 1; h <= 4; h++) {
            const center = peakBin * h;
            const amp = Math.round((230 / h) * env);
            for (let d = -3; d <= 3; d++) {
              const idx = center + d;
              if (idx >= 0 && idx < this._freqData.length) {
                this._freqData[idx] = Math.max(
                  this._freqData[idx],
                  Math.round(amp * Math.exp(-(d * d) / 4)),
                );
              }
            }
          }
        } else {
          this._timeDomain.fill(0);
          this._freqData.fill(0);
        }

        try {
          this._onTelemetry({
            rms,
            confidence,
            pitchHz,
            voiced,
            waveform: this._timeDomain,
            spectrum: this._freqData,
            micActive: false,
            speechActive: false,
            sirenActive: this._sirenActive,
            muted: this._muted,
            gated,
            reason,
          });
        } catch {
          // ignore UI errors
        }
      }

      if (this._running) {
        this._rafId = raf(step);
      }
    };

    this._rafId = raf(step);
  }

  _stopLoop() {
    if (this._rafId !== null) {
      if (typeof globalThis !== 'undefined' && typeof globalThis.cancelAnimationFrame === 'function') {
        globalThis.cancelAnimationFrame(this._rafId);
      } else {
        clearTimeout(this._rafId);
      }
      this._rafId = null;
    }
  }

  async start({ enableMic = true } = {}) {
    const ctx = await this._resumeAudioContext();
    this._running = true;
    this._detector.reset();

    if (!enableMic) {
      this._stopSpeechRecognition();
      this._teardownMic();
      this._startLoop();
      this._emitStatus('audio_ready', 'Audio cues & siren synthesizer ready (mic off)', null);
      return {
        ok: true,
        micActive: false,
        speechActive: false,
      };
    }

    // If mic is already active, ensure loop & speech state are aligned
    if (this._micActive && this._stream && this._analyser) {
      if (this._enableSpeechBoost && !this._speechActive) {
        this._startSpeechRecognition();
      }
      this._startLoop();
      return {
        ok: true,
        micActive: true,
        speechActive: this._speechActive,
      };
    }

    let micError = null;
    const mediaDevices =
      typeof globalThis !== 'undefined' ? globalThis.navigator?.mediaDevices : null;

    if (!mediaDevices || typeof mediaDevices.getUserMedia !== 'function') {
      micError = 'Microphone API (getUserMedia) is unavailable in this browser/context';
      this._emitStatus('mic_unavailable', micError, new Error(micError));
      this._startLoop();
      return {
        ok: false,
        micActive: false,
        speechActive: false,
        error: micError,
      };
    }

    try {
      const stream = await mediaDevices.getUserMedia({
        audio: {
          echoCancellation: true,
          noiseSuppression: true,
          autoGainControl: true,
        },
        video: false,
      });

      // Guard against stop() being called while awaiting permission prompt
      if (!this._running) {
        for (const track of stream.getTracks()) {
          track.stop();
        }
        return {
          ok: false,
          micActive: false,
          speechActive: false,
          error: 'Audio engine stopped during microphone initialization',
        };
      }

      const activeCtx = ctx || (await this._resumeAudioContext());
      if (!activeCtx) {
        for (const track of stream.getTracks()) {
          track.stop();
        }
        micError = 'Web Audio AudioContext could not be created';
        this._emitStatus('audio_context_error', micError, new Error(micError));
        this._startLoop();
        return {
          ok: false,
          micActive: false,
          speechActive: false,
          error: micError,
        };
      }

      const source = activeCtx.createMediaStreamSource(stream);
      const analyser = activeCtx.createAnalyser();
      analyser.fftSize = FFT_SIZE;
      analyser.smoothingTimeConstant = ANALYSER_SMOOTHING;
      // Intentionally NOT connected to destination to prevent acoustic loopback!
      source.connect(analyser);

      this._stream = stream;
      this._sourceNode = source;
      this._analyser = analyser;
      this._timeDomain = new Float32Array(analyser.fftSize);
      this._freqData = new Uint8Array(analyser.frequencyBinCount);
      this._micActive = true;

      this._emitStatus('mic_ready', 'Microphone armed for real-time meow analysis', null);

      if (this._enableSpeechBoost) {
        this._startSpeechRecognition();
      }

      this._startLoop();

      return {
        ok: true,
        micActive: this._micActive,
        speechActive: this._speechActive,
      };
    } catch (err) {
      this._teardownMic();
      const message =
        err?.name === 'NotAllowedError'
          ? 'Microphone permission denied — siren/cues still available'
          : err?.name === 'NotFoundError'
            ? 'No microphone detected — siren/cues still available'
            : `Microphone error: ${err?.message || String(err)}`;
      this._emitStatus('mic_error', message, err);
      this._startLoop();
      return {
        ok: false,
        micActive: false,
        speechActive: false,
        error: message,
      };
    }
  }

  stop() {
    this._running = false;
    this._stopLoop();
    this.stopSiren();
    this._stopSpeechRecognition();
    this._teardownMic();
    this._detector.reset();
    this._simPulseStartMs = 0;
    this._simPulseEndMs = 0;

    if (this._sirenStopTimer !== null) {
      clearTimeout(this._sirenStopTimer);
      this._sirenStopTimer = null;
    }

    if (this._ctx) {
      const ctx = this._ctx;
      this._ctx = null;
      this._masterGain = null;
      if (ctx.state !== 'closed') {
        ctx.close().catch(() => {});
      }
    }

    this._emitStatus('stopped', 'Audio engine stopped', null);
  }

  setSensitivity(preset) {
    const valid = Object.values(MEOW_SENSITIVITY_MODES).includes(preset)
      ? preset
      : MEOW_SENSITIVITY_MODES.SMART;
    this.config.meowSensitivity = valid;
    this._detector.setSensitivity(valid);
  }

  setSpeechBoost(enabled) {
    this._enableSpeechBoost = Boolean(enabled);
    this.config.enableSpeechBoost = this._enableSpeechBoost;

    if (!this._running || !this._micActive) return;

    if (this._enableSpeechBoost) {
      this._startSpeechRecognition();
    } else {
      this._stopSpeechRecognition();
      this._emitStatus('speech_disabled', 'Speech boost disabled; acoustic detector active', null);
    }
  }

  setMuted(muted) {
    this._muted = Boolean(muted);
    if (this._ctx && this._masterGain && this._ctx.state !== 'closed') {
      const now = this._ctx.currentTime;
      try {
        this._masterGain.gain.cancelScheduledValues(now);
        this._masterGain.gain.setTargetAtTime(this._muted ? 0 : 1, now, 0.012);
      } catch {
        this._masterGain.gain.value = this._muted ? 0 : 1;
      }
    }
    if (this._sirenNodes && this._ctx && this._ctx.state !== 'closed') {
      const now = this._ctx.currentTime;
      const target = this._muted ? 0.0001 : Math.max(0.0001, this._sirenVolume * SIREN_MAX_GAIN);
      try {
        this._sirenNodes.sirenGain.gain.cancelScheduledValues(now);
        this._sirenNodes.sirenGain.gain.setTargetAtTime(target, now, 0.015);
      } catch {
        // ignore
      }
    }
  }

  setSirenVolume(vol) {
    const numeric = Number(vol);
    if (!Number.isFinite(numeric)) return;
    this._sirenVolume = clamp(numeric, 0, 1);
    this.config.sirenVolume = this._sirenVolume;

    if (this._sirenActive && this._sirenNodes && this._ctx && this._ctx.state !== 'closed') {
      const now = this._ctx.currentTime;
      const target = this._muted ? 0.0001 : Math.max(0.0001, this._sirenVolume * SIREN_MAX_GAIN);
      try {
        this._sirenNodes.sirenGain.gain.cancelScheduledValues(now);
        this._sirenNodes.sirenGain.gain.setTargetAtTime(target, now, 0.018);
      } catch {
        // ignore
      }
    }
  }

  /**
   * Short crisp sci-fi radar ping (~75ms) + mic cue gating.
   */
  triggerBlinkCue() {
    this._gateFor(this.config.cueGateMs ?? DEFAULT_CONFIG.cueGateMs);
    if (this._muted) return;

    const ctx = this._ensureAudioContext();
    if (!ctx || !this._masterGain) return;

    try {
      const now = ctx.currentTime;
      const osc = ctx.createOscillator();
      const harm = ctx.createOscillator();
      const gain = ctx.createGain();
      const harmGain = ctx.createGain();

      osc.type = 'sine';
      osc.frequency.setValueAtTime(1120, now);
      osc.frequency.exponentialRampToValueAtTime(1480, now + 0.068);

      harm.type = 'triangle';
      harm.frequency.setValueAtTime(2240, now);
      harm.frequency.exponentialRampToValueAtTime(2960, now + 0.068);
      harmGain.gain.setValueAtTime(0.22, now);

      gain.gain.setValueAtTime(0.0001, now);
      gain.gain.linearRampToValueAtTime(0.18, now + 0.007);
      gain.gain.exponentialRampToValueAtTime(0.0001, now + 0.078);

      osc.connect(gain);
      harm.connect(harmGain);
      harmGain.connect(gain);
      gain.connect(this._masterGain);

      osc.start(now);
      harm.start(now);
      osc.stop(now + 0.085);
      harm.stop(now + 0.085);
    } catch {
      // ignore transient Web Audio errors
    }
  }

  /**
   * Crisp happy two-note confirmation chirp (~140ms) + mic cue gating.
   */
  triggerMeowCue() {
    this._gateFor(this.config.cueGateMs ?? DEFAULT_CONFIG.cueGateMs);
    if (this._muted) return;

    const ctx = this._ensureAudioContext();
    if (!ctx || !this._masterGain) return;

    try {
      const now = ctx.currentTime;

      const scheduleNote = (startOffset, fStart, fEnd, dur, peak) => {
        const osc = ctx.createOscillator();
        const gain = ctx.createGain();
        osc.type = 'triangle';
        osc.frequency.setValueAtTime(fStart, now + startOffset);
        osc.frequency.exponentialRampToValueAtTime(fEnd, now + startOffset + dur);

        gain.gain.setValueAtTime(0.0001, now + startOffset);
        gain.gain.linearRampToValueAtTime(peak, now + startOffset + 0.008);
        gain.gain.exponentialRampToValueAtTime(0.0001, now + startOffset + dur);

        osc.connect(gain);
        gain.connect(this._masterGain);
        osc.start(now + startOffset);
        osc.stop(now + startOffset + dur + 0.01);
      };

      scheduleNote(0.0, 1046.5, 1174.7, 0.062, 0.19);
      scheduleNote(0.058, 1318.5, 1568.0, 0.085, 0.21);
    } catch {
      // ignore transient Web Audio errors
    }
  }

  /**
   * Unmistakable urgent Emergency Siren synthesizer with strict anti-feedback mic gating.
   * Dual detuned sawtooth/triangle oscillators sweeping 620 Hz <-> 1280 Hz at 1.6 Hz LFO
   * plus pulsing klaxon alarm harmonic, soft saturation, and dynamic lowpass filter.
   */
  startSiren() {
    if (this._sirenActive) return;

    // Immediately engage gate so neither mic nor SpeechRecognition can ever self-trigger!
    this._sirenActive = true;
    this._detector.clearActiveSegment();

    if (this._sirenStopTimer !== null) {
      clearTimeout(this._sirenStopTimer);
      this._sirenStopTimer = null;
    }

    // Tear down any lingering previous siren nodes
    this._cleanupSirenNodes(this._sirenNodes);
    this._sirenNodes = null;

    const ctx = this._ensureAudioContext();
    if (!ctx || !this._masterGain) {
      this._emitStatus('siren_started', 'Emergency siren active (visual/gated only)', null);
      return;
    }

    try {
      const now = ctx.currentTime;

      // Primary dual detuned sawtooth wail oscillators: 950 Hz +/- 330 Hz => 620 Hz <-> 1280 Hz
      const oscA = ctx.createOscillator();
      oscA.type = 'sawtooth';
      oscA.frequency.setValueAtTime(950, now);

      const oscB = ctx.createOscillator();
      oscB.type = 'sawtooth';
      oscB.frequency.setValueAtTime(950, now);
      oscB.detune.setValueAtTime(11, now);

      // Sub-harmonic triangle body: 475 Hz +/- 165 Hz => 310 Hz <-> 640 Hz
      const oscSub = ctx.createOscillator();
      oscSub.type = 'triangle';
      oscSub.frequency.setValueAtTime(475, now);

      // Wail LFO at 1.6 Hz
      const wailLfo = ctx.createOscillator();
      wailLfo.type = 'sine';
      wailLfo.frequency.setValueAtTime(1.6, now);

      const wailDepthMain = ctx.createGain();
      wailDepthMain.gain.setValueAtTime(330, now);

      const wailDepthSub = ctx.createGain();
      wailDepthSub.gain.setValueAtTime(165, now);

      wailLfo.connect(wailDepthMain);
      wailLfo.connect(wailDepthSub);
      wailDepthMain.connect(oscA.frequency);
      wailDepthMain.connect(oscB.frequency);
      wailDepthSub.connect(oscSub.frequency);

      // Secondary pulsing klaxon alarm harmonic
      const pulseOsc = ctx.createOscillator();
      pulseOsc.type = 'square';
      pulseOsc.frequency.setValueAtTime(1760, now);

      const pulseLfo = ctx.createOscillator();
      pulseLfo.type = 'square';
      pulseLfo.frequency.setValueAtTime(6.4, now);

      const pulseAmp = ctx.createGain();
      pulseAmp.gain.setValueAtTime(0.08, now);

      const pulseLfoDepth = ctx.createGain();
      pulseLfoDepth.gain.setValueAtTime(0.08, now);
      pulseLfo.connect(pulseLfoDepth);
      pulseLfoDepth.connect(pulseAmp.gain);

      // Mix bus -> soft saturation -> dynamic lowpass -> sirenGain -> masterGain
      const mixGainA = ctx.createGain();
      mixGainA.gain.setValueAtTime(0.42, now);

      const mixGainB = ctx.createGain();
      mixGainB.gain.setValueAtTime(0.38, now);

      const mixGainSub = ctx.createGain();
      mixGainSub.gain.setValueAtTime(0.35, now);

      const shaper = ctx.createWaveShaper();
      shaper.curve = this._softClipCurve;
      shaper.oversample = '2x';

      const filter = ctx.createBiquadFilter();
      filter.type = 'lowpass';
      filter.frequency.setValueAtTime(2600, now);
      filter.Q.setValueAtTime(2.4, now);

      // Subtle filter sweep coupled to the wail LFO
      const filterLfoDepth = ctx.createGain();
      filterLfoDepth.gain.setValueAtTime(900, now);
      wailLfo.connect(filterLfoDepth);
      filterLfoDepth.connect(filter.frequency);

      const sirenGain = ctx.createGain();
      const targetGain = this._muted
        ? 0.0001
        : Math.max(0.0001, this._sirenVolume * SIREN_MAX_GAIN);
      sirenGain.gain.setValueAtTime(0.0001, now);
      sirenGain.gain.linearRampToValueAtTime(targetGain, now + 0.035);

      oscA.connect(mixGainA);
      oscB.connect(mixGainB);
      oscSub.connect(mixGainSub);
      pulseOsc.connect(pulseAmp);

      mixGainA.connect(shaper);
      mixGainB.connect(shaper);
      mixGainSub.connect(shaper);
      pulseAmp.connect(shaper);

      shaper.connect(filter);
      filter.connect(sirenGain);
      sirenGain.connect(this._masterGain);

      oscA.start(now);
      oscB.start(now);
      oscSub.start(now);
      wailLfo.start(now);
      pulseOsc.start(now);
      pulseLfo.start(now);

      this._sirenNodes = {
        oscillators: [oscA, oscB, oscSub, wailLfo, pulseOsc, pulseLfo],
        nodes: [
          wailDepthMain,
          wailDepthSub,
          pulseAmp,
          pulseLfoDepth,
          mixGainA,
          mixGainB,
          mixGainSub,
          filterLfoDepth,
          shaper,
          filter,
          sirenGain,
        ],
        sirenGain,
      };
    } catch (err) {
      this._emitStatus('siren_error', 'Emergency siren synthesis encountered an error', err);
    }

    this._emitStatus('siren_started', 'Emergency siren active (mic gated)', null);
  }

  _cleanupSirenNodes(bundle) {
    if (!bundle) return;
    for (const osc of bundle.oscillators) {
      try {
        osc.stop();
      } catch {
        // already stopped
      }
      try {
        osc.disconnect();
      } catch {
        // ignore
      }
    }
    for (const node of bundle.nodes) {
      try {
        node.disconnect();
      } catch {
        // ignore
      }
    }
  }

  /**
   * Smoothly ramps siren down over 25ms, stops oscillators, and maintains a 180ms
   * anti-feedback tail gate before un-gating the microphone.
   */
  stopSiren() {
    const wasActive = this._sirenActive;
    this._sirenActive = false;

    if (wasActive) {
      this._gateFor(SIREN_TAIL_GATE_MS);
    }

    const bundle = this._sirenNodes;
    this._sirenNodes = null;

    if (bundle && this._ctx && this._ctx.state !== 'closed') {
      const now = this._ctx.currentTime;
      try {
        bundle.sirenGain.gain.cancelScheduledValues(now);
        const currentVal = Math.max(0.0001, bundle.sirenGain.gain.value);
        bundle.sirenGain.gain.setValueAtTime(currentVal, now);
        bundle.sirenGain.gain.linearRampToValueAtTime(0.0001, now + 0.025);
      } catch {
        // ignore
      }

      if (this._sirenStopTimer !== null) {
        clearTimeout(this._sirenStopTimer);
      }
      this._sirenStopTimer = setTimeout(() => {
        this._sirenStopTimer = null;
        this._cleanupSirenNodes(bundle);
      }, 38);
    } else if (bundle) {
      this._cleanupSirenNodes(bundle);
    }

    if (wasActive) {
      this._emitStatus('siren_stopped', 'Emergency siren silenced', null);
    }
  }

  isSirenActive() {
    return Boolean(this._sirenActive);
  }

  /**
   * Emits a realistic synthetic meow event through onMeow and plays a cute
   * synthesized mini-meow formant chirp if not muted.
   */
  triggerSimulatedMeow() {
    const nowMs = Date.now();
    this._gateFor(SIMULATED_MEOW_GATE_MS);

    this._simPulseStartMs = nowMs;
    this._simPulseEndMs = nowMs + 320;

    if (!this._muted) {
      const ctx = this._ensureAudioContext();
      if (ctx && this._masterGain) {
        try {
          const now = ctx.currentTime;
          const osc = ctx.createOscillator();
          const sub = ctx.createOscillator();
          const formant = ctx.createBiquadFilter();
          const gain = ctx.createGain();
          const subGain = ctx.createGain();

          // Pitch arch: 440 Hz -> 650 Hz ("meee") -> 340 Hz ("ooow")
          osc.type = 'sawtooth';
          osc.frequency.setValueAtTime(440, now);
          osc.frequency.exponentialRampToValueAtTime(650, now + 0.095);
          osc.frequency.exponentialRampToValueAtTime(340, now + 0.24);

          sub.type = 'triangle';
          sub.frequency.setValueAtTime(440, now);
          sub.frequency.exponentialRampToValueAtTime(650, now + 0.095);
          sub.frequency.exponentialRampToValueAtTime(340, now + 0.24);
          subGain.gain.setValueAtTime(0.45, now);

          // Resonant vowel formant glide: "eee" (~1950 Hz) -> "ooow" (~760 Hz)
          formant.type = 'bandpass';
          formant.Q.setValueAtTime(3.2, now);
          formant.frequency.setValueAtTime(1950, now);
          formant.frequency.exponentialRampToValueAtTime(1500, now + 0.095);
          formant.frequency.exponentialRampToValueAtTime(760, now + 0.24);

          gain.gain.setValueAtTime(0.0001, now);
          gain.gain.linearRampToValueAtTime(0.26, now + 0.025);
          gain.gain.setValueAtTime(0.24, now + 0.14);
          gain.gain.exponentialRampToValueAtTime(0.0001, now + 0.255);

          osc.connect(formant);
          sub.connect(subGain);
          subGain.connect(formant);
          formant.connect(gain);
          gain.connect(this._masterGain);

          osc.start(now);
          sub.start(now);
          osc.stop(now + 0.265);
          sub.stop(now + 0.265);
        } catch {
          // ignore transient audio errors
        }
      }
    }

    const meowEvent = {
      timestampMs: nowMs,
      confidence: 0.98,
      source: 'simulated',
      peakPitchHz: 650,
      durationMs: 240,
      transcript: 'meow (simulated)',
    };

    if (this._onMeow) {
      try {
        this._onMeow(meowEvent);
      } catch {
        // ignore UI errors
      }
    }

    return meowEvent;
  }

  getStatus() {
    return {
      running: this._running,
      micActive: this._micActive,
      speechActive: this._speechActive,
      sirenActive: this._sirenActive,
      muted: this._muted,
      sensitivity: this.config.meowSensitivity,
    };
  }
}
