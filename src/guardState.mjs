import { GUARD_STATES, DEFAULT_CONFIG } from './contracts.mjs';

const MAX_EVENTS = 60;

/**
 * Core 2-Second Blink-to-Meow Guard State Machine.
 * Manages IDLE -> MONITORING -> AWAITING_MEOW -> ALARM transitions,
 * a FIFO Blink Debt Queue, reaction telemetry, and post-alarm grace periods.
 */
export class BlinkMeowGuard {
  constructor(config = {}) {
    this.config = {
      ...DEFAULT_CONFIG,
      ...config,
    };

    this.state = GUARD_STATES.IDLE;
    this.pendingBlinks = [];
    this._nextBlinkId = 1;
    this._nextEventId = 1;
    this.graceUntilMs = 0;
    this.alarmTriggeredAt = null;
    this.lastAcceptedMeowAt = null;
    this.startedAt = null;

    this.stats = {
      totalBlinks: 0,
      totalMeows: 0,
      streak: 0,
      bestStreak: 0,
      violations: 0,
      lastReactionMs: null,
      bestReactionMs: null,
      avgReactionMs: null,
    };
    this._totalReactionMs = 0;
    this.events = [];
  }

  _pushEvent(type, timestampMs, message, meta = {}) {
    const entry = {
      id: this._nextEventId++,
      type,
      timestampMs,
      at: timestampMs,
      message,
      meta: { ...meta },
    };
    this.events.unshift(entry);
    if (this.events.length > MAX_EVENTS) {
      this.events.length = MAX_EVENTS;
    }
    return entry;
  }

  _enterAlarm(nowMs, overdueMs) {
    const oldest = this.pendingBlinks[0] || null;
    this.state = GUARD_STATES.ALARM;
    this.alarmTriggeredAt = nowMs;
    this.stats.streak = 0;
    this.stats.violations += 1;

    this._pushEvent(
      'alarm_triggered',
      nowMs,
      `ALARM: 2.00s meow deadline missed (${Math.round(overdueMs)}ms overdue)`,
      {
        blinkId: oldest ? oldest.id : null,
        overdueMs,
        pendingCount: this.pendingBlinks.length,
        deadlineMs: this.config.deadlineMs,
      }
    );

    return {
      enteredAlarm: true,
      overdueMs,
      state: GUARD_STATES.ALARM,
    };
  }

  start(nowMs = Date.now()) {
    this.state = GUARD_STATES.MONITORING;
    this.pendingBlinks = [];
    this.alarmTriggeredAt = null;
    this.graceUntilMs = 0;
    this.startedAt = nowMs;

    this._pushEvent('guard_started', nowMs, 'Guard armed — monitoring eye blinks', {
      deadlineMs: this.config.deadlineMs,
    });

    return {
      state: this.state,
      startedAt: this.startedAt,
    };
  }

  stop(nowMs = Date.now()) {
    const prevState = this.state;
    this.state = GUARD_STATES.IDLE;
    this.pendingBlinks = [];
    this.alarmTriggeredAt = null;
    this.graceUntilMs = 0;

    if (prevState !== GUARD_STATES.IDLE) {
      this._pushEvent('guard_stopped', nowMs, 'Guard disarmed — standby mode', {});
    }

    return {
      state: this.state,
    };
  }

  setConfig(partial = {}) {
    if (!partial || typeof partial !== 'object') {
      return { ...this.config };
    }

    const next = { ...this.config, ...partial };
    if (typeof next.deadlineMs === 'number' && Number.isFinite(next.deadlineMs)) {
      next.deadlineMs = Math.max(250, Math.round(next.deadlineMs));
    } else {
      next.deadlineMs = this.config.deadlineMs;
    }

    if (typeof next.alarmGraceMs === 'number' && Number.isFinite(next.alarmGraceMs)) {
      next.alarmGraceMs = Math.max(0, Math.round(next.alarmGraceMs));
    } else {
      next.alarmGraceMs = this.config.alarmGraceMs;
    }

    this.config = next;
    return { ...this.config };
  }

  onBlink(nowMs = Date.now(), meta = {}) {
    if (this.state !== GUARD_STATES.MONITORING && this.state !== GUARD_STATES.AWAITING_MEOW) {
      return {
        accepted: false,
        reason: this.state === GUARD_STATES.IDLE ? 'idle' : 'alarm_active',
        blink: null,
        state: this.state,
        pendingCount: this.pendingBlinks.length,
      };
    }

    if (nowMs < this.graceUntilMs) {
      return {
        accepted: false,
        reason: 'grace_period',
        blink: null,
        state: this.state,
        pendingCount: this.pendingBlinks.length,
        graceRemainingMs: Math.max(0, this.graceUntilMs - nowMs),
      };
    }

    const deadlineMs = this.config.deadlineMs;
    const blink = {
      id: this._nextBlinkId++,
      detectedAt: nowMs,
      deadline: nowMs + deadlineMs,
      deadlineMs,
      meta: meta && typeof meta === 'object' ? { ...meta } : {},
    };

    this.pendingBlinks.push(blink);
    this.state = GUARD_STATES.AWAITING_MEOW;
    this.stats.totalBlinks += 1;

    const pendingCount = this.pendingBlinks.length;
    const secLabel = (deadlineMs / 1000).toFixed(2);
    this._pushEvent(
      'blink_detected',
      nowMs,
      pendingCount > 1
        ? `Blink #${blink.id} queued (${pendingCount} pending) — meow within ${secLabel}s`
        : `Blink #${blink.id} detected — meow within ${secLabel}s`,
      {
        blinkId: blink.id,
        deadline: blink.deadline,
        pendingCount,
        ...blink.meta,
      }
    );

    return {
      accepted: true,
      blink: { ...blink },
      state: this.state,
      pendingCount,
    };
  }

  onMeow(nowMs = Date.now(), meta = {}) {
    if (this.state !== GUARD_STATES.AWAITING_MEOW || this.pendingBlinks.length === 0) {
      return {
        matchedBlink: false,
        reactionMs: null,
        remainingPending: this.pendingBlinks.length,
        state: this.state,
      };
    }

    const oldest = this.pendingBlinks[0];
    if (nowMs > oldest.deadline) {
      const overdueMs = nowMs - oldest.deadline;
      this._enterAlarm(nowMs, overdueMs);
      return {
        matchedBlink: false,
        expired: true,
        overdueMs,
        reactionMs: null,
        remainingPending: this.pendingBlinks.length,
        state: this.state,
      };
    }

    const blink = this.pendingBlinks.shift();
    const reactionMs = Math.max(0, nowMs - blink.detectedAt);

    this.stats.totalMeows += 1;
    this.stats.streak += 1;
    if (this.stats.streak > this.stats.bestStreak) {
      this.stats.bestStreak = this.stats.streak;
    }
    this.stats.lastReactionMs = reactionMs;
    if (this.stats.bestReactionMs === null || reactionMs < this.stats.bestReactionMs) {
      this.stats.bestReactionMs = reactionMs;
    }
    this._totalReactionMs += reactionMs;
    this.stats.avgReactionMs = Math.round(this._totalReactionMs / this.stats.totalMeows);
    this.lastAcceptedMeowAt = nowMs;

    const remainingPending = this.pendingBlinks.length;
    this.state = remainingPending > 0 ? GUARD_STATES.AWAITING_MEOW : GUARD_STATES.MONITORING;

    this._pushEvent(
      'meow_accepted',
      nowMs,
      `Meow accepted in ${(reactionMs / 1000).toFixed(2)}s (streak ${this.stats.streak})`,
      {
        blinkId: blink.id,
        reactionMs,
        remainingPending,
        streak: this.stats.streak,
        ...(meta && typeof meta === 'object' ? meta : {}),
      }
    );

    return {
      matchedBlink: true,
      blink: { ...blink },
      reactionMs,
      remainingPending,
      state: this.state,
    };
  }

  tick(nowMs = Date.now()) {
    if (
      this.state === GUARD_STATES.AWAITING_MEOW &&
      this.pendingBlinks.length > 0 &&
      nowMs >= this.pendingBlinks[0].deadline
    ) {
      const overdueMs = Math.max(0, nowMs - this.pendingBlinks[0].deadline);
      return this._enterAlarm(nowMs, overdueMs);
    }

    return {
      enteredAlarm: false,
      state: this.state,
    };
  }

  acknowledgeAlarm(nowMs = Date.now()) {
    if (this.state !== GUARD_STATES.ALARM) {
      return {
        exitedAlarm: false,
        state: this.state,
      };
    }

    const alarmDurationMs =
      this.alarmTriggeredAt !== null ? Math.max(0, nowMs - this.alarmTriggeredAt) : 0;

    this.state = GUARD_STATES.MONITORING;
    this.pendingBlinks = [];
    this.alarmTriggeredAt = null;
    this.graceUntilMs = nowMs + this.config.alarmGraceMs;

    this._pushEvent(
      'alarm_acknowledged',
      nowMs,
      `Alarm acknowledged after ${(alarmDurationMs / 1000).toFixed(2)}s — ${this.config.alarmGraceMs}ms grace`,
      {
        alarmDurationMs,
        graceMs: this.config.alarmGraceMs,
      }
    );

    return {
      exitedAlarm: true,
      alarmDurationMs,
      graceUntilMs: this.graceUntilMs,
      state: GUARD_STATES.MONITORING,
    };
  }

  getSnapshot(nowMs = Date.now()) {
    const earliest = this.pendingBlinks[0] || null;
    let earliestRemainingMs = null;
    let earliestProgress = 0;

    if (earliest) {
      const span = Math.max(1, earliest.deadline - earliest.detectedAt);
      earliestRemainingMs = Math.max(0, earliest.deadline - nowMs);
      earliestProgress = Math.min(1, Math.max(0, (nowMs - earliest.detectedAt) / span));
    }

    const alarmElapsedMs =
      this.state === GUARD_STATES.ALARM && this.alarmTriggeredAt !== null
        ? Math.max(0, nowMs - this.alarmTriggeredAt)
        : 0;

    const inGracePeriod = nowMs < this.graceUntilMs;

    return {
      state: this.state,
      pendingBlinks: this.pendingBlinks.map((b) => ({
        ...b,
        remainingMs: Math.max(0, b.deadline - nowMs),
      })),
      pendingCount: this.pendingBlinks.length,
      earliestRemainingMs,
      earliestProgress,
      alarmElapsedMs,
      stats: { ...this.stats },
      events: this.events.map((e) => ({ ...e })),
      deadlineMs: this.config.deadlineMs,
      lastAcceptedMeowAt: this.lastAcceptedMeowAt,
      inGracePeriod,
      graceRemainingMs: inGracePeriod ? Math.max(0, this.graceUntilMs - nowMs) : 0,
    };
  }
}
