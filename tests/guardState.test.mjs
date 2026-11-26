import test from 'node:test';
import assert from 'node:assert/strict';
import { GUARD_STATES, DEFAULT_CONFIG } from '../src/contracts.mjs';
import { BlinkMeowGuard } from '../src/guardState.mjs';

test('1. start transitions IDLE -> MONITORING and stop returns to IDLE', () => {
  const guard = new BlinkMeowGuard();
  assert.equal(guard.state, GUARD_STATES.IDLE);

  // Blinks while IDLE are ignored
  const ignored = guard.onBlink(1000);
  assert.equal(ignored.accepted, false);
  assert.equal(ignored.state, GUARD_STATES.IDLE);

  const started = guard.start(2000);
  assert.equal(started.state, GUARD_STATES.MONITORING);
  assert.equal(guard.getSnapshot(2000).state, GUARD_STATES.MONITORING);

  const stopped = guard.stop(2500);
  assert.equal(stopped.state, GUARD_STATES.IDLE);
  assert.equal(guard.getSnapshot(2500).pendingCount, 0);
});

test('2. blink transitions MONITORING -> AWAITING_MEOW with exact 2000ms deadline', () => {
  const guard = new BlinkMeowGuard();
  const t0 = 10_000;
  guard.start(t0);

  const res = guard.onBlink(t0 + 500, { peakScore: 0.88 });
  assert.equal(res.accepted, true);
  assert.equal(res.state, GUARD_STATES.AWAITING_MEOW);
  assert.equal(res.pendingCount, 1);
  assert.equal(res.blink.detectedAt, t0 + 500);
  assert.equal(res.blink.deadline, t0 + 500 + DEFAULT_CONFIG.deadlineMs);
  assert.equal(res.blink.deadline - res.blink.detectedAt, 2000);

  const snap = guard.getSnapshot(t0 + 1500);
  assert.equal(snap.state, GUARD_STATES.AWAITING_MEOW);
  assert.equal(snap.pendingCount, 1);
  assert.equal(snap.earliestRemainingMs, 1000);
  assert.equal(snap.earliestProgress, 0.5);
  assert.equal(snap.stats.totalBlinks, 1);
});

test('3. meow at 1999ms succeeds, increments streak, computes exact reaction time, returns to MONITORING', () => {
  const guard = new BlinkMeowGuard();
  const t0 = 20_000;
  guard.start(t0);
  guard.onBlink(t0);

  // Just before deadline: tick should not alarm
  assert.equal(guard.tick(t0 + 1998).enteredAlarm, false);

  const meow = guard.onMeow(t0 + 1999, { source: 'acoustic', confidence: 0.91 });
  assert.equal(meow.matchedBlink, true);
  assert.equal(meow.reactionMs, 1999);
  assert.equal(meow.remainingPending, 0);
  assert.equal(meow.state, GUARD_STATES.MONITORING);

  const snap = guard.getSnapshot(t0 + 2005);
  assert.equal(snap.state, GUARD_STATES.MONITORING);
  assert.equal(snap.pendingCount, 0);
  assert.equal(snap.stats.totalMeows, 1);
  assert.equal(snap.stats.streak, 1);
  assert.equal(snap.stats.bestStreak, 1);
  assert.equal(snap.stats.lastReactionMs, 1999);
  assert.equal(snap.stats.bestReactionMs, 1999);
  assert.equal(snap.stats.avgReactionMs, 1999);
  assert.equal(snap.lastAcceptedMeowAt, t0 + 1999);

  // Subsequent faster meow updates best/avg reaction and streak
  guard.onBlink(t0 + 3000);
  const meow2 = guard.onMeow(t0 + 3501);
  assert.equal(meow2.matchedBlink, true);
  assert.equal(meow2.reactionMs, 501);
  const snap2 = guard.getSnapshot(t0 + 3510);
  assert.equal(snap2.stats.streak, 2);
  assert.equal(snap2.stats.bestStreak, 2);
  assert.equal(snap2.stats.bestReactionMs, 501);
  assert.equal(snap2.stats.avgReactionMs, Math.round((1999 + 501) / 2));
});

test('4. passing 2000ms (tick(t0 + 2001)) enters ALARM, resets streak to 0, increments violations', () => {
  const guard = new BlinkMeowGuard();
  const t0 = 30_000;
  guard.start(t0);

  // Build up streak = 1 first
  guard.onBlink(t0);
  guard.onMeow(t0 + 600);
  assert.equal(guard.getSnapshot(t0 + 700).stats.streak, 1);

  // New blink at t1, never answered
  const t1 = t0 + 1000;
  guard.onBlink(t1);
  assert.equal(guard.tick(t1 + 1999).enteredAlarm, false);

  const alarmRes = guard.tick(t1 + 2001);
  assert.equal(alarmRes.enteredAlarm, true);
  assert.equal(alarmRes.overdueMs, 1);
  assert.equal(alarmRes.state, GUARD_STATES.ALARM);

  const snap = guard.getSnapshot(t1 + 2501);
  assert.equal(snap.state, GUARD_STATES.ALARM);
  assert.equal(snap.alarmElapsedMs, 500);
  assert.equal(snap.stats.streak, 0);
  assert.equal(snap.stats.bestStreak, 1);
  assert.equal(snap.stats.violations, 1);

  // Late meow while already in ALARM does not clear ALARM
  const lateMeow = guard.onMeow(t1 + 2600);
  assert.equal(lateMeow.matchedBlink, false);
  assert.equal(lateMeow.state, GUARD_STATES.ALARM);
});

test('5. FIFO Blink Debt Queue: 2 rapid blinks require 2 meows; answering 1 keeps AWAITING_MEOW for 2nd', () => {
  const guard = new BlinkMeowGuard();
  const t0 = 40_000;
  guard.start(t0);

  const b1 = guard.onBlink(t0);
  const b2 = guard.onBlink(t0 + 600);
  assert.equal(b1.pendingCount, 1);
  assert.equal(b2.pendingCount, 2);
  assert.equal(b2.state, GUARD_STATES.AWAITING_MEOW);

  // First meow at t0 + 900 answers blink #1 (reaction 900ms), leaving blink #2 (deadline t0 + 2600)
  const m1 = guard.onMeow(t0 + 900);
  assert.equal(m1.matchedBlink, true);
  assert.equal(m1.reactionMs, 900);
  assert.equal(m1.remainingPending, 1);
  assert.equal(m1.state, GUARD_STATES.AWAITING_MEOW);

  // At t0 + 2100 (past blink #1's original deadline), blink #2 still has 500ms left!
  const midTick = guard.tick(t0 + 2100);
  assert.equal(midTick.enteredAlarm, false);
  const midSnap = guard.getSnapshot(t0 + 2100);
  assert.equal(midSnap.pendingCount, 1);
  assert.equal(midSnap.earliestRemainingMs, 500);

  // Second meow at t0 + 2300 answers blink #2 (reaction 1700ms), returning to MONITORING
  const m2 = guard.onMeow(t0 + 2300);
  assert.equal(m2.matchedBlink, true);
  assert.equal(m2.reactionMs, 1700);
  assert.equal(m2.remainingPending, 0);
  assert.equal(m2.state, GUARD_STATES.MONITORING);

  // Verify alarm fires if 2nd blink is NOT answered past its deadline
  const t2 = 50_000;
  guard.onBlink(t2);
  guard.onBlink(t2 + 400);
  guard.onMeow(t2 + 700); // clears 1st blink only
  assert.equal(guard.tick(t2 + 2399).enteredAlarm, false);
  const expired2 = guard.tick(t2 + 2401);
  assert.equal(expired2.enteredAlarm, true);
  assert.equal(expired2.state, GUARD_STATES.ALARM);
});

test('6. acknowledgeAlarm exits ALARM -> MONITORING, clears queue, and enforces alarmGraceMs grace period', () => {
  const guard = new BlinkMeowGuard({ alarmGraceMs: 900 });
  const t0 = 60_000;
  guard.start(t0);

  guard.onBlink(t0);
  guard.onBlink(t0 + 300);
  guard.tick(t0 + 2050);
  assert.equal(guard.state, GUARD_STATES.ALARM);

  const ackTime = t0 + 3000;
  const ack = guard.acknowledgeAlarm(ackTime);
  assert.equal(ack.exitedAlarm, true);
  assert.equal(ack.state, GUARD_STATES.MONITORING);

  const afterAckSnap = guard.getSnapshot(ackTime + 100);
  assert.equal(afterAckSnap.state, GUARD_STATES.MONITORING);
  assert.equal(afterAckSnap.pendingCount, 0);
  assert.equal(afterAckSnap.inGracePeriod, true);

  // Accidental blink during 900ms grace period is rejected
  const duringGrace = guard.onBlink(ackTime + 500);
  assert.equal(duringGrace.accepted, false);
  assert.equal(duringGrace.reason, 'grace_period');
  assert.equal(duringGrace.state, GUARD_STATES.MONITORING);

  // Blink at/after grace period expires IS accepted
  const afterGrace = guard.onBlink(ackTime + 900);
  assert.equal(afterGrace.accepted, true);
  assert.equal(afterGrace.state, GUARD_STATES.AWAITING_MEOW);
  assert.equal(guard.getSnapshot(ackTime + 900).inGracePeriod, false);
});

test('7. overdue meow passed directly before tick does not forgive expired blink', () => {
  const guard = new BlinkMeowGuard();
  const t0 = 70_000;
  guard.start(t0);
  guard.onBlink(t0);

  const tooLate = guard.onMeow(t0 + 2050);
  assert.equal(tooLate.matchedBlink, false);
  assert.equal(tooLate.expired, true);
  assert.equal(tooLate.state, GUARD_STATES.ALARM);
  assert.equal(guard.getSnapshot(t0 + 2050).stats.violations, 1);
});

test('8. setConfig updates deadlineMs cleanly for new blinks', () => {
  const guard = new BlinkMeowGuard();
  guard.start(80_000);
  guard.setConfig({ deadlineMs: 1500 });

  const b = guard.onBlink(80_100);
  assert.equal(b.blink.deadline, 81_600);
  assert.equal(guard.getSnapshot(80_100).deadlineMs, 1500);
});
