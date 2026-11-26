import assert from 'node:assert/strict';
import { spawn } from 'node:child_process';
import fs from 'node:fs/promises';
import net from 'node:net';
import os from 'node:os';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const PROJECT_ROOT = path.resolve(__dirname, '..');

const CHROME_PATH = process.env.CHROME_PATH || 'C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe';
const TEST_PORT = Number(process.env.E2E_PORT || 3499);
const SCREENSHOT_DIR =
  process.env.E2E_SCREENSHOT_DIR ||
  'C:\\Users\\Nguyen\\.gemini\\antigravity\\brain\\73d8befc-ff4c-4d01-844e-1775bf52b03c';
const VIEWPORT = { width: 1440, height: 900 };

function sleep(ms) {
  return new Promise((resolve) => setTimeout(resolve, ms));
}

async function getFreePort() {
  return new Promise((resolve, reject) => {
    const srv = net.createServer();
    srv.unref();
    srv.on('error', reject);
    srv.listen(0, '127.0.0.1', () => {
      const addr = srv.address();
      const port = typeof addr === 'object' && addr ? addr.port : 0;
      srv.close(() => resolve(port));
    });
  });
}

async function waitFor(fn, { timeoutMs = 8000, intervalMs = 60, label = 'condition' } = {}) {
  const deadline = Date.now() + timeoutMs;
  let lastErr = null;
  while (Date.now() < deadline) {
    try {
      const val = await fn();
      if (val) return val;
    } catch (err) {
      lastErr = err;
    }
    await sleep(intervalMs);
  }
  const extra = lastErr ? ` (last error: ${lastErr.message})` : '';
  throw new Error(`Timed out after ${timeoutMs}ms waiting for ${label}${extra}`);
}

async function startServer(port) {
  const child = spawn(process.execPath, ['server.mjs'], {
    cwd: PROJECT_ROOT,
    env: { ...process.env, PORT: String(port), HOST: '127.0.0.1' },
    stdio: ['ignore', 'pipe', 'pipe'],
  });

  let stdout = '';
  let stderr = '';
  let ready = false;

  child.stdout.on('data', (chunk) => {
    const text = chunk.toString();
    stdout += text;
    if (text.includes('BLINK_MEOW_SERVER_READY')) {
      ready = true;
    }
  });
  child.stderr.on('data', (chunk) => {
    stderr += chunk.toString();
  });

  await waitFor(
    () => {
      if (child.exitCode !== null) {
        throw new Error(`server.mjs exited early with code ${child.exitCode}: ${stderr || stdout}`);
      }
      return ready;
    },
    { timeoutMs: 8000, intervalMs: 40, label: 'server.mjs readiness' }
  );

  return {
    child,
    url: `http://127.0.0.1:${port}`,
    getLogs: () => ({ stdout, stderr }),
    async stop() {
      if (child.exitCode === null) {
        child.kill('SIGTERM');
        await Promise.race([
          new Promise((resolve) => child.once('exit', resolve)),
          sleep(2000).then(() => {
            if (child.exitCode === null) {
              try {
                child.kill('SIGKILL');
              } catch {}
            }
          }),
        ]);
      }
    },
  };
}

class CDPClient {
  constructor(wsUrl) {
    this.wsUrl = wsUrl;
    this.ws = null;
    this.nextId = 1;
    this.pending = new Map();
    this.listeners = new Map();
  }

  async connect() {
    await new Promise((resolve, reject) => {
      const ws = new WebSocket(this.wsUrl);
      this.ws = ws;

      const onOpen = () => {
        ws.removeEventListener('error', onError);
        resolve();
      };
      const onError = (err) => {
        ws.removeEventListener('open', onOpen);
        reject(new Error(`CDP WebSocket error: ${err?.message || 'connection failed'}`));
      };

      ws.addEventListener('open', onOpen);
      ws.addEventListener('error', onError);
      ws.addEventListener('message', (event) => {
        const msg = JSON.parse(String(event.data));
        if (typeof msg.id === 'number') {
          const entry = this.pending.get(msg.id);
          if (entry) {
            this.pending.delete(msg.id);
            if (msg.error) {
              entry.reject(new Error(`CDP ${entry.method} error: ${msg.error.message}`));
            } else {
              entry.resolve(msg.result || {});
            }
          }
        } else if (msg.method) {
          const handlers = this.listeners.get(msg.method);
          if (handlers) {
            for (const fn of handlers) {
              try {
                fn(msg.params || {});
              } catch {}
            }
          }
        }
      });
      ws.addEventListener('close', () => {
        for (const [, entry] of this.pending) {
          entry.reject(new Error('CDP WebSocket closed before response'));
        }
        this.pending.clear();
      });
    });
  }

  on(method, handler) {
    if (!this.listeners.has(method)) {
      this.listeners.set(method, new Set());
    }
    this.listeners.get(method).add(handler);
  }

  off(method, handler) {
    this.listeners.get(method)?.delete(handler);
  }

  send(method, params = {}) {
    const id = this.nextId++;
    return new Promise((resolve, reject) => {
      this.pending.set(id, { resolve, reject, method });
      this.ws.send(JSON.stringify({ id, method, params }));
    });
  }

  async evaluate(expression) {
    const res = await this.send('Runtime.evaluate', {
      expression,
      awaitPromise: true,
      returnByValue: true,
    });
    if (res.exceptionDetails) {
      const desc =
        res.exceptionDetails.exception?.description ||
        res.exceptionDetails.text ||
        'Unknown JS evaluation error';
      throw new Error(`Page evaluation failed: ${desc}`);
    }
    return res.result?.value;
  }

  async clickSelector(selector) {
    const rect = await this.evaluate(`(() => {
      const el = document.querySelector(${JSON.stringify(selector)});
      if (!el) return null;
      const style = getComputedStyle(el);
      const r = el.getBoundingClientRect();
      return {
        x: r.left + r.width / 2,
        y: r.top + r.height / 2,
        width: r.width,
        height: r.height,
        visibility: style.visibility,
        display: style.display,
        pointerEvents: style.pointerEvents,
        disabled: Boolean(el.disabled),
      };
    })()`);

    assert.ok(rect, `Element not found for click: ${selector}`);
    assert.ok(rect.width > 0 && rect.height > 0, `Element has zero size: ${selector}`);
    assert.notEqual(rect.display, 'none', `Element display is none: ${selector}`);
    assert.notEqual(rect.visibility, 'hidden', `Element visibility is hidden: ${selector}`);
    assert.notEqual(rect.pointerEvents, 'none', `Element has pointer-events: none: ${selector}`);
    assert.equal(rect.disabled, false, `Element is disabled: ${selector}`);

    const cx = Math.round(rect.x);
    const cy = Math.round(rect.y);

    await this.send('Input.dispatchMouseEvent', {
      type: 'mouseMoved',
      x: cx,
      y: cy,
      button: 'none',
    });
    await this.send('Input.dispatchMouseEvent', {
      type: 'mousePressed',
      x: cx,
      y: cy,
      button: 'left',
      clickCount: 1,
    });
    await this.send('Input.dispatchMouseEvent', {
      type: 'mouseReleased',
      x: cx,
      y: cy,
      button: 'left',
      clickCount: 1,
    });
  }

  async capturePng(outPath) {
    const { data } = await this.send('Page.captureScreenshot', {
      format: 'png',
      fromSurface: true,
    });
    const buf = Buffer.from(data, 'base64');
    await fs.mkdir(path.dirname(outPath), { recursive: true });
    await fs.writeFile(outPath, buf);
    return buf.length;
  }

  close() {
    try {
      this.ws?.close();
    } catch {}
  }
}

async function launchChrome(cdpPort, userDataDir) {
  const args = [
    '--headless=new',
    '--disable-gpu',
    '--autoplay-policy=no-user-gesture-required',
    `--remote-debugging-port=${cdpPort}`,
    `--user-data-dir=${userDataDir}`,
    `--window-size=${VIEWPORT.width},${VIEWPORT.height}`,
    '--no-first-run',
    '--no-default-browser-check',
    '--disable-background-networking',
    'about:blank',
  ];

  const proc = spawn(CHROME_PATH, args, {
    stdio: ['ignore', 'pipe', 'pipe'],
  });

  let stderr = '';
  proc.stderr.on('data', (d) => {
    stderr += d.toString();
  });

  const target = await waitFor(
    async () => {
      if (proc.exitCode !== null) {
        throw new Error(`Chrome exited early (${proc.exitCode}): ${stderr}`);
      }
      const resp = await fetch(`http://127.0.0.1:${cdpPort}/json/list`);
      if (!resp.ok) return null;
      const list = await resp.json();
      return list.find((item) => item.type === 'page' && item.webSocketDebuggerUrl) || null;
    },
    { timeoutMs: 12000, intervalMs: 120, label: 'Chrome DevTools target' }
  );

  return {
    proc,
    wsUrl: target.webSocketDebuggerUrl,
    async stop() {
      if (proc.exitCode === null) {
        proc.kill('SIGTERM');
        await Promise.race([
          new Promise((resolve) => proc.once('exit', resolve)),
          sleep(2500).then(() => {
            if (proc.exitCode === null) {
              try {
                proc.kill('SIGKILL');
              } catch {}
            }
          }),
        ]);
      }
    },
  };
}

async function removeDirWithRetry(dirPath, attempts = 8) {
  for (let i = 0; i < attempts; i++) {
    try {
      await fs.rm(dirPath, { recursive: true, force: true });
      return;
    } catch {
      await sleep(250);
    }
  }
}

async function run() {
  const failures = [];
  const check = (condition, message) => {
    if (!condition) {
      failures.push(message);
      console.error(`  [FAIL] ${message}`);
    } else {
      console.log(`  [PASS] ${message}`);
    }
  };

  const port = TEST_PORT;
  const cdpPort = await getFreePort();
  const userDataDir = await fs.mkdtemp(path.join(os.tmpdir(), 'blink-meow-chrome-'));

  let server = null;
  let chrome = null;
  let cdp = null;

  try {
    console.log(`\n1. Starting server.mjs on port ${port}...`);
    server = await startServer(port);

    // Health & static asset verification
    const healthRes = await fetch(`${server.url}/api/health`);
    check(healthRes.status === 200, `GET /api/health returns 200 (got ${healthRes.status})`);
    const health = await healthRes.json();
    check(
      health.ok === true && health.localModel === true && health.localWasm === true,
      `/api/health reports { ok: true, localModel: true, localWasm: true } (got ${JSON.stringify(health)})`
    );

    const bundleRes = await fetch(`${server.url}/vendor/mediapipe/vision_bundle.mjs`);
    check(
      bundleRes.status === 200,
      `GET /vendor/mediapipe/vision_bundle.mjs returns 200 (got ${bundleRes.status})`
    );
    const modelRes = await fetch(`${server.url}/models/face_landmarker.task`);
    check(
      modelRes.status === 200,
      `GET /models/face_landmarker.task returns 200 (got ${modelRes.status})`
    );

    console.log(`\n2. Launching headless Chrome (${VIEWPORT.width}x${VIEWPORT.height}) on CDP port ${cdpPort}...`);
    chrome = await launchChrome(cdpPort, userDataDir);
    cdp = new CDPClient(chrome.wsUrl);
    await cdp.connect();

    await cdp.send('Page.enable');
    await cdp.send('Runtime.enable');
    await cdp.send('Network.enable');
    await cdp.send('DOM.enable');
    await cdp.send('Emulation.setDeviceMetricsOverride', {
      width: VIEWPORT.width,
      height: VIEWPORT.height,
      deviceScaleFactor: 1,
      mobile: false,
    });

    const consoleErrors = [];
    const uncaughtExceptions = [];
    const networkFailures = [];
    const httpErrors = [];

    cdp.on('Runtime.consoleAPICalled', (params) => {
      if (params.type === 'error') {
        const text = (params.args || [])
          .map((a) => a.value ?? a.description ?? a.type)
          .join(' ');
        consoleErrors.push(text);
      }
    });

    cdp.on('Runtime.exceptionThrown', (params) => {
      const ex = params.exceptionDetails;
      uncaughtExceptions.push(ex?.exception?.description || ex?.text || 'Uncaught exception');
    });

    cdp.on('Network.loadingFailed', (params) => {
      networkFailures.push({
        type: params.type,
        errorText: params.errorText,
        canceled: params.canceled,
      });
    });

    cdp.on('Network.responseReceived', (params) => {
      const status = params.response?.status ?? 0;
      if (status >= 400) {
        httpErrors.push({
          status,
          url: params.response?.url,
          type: params.type,
        });
      }
    });

    console.log(`\n3. Navigating to ${server.url}/ ...`);
    let loaded = false;
    cdp.on('Page.loadEventFired', () => {
      loaded = true;
    });
    await cdp.send('Page.navigate', { url: `${server.url}/` });
    await waitFor(() => loaded, { timeoutMs: 10000, label: 'Page.loadEventFired' });
    await waitFor(
      () => cdp.evaluate('Boolean(window.__BLINK_MEOW_APP__ && typeof window.__BLINK_MEOW_APP__.getSnapshot === "function")'),
      { timeoutMs: 5000, label: 'window.__BLINK_MEOW_APP__ hook' }
    );
    // Allow webfonts a short window to settle if available
    await cdp.evaluate('Promise.race([document.fonts.ready, new Promise((r) => setTimeout(r, 1500))])');
    await sleep(250);

    const initialSnap = await cdp.evaluate('window.__BLINK_MEOW_APP__.getSnapshot()');
    check(initialSnap.state === 'IDLE', `Initial state is IDLE (got ${initialSnap.state})`);

    // ================= STEP A: DEMO MODE -> MONITORING =================
    console.log('\n4a. Clicking Demo Mode button...');
    await cdp.clickSelector('#btn-demo');
    await waitFor(
      async () => {
        const snap = await cdp.evaluate('window.__BLINK_MEOW_APP__.getSnapshot()');
        return snap.state === 'MONITORING';
      },
      { timeoutMs: 4000, label: 'MONITORING state after clicking Demo Mode' }
    );
    await sleep(550);

    const monitorCheck = await cdp.evaluate(`(() => {
      const snap = window.__BLINK_MEOW_APP__.getSnapshot();
      const canvas = document.getElementById('tracking-canvas');
      const ctx = canvas.getContext('2d');
      const img = ctx.getImageData(0, 0, canvas.width, canvas.height).data;
      let nonDarkPixels = 0;
      let cyanishPixels = 0;
      for (let i = 0; i < img.length; i += 16) {
        const r = img[i], g = img[i + 1], b = img[i + 2], a = img[i + 3];
        if (a > 0 && (r > 28 || g > 28 || b > 36)) nonDarkPixels++;
        if (a > 0 && g > 120 && b > 140) cyanishPixels++;
      }

      const selectors = [
        '.topbar',
        '.monitor-frame',
        '.sim-bar',
        '.reactor-card',
        '.audio-card',
        '.stats-card',
        '.tuning-strip',
      ];
      const boxes = {};
      let anyClipped = false;
      for (const sel of selectors) {
        const el = document.querySelector(sel);
        const r = el.getBoundingClientRect();
        boxes[sel] = {
          left: Math.round(r.left),
          top: Math.round(r.top),
          right: Math.round(r.right),
          bottom: Math.round(r.bottom),
          width: Math.round(r.width),
          height: Math.round(r.height),
        };
        if (r.left < -1 || r.top < -1 || r.right > window.innerWidth + 1 || r.bottom > window.innerHeight + 1) {
          anyClipped = true;
        }
      }

      return {
        state: snap.state,
        canvasW: canvas.width,
        canvasH: canvas.height,
        nonDarkPixels,
        cyanishPixels,
        scrollW: document.documentElement.scrollWidth,
        scrollH: document.documentElement.scrollHeight,
        innerW: window.innerWidth,
        innerH: window.innerHeight,
        anyClipped,
        boxes,
      };
    })()`);

    check(monitorCheck.state === 'MONITORING', `State is MONITORING (got ${monitorCheck.state})`);
    check(
      monitorCheck.nonDarkPixels > 200 && monitorCheck.cyanishPixels > 50,
      `Face canvas renders visible synthetic mesh pixels (nonDark=${monitorCheck.nonDarkPixels}, cyanish=${monitorCheck.cyanishPixels})`
    );
    check(
      monitorCheck.scrollW <= monitorCheck.innerW && monitorCheck.scrollH <= monitorCheck.innerH && !monitorCheck.anyClipped,
      `Layout fits cleanly in ${VIEWPORT.width}x${VIEWPORT.height} with no overflow/clipping (scroll=${monitorCheck.scrollW}x${monitorCheck.scrollH}, clipped=${monitorCheck.anyClipped})`
    );

    const shot1 = path.join(SCREENSHOT_DIR, '01-monitoring.png');
    const shot1Bytes = await cdp.capturePng(shot1);
    console.log(`  Captured ${shot1} (${shot1Bytes} bytes)`);

    // ================= STEP B: SIMULATE BLINK -> AWAITING_MEOW =================
    console.log('\n4b. Clicking Simulate Blink button...');
    await cdp.clickSelector('#btn-sim-blink');
    await sleep(160);

    const blinkCheck = await cdp.evaluate(`(() => {
      const snap = window.__BLINK_MEOW_APP__.getSnapshot();
      const timerText = document.getElementById('countdown-time')?.textContent?.trim() || '';
      const timerNum = parseFloat(timerText);
      const pendingPill = document.getElementById('pending-pill');
      const statusPillText = document.getElementById('status-pill-text')?.textContent?.trim() || '';
      const reactorStyle = getComputedStyle(document.getElementById('reactor-card'));
      return {
        state: snap.state,
        pendingCount: snap.pendingCount,
        earliestRemainingMs: snap.earliestRemainingMs,
        bodyDataState: document.body.dataset.state,
        timerText,
        timerNum,
        pendingHasDebt: pendingPill?.classList.contains('has-debt') || false,
        statusPillText,
        reactorBorderColor: reactorStyle.borderColor,
      };
    })()`);

    check(blinkCheck.state === 'AWAITING_MEOW', `State is AWAITING_MEOW (got ${blinkCheck.state})`);
    check(blinkCheck.pendingCount === 1, `Pending blink count is 1 (got ${blinkCheck.pendingCount})`);
    check(
      Number.isFinite(blinkCheck.timerNum) && blinkCheck.timerNum > 0 && blinkCheck.timerNum < 2.0,
      `Countdown timer shows active < 2.00s countdown (got "${blinkCheck.timerText}")`
    );
    check(
      blinkCheck.bodyDataState === 'AWAITING_MEOW' &&
        blinkCheck.pendingHasDebt &&
        blinkCheck.statusPillText === 'MEOW REQUIRED',
      `Alert countdown styling activated (data-state=${blinkCheck.bodyDataState}, hasDebt=${blinkCheck.pendingHasDebt}, status="${blinkCheck.statusPillText}")`
    );

    const shot2 = path.join(SCREENSHOT_DIR, '02-blink-countdown.png');
    const shot2Bytes = await cdp.capturePng(shot2);
    console.log(`  Captured ${shot2} (${shot2Bytes} bytes)`);

    // ================= STEP C: SIMULATE MEOW -> MONITORING =================
    console.log('\n4c. Clicking Simulate Meow button within 2 seconds...');
    await cdp.clickSelector('#btn-sim-meow');
    await sleep(120);

    const meowCheck = await cdp.evaluate(`(() => {
      const snap = window.__BLINK_MEOW_APP__.getSnapshot();
      const toast = document.getElementById('meow-toast');
      const toastText = document.getElementById('meow-toast-text')?.textContent?.trim() || '';
      const toastOpacity = parseFloat(getComputedStyle(toast).opacity || '0');
      const transcriptMatched = document.getElementById('transcript-chip')?.classList.contains('matched') || false;
      return {
        state: snap.state,
        stats: snap.stats,
        toastVisibleClass: toast?.classList.contains('visible') || false,
        toastOpacity,
        toastText,
        transcriptMatched,
      };
    })()`);

    check(meowCheck.state === 'MONITORING', `State returned to MONITORING (got ${meowCheck.state})`);
    check(meowCheck.stats.streak >= 1, `stats.streak >= 1 (got ${meowCheck.stats.streak})`);
    check(meowCheck.stats.totalMeows >= 1, `stats.totalMeows >= 1 (got ${meowCheck.stats.totalMeows})`);
    check(
      typeof meowCheck.stats.lastReactionMs === 'number' && meowCheck.stats.lastReactionMs < 2000,
      `stats.lastReactionMs < 2000 (got ${meowCheck.stats.lastReactionMs}ms)`
    );
    check(
      meowCheck.toastVisibleClass && meowCheck.toastText.includes('MEOW ACCEPTED'),
      `Meow confirmation feedback visible (class=${meowCheck.toastVisibleClass}, text="${meowCheck.toastText}")`
    );

    const shot3 = path.join(SCREENSHOT_DIR, '03-meow-accepted.png');
    const shot3Bytes = await cdp.capturePng(shot3);
    console.log(`  Captured ${shot3} (${shot3Bytes} bytes)`);

    // ================= STEP D: SIMULATE BLINK + WAIT > 2.0s -> ALARM =================
    console.log('\n4d. Clicking Simulate Blink again and waiting ~2.25s for ALARM...');
    await sleep(450);
    await cdp.clickSelector('#btn-sim-blink');
    await waitFor(
      async () => {
        const snap = await cdp.evaluate('window.__BLINK_MEOW_APP__.getSnapshot()');
        return snap.state === 'AWAITING_MEOW';
      },
      { timeoutMs: 1500, label: 'AWAITING_MEOW before expiry' }
    );

    await sleep(2150);
    await waitFor(
      async () => {
        const ready = await cdp.evaluate(`(() => {
          const snap = window.__BLINK_MEOW_APP__.getSnapshot();
          const overlay = document.getElementById('alarm-overlay');
          const style = getComputedStyle(overlay);
          return (
            snap.state === 'ALARM' &&
            overlay.classList.contains('visible') &&
            parseFloat(style.opacity || '0') >= 0.99
          );
        })()`);
        return ready;
      },
      { timeoutMs: 2500, intervalMs: 40, label: 'ALARM state and overlay fade-in' }
    );
    await sleep(120);

    const alarmCheck = await cdp.evaluate(`(() => {
      const app = window.__BLINK_MEOW_APP__;
      const snap = app.getSnapshot();
      const overlay = document.getElementById('alarm-overlay');
      const style = getComputedStyle(overlay);
      const rect = overlay.getBoundingClientRect();
      const headline = document.getElementById('alarm-headline')?.textContent?.trim() || '';
      const sirenText = document.getElementById('alarm-siren-text')?.textContent?.trim() || '';
      const micBadge = document.getElementById('mic-badge')?.textContent?.trim() || '';

      let sirenActive = null;
      let sirenApiSource = 'missing';
      if (typeof app.isSirenActive === 'function') {
        sirenActive = Boolean(app.isSirenActive());
        sirenApiSource = 'app.isSirenActive()';
      } else if (typeof app.getAudioStatus === 'function') {
        sirenActive = Boolean(app.getAudioStatus()?.sirenActive);
        sirenApiSource = 'app.getAudioStatus().sirenActive';
      } else if (typeof snap.sirenActive === 'boolean') {
        sirenActive = snap.sirenActive;
        sirenApiSource = 'snapshot.sirenActive';
      }

      return {
        state: snap.state,
        alarmElapsedMs: snap.alarmElapsedMs,
        violations: snap.stats.violations,
        streak: snap.stats.streak,
        overlayVisibleClass: overlay.classList.contains('visible'),
        overlayAriaHidden: overlay.getAttribute('aria-hidden'),
        overlayVisibility: style.visibility,
        overlayOpacity: parseFloat(style.opacity || '0'),
        overlayBg: style.backgroundImage || style.backgroundColor,
        rect: {
          left: Math.round(rect.left),
          top: Math.round(rect.top),
          width: Math.round(rect.width),
          height: Math.round(rect.height),
        },
        headline,
        sirenText,
        micBadge,
        sirenActive,
        sirenApiSource,
      };
    })()`);

    check(alarmCheck.state === 'ALARM', `State entered ALARM after 2.00s timeout (got ${alarmCheck.state})`);
    check(
      alarmCheck.overlayVisibleClass &&
        alarmCheck.overlayAriaHidden === 'false' &&
        alarmCheck.overlayVisibility === 'visible' &&
        alarmCheck.overlayOpacity >= 0.9,
      `#alarm-overlay is visible (class=${alarmCheck.overlayVisibleClass}, vis=${alarmCheck.overlayVisibility}, opacity=${alarmCheck.overlayOpacity})`
    );
    check(
      alarmCheck.rect.left === 0 &&
        alarmCheck.rect.top === 0 &&
        alarmCheck.rect.width === VIEWPORT.width &&
        alarmCheck.rect.height === VIEWPORT.height,
      `#alarm-overlay spans full ${VIEWPORT.width}x${VIEWPORT.height} viewport (got ${JSON.stringify(alarmCheck.rect)})`
    );
    check(
      alarmCheck.headline.includes('WARNING!') &&
        (alarmCheck.overlayBg.includes('225, 14, 34') || alarmCheck.overlayBg.includes('165, 6, 22')),
      `Alarm overlay shows vivid red background and WARNING! text (headline="${alarmCheck.headline}")`
    );
    check(
      alarmCheck.sirenActive === true,
      `Audio engine reports sirenActive === true via ${alarmCheck.sirenApiSource} (got ${alarmCheck.sirenActive}, micBadge="${alarmCheck.micBadge}")`
    );

    const shot4 = path.join(SCREENSHOT_DIR, '04-warning-alarm.png');
    const shot4Bytes = await cdp.capturePng(shot4);
    console.log(`  Captured ${shot4} (${shot4Bytes} bytes)`);

    // ================= STEP E: ACKNOWLEDGE & RESET -> MONITORING =================
    console.log('\n4e. Clicking Acknowledge & Reset on alarm overlay...');
    await cdp.clickSelector('#btn-ack-alarm');
    await waitFor(
      async () => {
        const ready = await cdp.evaluate(`(() => {
          const overlay = document.getElementById('alarm-overlay');
          const style = getComputedStyle(overlay);
          return !overlay.classList.contains('visible') && parseFloat(style.opacity || '1') === 0;
        })()`);
        return ready;
      },
      { timeoutMs: 2000, intervalMs: 40, label: 'alarm overlay fade-out transition' }
    );
    await sleep(120);

    const resetCheck = await cdp.evaluate(`(() => {
      const app = window.__BLINK_MEOW_APP__;
      const snap = app.getSnapshot();
      const overlay = document.getElementById('alarm-overlay');
      const style = getComputedStyle(overlay);
      const micBadge = document.getElementById('mic-badge')?.textContent?.trim() || '';

      let sirenActive = null;
      let sirenApiSource = 'missing';
      if (typeof app.isSirenActive === 'function') {
        sirenActive = Boolean(app.isSirenActive());
        sirenApiSource = 'app.isSirenActive()';
      } else if (typeof app.getAudioStatus === 'function') {
        sirenActive = Boolean(app.getAudioStatus()?.sirenActive);
        sirenApiSource = 'app.getAudioStatus().sirenActive';
      } else if (typeof snap.sirenActive === 'boolean') {
        sirenActive = snap.sirenActive;
        sirenApiSource = 'snapshot.sirenActive';
      }

      return {
        state: snap.state,
        overlayVisibleClass: overlay.classList.contains('visible'),
        overlayAriaHidden: overlay.getAttribute('aria-hidden'),
        overlayVisibility: style.visibility,
        overlayOpacity: parseFloat(style.opacity || '0'),
        micBadge,
        sirenActive,
        sirenApiSource,
      };
    })()`);

    check(resetCheck.state === 'MONITORING', `State returned to MONITORING after acknowledge (got ${resetCheck.state})`);
    check(
      !resetCheck.overlayVisibleClass &&
        resetCheck.overlayAriaHidden === 'true' &&
        resetCheck.overlayOpacity === 0,
      `#alarm-overlay is hidden after acknowledge (class=${resetCheck.overlayVisibleClass}, opacity=${resetCheck.overlayOpacity})`
    );
    check(
      resetCheck.sirenActive === false,
      `Audio engine reports sirenActive === false via ${resetCheck.sirenApiSource} (got ${resetCheck.sirenActive}, micBadge="${resetCheck.micBadge}")`
    );

    // ================= RUNTIME & NETWORK HEALTH =================
    console.log('\n5. Checking console errors, uncaught exceptions, and network status...');
    check(
      consoleErrors.length === 0,
      `Zero console errors (found ${consoleErrors.length}${consoleErrors.length ? ': ' + JSON.stringify(consoleErrors) : ''})`
    );
    check(
      uncaughtExceptions.length === 0,
      `Zero uncaught exceptions (found ${uncaughtExceptions.length}${uncaughtExceptions.length ? ': ' + JSON.stringify(uncaughtExceptions) : ''})`
    );
    check(
      httpErrors.length === 0,
      `Zero HTTP >= 400 responses (found ${httpErrors.length}${httpErrors.length ? ': ' + JSON.stringify(httpErrors) : ''})`
    );
    check(
      networkFailures.length === 0,
      `Zero Network.loadingFailed events (found ${networkFailures.length}${networkFailures.length ? ': ' + JSON.stringify(networkFailures) : ''})`
    );

    console.log('\nLayout bounding boxes (1440x900):', JSON.stringify(monitorCheck.boxes));

    if (failures.length > 0) {
      console.error(`\nE2E verification FAILED with ${failures.length} issue(s).`);
      process.exitCode = 1;
    } else {
      console.log('\nALL E2E VERIFICATION CHECKS PASSED!');
    }
  } finally {
    if (cdp) cdp.close();
    if (chrome) await chrome.stop();
    if (server) await server.stop();
    await removeDirWithRetry(userDataDir);
  }
}

run().catch((err) => {
  console.error('\nFatal E2E runner error:', err);
  process.exit(1);
});
