import http from 'node:http';
import fs from 'node:fs/promises';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const PORT = Number(process.env.PORT || 3456);
const HOST = process.env.HOST || '127.0.0.1';

const MIME_TYPES = {
  '.html': 'text/html; charset=utf-8',
  '.css': 'text/css; charset=utf-8',
  '.js': 'application/javascript; charset=utf-8',
  '.mjs': 'application/javascript; charset=utf-8',
  '.json': 'application/json; charset=utf-8',
  '.svg': 'image/svg+xml',
  '.png': 'image/png',
  '.jpg': 'image/jpeg',
  '.ico': 'image/x-icon',
  '.wasm': 'application/wasm',
  '.task': 'application/octet-stream',
};

const MEDIAPIPE_ROOT = path.join(__dirname, 'node_modules', '@mediapipe', 'tasks-vision');

function resolveFilePath(urlPathname) {
  let decoded;
  try {
    decoded = decodeURIComponent(urlPathname);
  } catch {
    return null;
  }

  if (decoded === '/' || decoded === '') {
    return path.join(__dirname, 'index.html');
  }

  // Expose local @mediapipe/tasks-vision assets cleanly under /vendor/mediapipe/
  if (decoded.startsWith('/vendor/mediapipe/')) {
    const rel = decoded.slice('/vendor/mediapipe/'.length);
    const candidate = path.resolve(MEDIAPIPE_ROOT, rel);
    if (!candidate.startsWith(path.resolve(MEDIAPIPE_ROOT))) return null;
    return candidate;
  }

  const cleanRel = decoded.replace(/^\/+/, '');
  const candidate = path.resolve(__dirname, cleanRel);
  if (!candidate.startsWith(path.resolve(__dirname))) return null;
  return candidate;
}

export function createServer() {
  return http.createServer(async (req, res) => {
    try {
      const reqUrl = new URL(req.url || '/', `http://${req.headers.host || 'localhost'}`);

      if (reqUrl.pathname === '/api/health') {
        let localModel = false;
        let localWasm = false;
        try {
          await fs.access(path.join(__dirname, 'models', 'face_landmarker.task'));
          localModel = true;
        } catch {}
        try {
          await fs.access(path.join(MEDIAPIPE_ROOT, 'vision_bundle.mjs'));
          localWasm = true;
        } catch {}
        res.writeHead(200, { 'Content-Type': 'application/json; charset=utf-8', 'Cache-Control': 'no-store' });
        res.end(JSON.stringify({ ok: true, localModel, localWasm }));
        return;
      }

      const filePath = resolveFilePath(reqUrl.pathname);
      if (!filePath) {
        res.writeHead(403, { 'Content-Type': 'text/plain; charset=utf-8' });
        res.end('Forbidden');
        return;
      }

      let stat;
      try {
        stat = await fs.stat(filePath);
      } catch {
        res.writeHead(404, { 'Content-Type': 'text/plain; charset=utf-8' });
        res.end('Not Found');
        return;
      }

      if (!stat.isFile()) {
        res.writeHead(404, { 'Content-Type': 'text/plain; charset=utf-8' });
        res.end('Not Found');
        return;
      }

      const ext = path.extname(filePath).toLowerCase();
      const contentType = MIME_TYPES[ext] || 'application/octet-stream';
      const data = await fs.readFile(filePath);
      res.writeHead(200, {
        'Content-Type': contentType,
        'Content-Length': data.length,
        'Cache-Control': ext === '.wasm' || ext === '.task' ? 'public, max-age=86400' : 'no-store',
      });
      res.end(data);
    } catch (err) {
      res.writeHead(500, { 'Content-Type': 'text/plain; charset=utf-8' });
      res.end(`Internal Server Error: ${err.message}`);
    }
  });
}

const isDirectRun = process.argv[1] && path.resolve(process.argv[1]) === path.resolve(fileURLToPath(import.meta.url));
if (isDirectRun) {
  const server = createServer();
  server.listen(PORT, HOST, () => {
    console.log(`BLINK_MEOW_SERVER_READY http://${HOST}:${PORT}`);
  });
}
