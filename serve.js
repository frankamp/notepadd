// Local dev server with live reload. Run: node serve.js
const http = require('http'), fs = require('fs'), path = require('path');
const ROOT = path.join(__dirname, 'prototypes'), PORT = process.env.PORT || 8123;
const TYPE = { '.html': 'text/html; charset=utf-8', '.js': 'text/javascript; charset=utf-8', '.css': 'text/css; charset=utf-8', '.woff2': 'font/woff2', '.txt': 'text/plain; charset=utf-8', '.mjs': 'text/javascript; charset=utf-8', '.wasm': 'application/wasm', '.json': 'application/json' };
// Reloads on a file change, and also when the server comes back after a restart.
const CLIENT = `<script>{let lost;const s=new EventSource('/__reload');s.onmessage=()=>location.reload();s.onerror=()=>lost=1;s.onopen=()=>lost&&location.reload()}</script>`;
const TAKES = path.join(__dirname, 'ml', 'data', 'raw');
const FILE = /^([A-G]#?[0-8]_[0-9]|[0-9]{2})\.wav$/, PACK = /^[a-z0-9-]{1,40}$/;

// Recordings for training. Only this page may call it: other sites can also reach localhost.
function takes(req, res, url) {
  const send = (code, body) => res.writeHead(code, { 'Content-Type': 'application/json', 'Cache-Control': 'no-store' }).end(JSON.stringify(body));
  const hosts = [`localhost:${PORT}`, `127.0.0.1:${PORT}`];
  if (!hosts.includes(req.headers.host)) return send(403, { error: 'wrong host' });
  if (req.method !== 'GET' && !hosts.some(h => req.headers.origin === 'http://' + h)) return send(403, { error: 'wrong origin' });
  const pack = url.searchParams.get('pack') || '', file = url.searchParams.get('file');
  if (!PACK.test(pack) || (file !== null && file !== 'takes.json' && !FILE.test(file))) return send(400, { error: 'bad name' });
  const dir = path.join(TAKES, pack);
  if (req.method === 'GET') {
    if (file) return fs.readFile(path.join(dir, file), (e, d) => e ? send(404, { error: 'none' }) : res.writeHead(200, { 'Cache-Control': 'no-store' }).end(d));
    let names = [], meta = {};
    try { names = fs.readdirSync(dir).filter(f => FILE.test(f)); } catch {}
    try { meta = JSON.parse(fs.readFileSync(path.join(dir, 'takes.json'))); } catch {}
    return send(200, { files: names, meta });
  }
  if (req.method !== 'PUT' || !file) return send(405, { error: 'PUT a file' });
  const parts = []; let size = 0;
  req.on('data', c => { size += c.length; if (size > 8e6) { send(413, { error: 'too big' }); req.destroy(); } else parts.push(c); });
  req.on('end', () => {
    try {
      fs.mkdirSync(dir, { recursive: true });
      const tmp = path.join(dir, `.${file}.part`); // never leave half a recording
      fs.writeFileSync(tmp, Buffer.concat(parts));
      fs.renameSync(tmp, path.join(dir, file));
      send(200, { ok: true });
    } catch (e) { send(500, { error: e.message }); }
  });
}
const open = new Set();
let timer;
fs.watch(ROOT, { recursive: true }, (event, name) => {
  if (name && name.startsWith('models')) return; // the Lab page picks up new models itself
  clearTimeout(timer);
  timer = setTimeout(() => open.forEach(r => r.write('data: reload\n\n')), 80);
});
http.createServer((req, res) => {
  const url = req.url.split('?')[0];
  if (url === '/api/takes') return takes(req, res, new URL(req.url, 'http://localhost'));
  if (url === '/__reload') {
    res.writeHead(200, { 'Content-Type': 'text/event-stream', 'Cache-Control': 'no-store' });
    res.write('retry: 500\n\n');
    open.add(res);
    return req.on('close', () => open.delete(res));
  }
  if (url === '/favicon.ico') return res.writeHead(204).end();
  let file;
  try { file = path.join(ROOT, decodeURIComponent(url)); } catch { return res.writeHead(400).end(); }
  if (file.endsWith(path.sep)) file += 'index.html';
  if (!file.startsWith(ROOT + path.sep)) return res.writeHead(403).end();
  fs.readFile(file, (err, data) => {
    if (err) return res.writeHead(404).end('Not found');
    const ext = path.extname(file);
    res.writeHead(200, { 'Content-Type': TYPE[ext] || 'application/octet-stream', 'Cache-Control': 'no-store' });
    res.end(ext === '.html' ? data + CLIENT : data);
  });
}).listen(PORT, '127.0.0.1', () => console.log(`http://localhost:${PORT}`));
