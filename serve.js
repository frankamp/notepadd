// Local dev server with live reload. Run: node serve.js
const http = require('http'), fs = require('fs'), path = require('path');
const ROOT = path.join(__dirname, 'prototypes'), PORT = process.env.PORT || 8123;
const TYPE = { '.html': 'text/html; charset=utf-8', '.js': 'text/javascript; charset=utf-8', '.css': 'text/css; charset=utf-8', '.woff2': 'font/woff2', '.txt': 'text/plain; charset=utf-8' };
// Reloads on a file change, and also when the server comes back after a restart.
const CLIENT = `<script>{let lost;const s=new EventSource('/__reload');s.onmessage=()=>location.reload();s.onerror=()=>lost=1;s.onopen=()=>lost&&location.reload()}</script>`;
const open = new Set();
let timer;
fs.watch(ROOT, { recursive: true }, () => {
  clearTimeout(timer);
  timer = setTimeout(() => open.forEach(r => r.write('data: reload\n\n')), 80);
});
http.createServer((req, res) => {
  const url = req.url.split('?')[0];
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
