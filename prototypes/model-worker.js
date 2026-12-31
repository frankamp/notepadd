// Runs the note model beside the page. Audio arrives straight from the audio thread, 256 samples (16 ms) at a time.
importScripts('vendor/ort.wasm.min.js', 'tracker.js');
ort.env.wasm.numThreads = 1;
ort.env.wasm.wasmPaths = new URL('vendor/', location.href).href;
const now = () => performance.timeOrigin + performance.now();
let session, state, tracker = new Tracker(), queue = [], busy = false, sounding = null, cost = [];

const fresh = () => {
  const meta = [4096 - 256]; // state0 is audio; the rest are layers, 80 channels by 88 keys, with the frames each one keeps
  const frames = [2, 0, 1, 4, 0, 1, 8, 1, 2], s = { state0: new ort.Tensor('float32', new Float32Array(meta[0]), [1, meta[0]]) };
  frames.forEach((n, i) => s['state' + (i + 1)] = new ort.Tensor('float32', new Float32Array(80 * n * 88), [1, 80, n, 88]));
  return s;
};
async function run() {
  if (busy || !session) return;
  busy = true;
  while (queue.length) {
    const { pcm, end } = queue.shift(), t = performance.now(), feed = { pcm: new ort.Tensor('float32', pcm, [1, 256]) };
    for (const n of session.inputNames) if (n !== 'pcm') feed[n] = state[n];
    const out = await session.run(feed);
    for (const n of session.outputNames) if (n.startsWith('next')) state['state' + n.slice(4)] = out[n];
    cost.push(performance.now() - t);
    const events = tracker.step(out.guess.data, out.sure.data), on = [];
    out.sounding.data.forEach((p, k) => { if (p > (sounding?.has(k) ? 0.3 : 0.5)) on.push(k); });
    const changed = !sounding || on.length !== sounding.size || on.some(k => !sounding.has(k));
    sounding = new Set(on);
    if (events.length || changed) postMessage({ type: 'heard', events, sounding: on.map(k => k + 21), end, at: now() });
    if (cost.length === 60) { cost.sort((a, b) => a - b); postMessage({ type: 'cost', median: cost[30], worst: cost[59], behind: queue.length }); cost = []; }
  }
  busy = false;
}
onmessage = async ({ data }) => {
  if (data.type === 'port') data.port.onmessage = e => { queue.push(e.data); run(); };
  if (data.type === 'knobs') { tracker.guess = data.guess; tracker.sure = data.sure; }
  if (data.type === 'model') {
    try {
      const s = await ort.InferenceSession.create(data.url, { executionProviders: ['wasm'], graphOptimizationLevel: 'all' });
      while (busy) await new Promise(r => setTimeout(r, 2));
      queue = []; session = s; state = fresh(); sounding = null; tracker = new Tracker(tracker.guess, tracker.sure);
      postMessage({ type: 'ready', info: data.info });
    } catch (e) { postMessage({ type: 'error', message: e.message }); }
  }
};
