// Runs the note model beside the page, on 256 samples (16 ms) at a time, from one source at once:
// 'piano' makes the sound here against the clock, so a slow speaker cannot delay it; 'mic' takes what the audio thread hears.
importScripts('vendor/ort.wasm.min.js', 'tracker.js', 'synth.js', 'tables.js');
ort.env.wasm.numThreads = 1;
ort.env.wasm.wasmPaths = new URL('vendor/', location.href).href;
const bytes = n => new Uint8Array(table(n).buffer);
const now = () => performance.timeOrigin + performance.now();
let session, state, tracker = new Tracker(), queue = [], busy = false, sounding = null, firm = '', cost = [];
let source = 'off', synth = new Synth(), zero = 0, noise = 0, clock = null, micCount = 0;

const fresh = () => {
  const meta = [4096 - 256]; // state0 is audio; the rest are layers, 80 channels by 88 keys, with the frames each one keeps
  const frames = [2, 0, 1, 4, 0, 1, 8, 1, 2], s = { state0: new ort.Tensor('float32', new Float32Array(meta[0]), [1, meta[0]]) };
  frames.forEach((n, i) => s['state' + (i + 1)] = new ort.Tensor('float32', new Float32Array(80 * n * 88), [1, 80, n, 88]));
  return s;
};
function reset() { queue = []; if (session) state = fresh(); sounding = null; firm = ''; tracker = new Tracker(tracker.guess, tracker.sure); }
function tick() { // make every whole step of sound that time has reached
  const due = (now() - zero) * 16;
  if (due - synth.count > 16000) { zero += (due - synth.count) / 16; return; } // the computer slept: do not race to catch up
  while (synth.count + 256 <= (now() - zero) * 16) {
    const pcm = new Float32Array(256);
    synth.fill(pcm);
    if (noise) for (let i = 0; i < 256; i++) pcm[i] += (Math.random() - 0.5) * noise;
    queue.push({ pcm, end: synth.count });
  }
  run();
}
async function run() {
  if (busy || !session) return;
  busy = true;
  while (queue.length) {
    const { pcm, end } = queue.shift(), from = source, t = performance.now(), feed = { pcm: new ort.Tensor('float32', pcm, [1, 256]) };
    for (const n of session.inputNames) if (n !== 'pcm') feed[n] = state[n];
    const out = await session.run(feed);
    if (from !== source) continue; // the source changed meanwhile: this answer is about the old one
    for (const n of session.outputNames) if (n.startsWith('next')) state['state' + n.slice(4)] = out[n];
    cost.push(performance.now() - t);
    const events = tracker.step(out.guess.data, out.sure.data), on = [];
    out.sounding.data.forEach((p, k) => { if (p > (sounding?.has(k) ? 0.3 : 0.5)) on.push(k); });
    const surely = []; // ringing without doubt: a struck note that never gets here was most likely imagined
    out.sounding.data.forEach((p, k) => { if (p > 0.7) surely.push(k + 21); });
    const changed = surely.join() !== firm || !sounding || on.length !== sounding.size || on.some(k => !sounding.has(k));
    sounding = new Set(on); firm = surely.join();
    if (events.length || changed) postMessage({ type: 'heard', events, sounding: on.map(k => k + 21), firm: surely, end, at: now() });
    if (cost.length === 60) { cost.sort((a, b) => a - b); postMessage({ type: 'cost', median: cost[30], worst: cost[59], behind: queue.length }); cost = []; }
  }
  busy = false;
}
onmessage = async ({ data }) => {
  if (data.type === 'port') data.port.onmessage = e => { if (source === 'mic') { queue.push({ pcm: e.data, end: micCount += 256 }); run(); } };
  if (data.type === 'source') {
    source = data.name; clearInterval(clock); reset();
    if (source === 'piano') { synth = new Synth(); synth.bank(data.keys, data.pcm); zero = now(); clock = setInterval(tick, 4); }
  }
  if (data.type === 'on' && source === 'piano') postMessage({ type: 'started', id: data.id, start: synth.on({ ...data, at: Math.round((data.t - zero) * 16) }) });
  if (data.type === 'off') synth.off(data.midi);
  if (data.type === 'noise') noise = data.level;
  if (data.type === 'knobs') { tracker.guess = data.guess; tracker.sure = data.sure; }
  if (data.type === 'model') {
    try {
      const s = await ort.InferenceSession.create(data.url, { executionProviders: ['wasm'], graphOptimizationLevel: 'all', externalData: [{ path: 'long', data: bytes(4096) }, { path: 'quick', data: bytes(512) }] });
      while (busy) await new Promise(r => setTimeout(r, 2));
      session = s; reset();
      postMessage({ type: 'ready', info: data.info });
    } catch (e) { postMessage({ type: 'error', message: e.message }); }
  }
};
