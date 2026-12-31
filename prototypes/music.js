// Shared engine for the prototypes. Plain script: everything hangs off `M`.
// Pitches are spelled as positions on the line of fifths: F=-1 C=0 G=1 ... F#=6, Bb=-2.
// Two small things browsers before 2022 lack, for older phones.
if (![].at) Object.defineProperty(Array.prototype, 'at', { value(i) { return this[i < 0 ? this.length + i : i]; } });
if (![].findLastIndex) Object.defineProperty(Array.prototype, 'findLastIndex', { value(f) { let i = this.length; while (i-- && !f(this[i], i, this)); return i; } });
const M = (() => {
  const mod = (a, n) => ((a % n) + n) % n;

  // ---------- spelling ----------
  const letter = l => 'FCGDAEB'[mod(l + 1, 7)];
  const acc = l => Math.floor((l + 1) / 7);
  const ACC = { '-2': '𝄫', '-1': '♭', 0: '', 1: '♯', 2: '𝄪' };
  const name = l => letter(l) + (ACC[acc(l)] ?? '');
  const spellIn = (midi, key) => {
    for (let l = key - 3; l <= key + 8; l++) if (mod(7 * l, 12) === mod(midi, 12)) return l;
  };
  const octave = (midi, l) => Math.floor((midi - acc(l)) / 12) - 1;
  const step = (midi, l) => octave(midi, l) * 7 + 'CDEFGAB'.indexOf(letter(l));
  const full = (midi, l) => name(l) + octave(midi, l);

  // ---------- chords ----------
  // semitones above the root -> distance on the line of fifths
  const Q = [
    ['', 'major', { 0: 0, 4: 4, 7: 1 }],
    ['m', 'minor', { 0: 0, 3: -3, 7: 1 }],
    ['7', 'dominant seventh', { 0: 0, 4: 4, 7: 1, 10: -2 }],
    ['maj7', 'major seventh', { 0: 0, 4: 4, 7: 1, 11: 5 }],
    ['m7', 'minor seventh', { 0: 0, 3: -3, 7: 1, 10: -2 }],
    ['dim', 'diminished', { 0: 0, 3: -3, 6: -6 }],
    ['aug', 'augmented', { 0: 0, 4: 4, 8: 8 }],
    ['sus4', 'suspended fourth', { 0: 0, 5: -1, 7: 1 }],
    ['sus2', 'suspended second', { 0: 0, 2: 2, 7: 1 }],
    ['m7♭5', 'half-diminished', { 0: 0, 3: -3, 6: -6, 10: -2 }],
    ['dim7', 'diminished seventh', { 0: 0, 3: -3, 6: -6, 9: -9 }],
    ['6', 'major sixth', { 0: 0, 4: 4, 7: 1, 9: 3 }],
    ['m6', 'minor sixth', { 0: 0, 3: -3, 7: 1, 9: 3 }],
    ['add9', 'added ninth', { 0: 0, 2: 2, 4: 4, 7: 1 }],
    ['9', 'dominant ninth', { 0: 0, 2: 2, 4: 4, 7: 1, 10: -2 }],
    ['maj9', 'major ninth', { 0: 0, 2: 2, 4: 4, 7: 1, 11: 5 }],
    ['m9', 'minor ninth', { 0: 0, 2: 2, 3: -3, 7: 1, 10: -2 }],
  ];
  const INTERVAL = ['octave', 'minor second', 'major second', 'minor third', 'major third', 'perfect fourth',
    'tritone', 'perfect fifth', 'minor sixth', 'major sixth', 'minor seventh', 'major seventh'];

  function analyse(midis, key = 0) {
    const ms = [...new Set(midis)].sort((a, b) => a - b);
    const plain = ms.map(m => ({ midi: m, l: spellIn(m, key) }));
    if (!ms.length) return { notes: [], name: '', detail: '' };
    const pcs = [...new Set(ms.map(m => m % 12))];
    if (pcs.length === 1)
      return { notes: plain, name: name(plain[0].l), detail: plain.map(n => full(n.midi, n.l)).join(' and ') };
    if (pcs.length === 2)
      return { notes: plain, name: pcs.map(p => name(spellIn(p, key))).join(' '), detail: INTERVAL[mod(ms.at(-1) - ms[0], 12)] || 'octave' };
    for (const root of pcs) { // bass note is tried first
      const rel = new Set(pcs.map(p => mod(p - root, 12)));
      const q = Q.find(([, , t]) => Object.keys(t).length === rel.size && [...rel].every(r => r in t));
      if (!q) continue;
      let r = spellIn(root, key);
      const diatonic = r >= key - 1 && r <= key + 5;
      if (!diatonic && r > 6 && 4 in q[2]) r -= 12; // D♭ major rather than C♯ major
      const notes = ms.map(m => ({ midi: m, l: r + q[2][mod(m - root, 12)] }));
      const slash = notes[0].l === r ? '' : '/' + name(notes[0].l);
      return { notes, name: name(r) + q[0] + slash, detail: `${name(r)} ${q[1]}`, inversion: Object.keys(q[2]).map(Number).indexOf(mod(ms[0] - root, 12)), size: rel.size, chord: true };
    }
    return { notes: plain, name: plain.map(n => name(n.l)).join(' '), detail: 'no common chord name' };
  }

  // Usual fingering for a close-position triad or seventh chord; null when there isn't one.
  function pianoFingers(a) {
    const n = a.notes.length;
    if (!a.chord || n !== a.size || a.notes.at(-1).midi - a.notes[0].midi > 12) return null;
    if (n === 3) return { right: a.inversion === 1 ? [1, 2, 5] : [1, 3, 5], left: a.inversion === 2 ? [5, 2, 1] : [5, 3, 1] };
    if (n === 4 && a.inversion === 0) return { right: [1, 2, 3, 5], left: [5, 3, 2, 1] };
    return null;
  }

  // ---------- staff ----------
  const CLEF = {
    treble: { glyph: '\uE050', at: 2, bottom: 30, sharps: [8, 5, 9, 6, 3, 7, 4], flats: [4, 7, 3, 6, 2, 5, 1] },
    bass: { glyph: '\uE062', at: 6, bottom: 18, sharps: [6, 3, 7, 4, 1, 5, 2], flats: [2, 5, 1, 4, 0, 3, -1] },
    tenor: { glyph: '\uE05C', at: 6, bottom: 22, sharps: [2, 6, 3, 7, 4, 8, 5], flats: [5, 8, 4, 7, 3, 6, 2] },
  };
  const GLYPH = { '-2': '\uE264', '-1': '\uE260', 0: '\uE261', 1: '\uE262', 2: '\uE263' };
  const keyAcc = (l, key) => { // accidental the key signature already gives this letter
    const base = mod(l + 1, 7);
    return key > 0 && base < key ? 1 : key < 0 && base >= 7 + key ? -1 : 0;
  };

  // cols: [{notes:[{midi,l,cls}], label, cls}]
  // tight: no spare room above and below. box [w, h]: draw the lines wide enough to fill it. from: number of the first column.
  function staff({ clef = 'grand', key = 0, cols = [], gap = 60, minWidth = 0, labels = false, guides = [], fit = false, tight = false, box = null, from = 0 }) {
    const staves = clef === 'grand' ? [{ ...CLEF.treble, y: 110 }, { ...CLEF.bass, y: 210 }] : [{ ...CLEF[clef], y: 110 }];
    const x0 = 48 + Math.abs(key) * 10 + 34;
    const H = staves.at(-1).y + (labels ? 72 : 60);
    const t = (x, y, g, c = '') => `<text class="mus ${c}" x="${x}" y="${y}">${g}</text>`;
    let s = '', top = 0, low = H, labelAt = H - 14; // fit: grow the drawing for notes far off the staff
    if (fit || tight) {
      const room = tight ? 14 : 25;
      if (tight) { top = 48; low = staves.at(-1).y + (clef === 'treble' ? 24 : 14); }
      for (const n of cols.flatMap(c => c.notes)) {
        const st = staves.length > 1 && n.midi < 60 ? staves[1] : staves[0], y = st.y - (step(n.midi, n.l) - st.bottom) * 5;
        top = Math.min(top, y - room); low = Math.max(low, y + room);
      }
      if (tight && labels) { labelAt = low + 16; low += 26; }
    }
    const W = Math.max(minWidth, x0 + cols.length * gap, box && box[1] > 0 ? (low - top) * box[0] / box[1] : 0);
    for (const st of staves) {
      for (let i = 0; i < 5; i++) s += `<line class="ln" x1="0" x2="${W}" y1="${st.y - i * 10}" y2="${st.y - i * 10}"/>`;
      s += t(8, st.y - st.at * 5, st.glyph);
      const sig = key > 0 ? st.sharps : st.flats;
      for (let i = 0; i < Math.abs(key); i++) s += t(44 + i * 10, st.y - sig[i] * 5, GLYPH[Math.sign(key)]);
    }
    if (staves.length > 1) s += `<line class="ln" x1="0.5" x2="0.5" y1="70" y2="210"/>`;
    for (const n of guides) { // a band at the height of the note being copied
      const st = staves.length > 1 && n.midi < 60 ? staves[1] : staves[0];
      s += `<rect class="guide" x="0" width="${W}" y="${st.y - (step(n.midi, n.l) - st.bottom) * 5 - 5}" height="10"/>`;
    }
    cols.forEach((c, i) => {
      const cx = x0 + i * gap;
      let prev = null, shifted = false, columns = [];
      let g = '';
      for (const n of c.notes) {
        const st = staves.length > 1 && n.midi < 60 ? staves[1] : staves[0];
        const sp = step(n.midi, n.l) - st.bottom, y = st.y - sp * 5;
        shifted = prev !== null && sp + st.bottom - prev <= 1 && !shifted;
        prev = sp + st.bottom;
        const x = cx + (shifted ? 12 : 0);
        for (let k = -2; k >= sp; k -= 2) g += `<line class="ln" x1="${x - 5}" x2="${x + 17}" y1="${st.y - k * 5}" y2="${st.y - k * 5}"/>`;
        for (let k = 10; k <= sp; k += 2) g += `<line class="ln" x1="${x - 5}" x2="${x + 17}" y1="${st.y - k * 5}" y2="${st.y - k * 5}"/>`;
        g += t(x, y, '\uE0A4', 'head ' + (n.cls || ''));
        if (acc(n.l) !== keyAcc(n.l, key)) {
          let col = columns.findIndex(top => prev - top >= 6);
          if (col < 0) col = columns.length;
          columns[col] = prev;
          g += t(cx - 13 - col * 11, y, GLYPH[acc(n.l)], 'head ' + (n.cls || ''));
        }
      }
      if (c.label) g += `<text class="lab" x="${cx + 6}" y="${labelAt}">${c.label}</text>`;
      s += `<g class="col ${c.cls || ''}" data-i="${from + i}">${g}</g>`;
    });
    return `<svg class="staff" viewBox="0 ${top} ${W} ${low - top}" width="${W}" height="${low - top}" role="img" aria-label="${cols.at(-1)?.label || 'staff'}">${s}</svg>`;
  }

  // For a phone: the music runs over as many lines as it needs, like a printed page, and fills the box.
  // whole: as large as possible with everything in view. Otherwise the size stays put and the page scrolls.
  function page(el, { cols, gap = 46, whole = false, ...o }) {
    const w = el.clientWidth, h = el.clientHeight, x0 = 82 + Math.abs(o.key || 0) * 10, tall = (o.clef || 'grand') === 'grand' ? 205 : 112;
    if (!w || !h) return '';
    const fits = z => Math.max(1, Math.floor((w / z - x0 - 24) / gap) + 1);
    let z;
    if (whole) for (z = 2.4; z > .9 && Math.ceil(cols.length / fits(z)) * tall * z > h; z -= .05);
    else z = Math.min(1.5, Math.max(.8, h / tall / Math.max(1, Math.round(h / tall / 1.1))));
    const n = fits(z), rows = [];
    for (let i = 0; i === 0 || i < cols.length; i += n) rows.push(cols.slice(i, i + n));
    return rows.map((r, i) => staff({ ...o, cols: r, gap: Math.min(gap, (w / z - x0) / r.length), minWidth: w / z, tight: true, labels: true, from: i * n }).replace('<svg ', '<svg style="width:100%;height:auto" ')).join('');
  }
  // Press the music and drag: sideways walks through the keys, one sharp or flat at a time;
  // up is the right hand and down the left, where a page has fingerings (onHand).
  let setKey = null; // {now, to(k)}, from setup
  function dragStaff(el, onHand) {
    const order = KEYS.map(k => k[1]).sort((a, b) => a - b), label = k => KEYS.find(q => q[1] === k)[0];
    const show = document.createElement('div'); show.className = 'choice'; document.body.append(show);
    let at = null, axis = '', first = 0, gone;
    el.style.touchAction = onHand ? 'none' : 'pan-y';
    const say = html => { clearTimeout(gone); const r = el.getBoundingClientRect(); show.innerHTML = html; show.style.cssText = `left:${r.left}px;width:${r.width}px;top:${Math.max(4, r.top - 20)}px`; show.classList.add('on'); };
    const keys = i => say([-2, -1, 0, 1, 2].map(d => { const k = order[i + d]; return d ? `<span>${k === undefined ? '' : label(k).split(' ')[0]}</span>` : `<b>${label(k)}</b>`; }).join(''));
    el.addEventListener('pointerdown', e => { if (e.isPrimary && e.button === 0 && !e.target.closest('button')) { at = [e.clientX, e.clientY]; axis = ''; first = order.indexOf(setKey.now); } });
    el.addEventListener('pointermove', e => {
      if (!at || !e.isPrimary) return;
      const dx = e.clientX - at[0], dy = e.clientY - at[1];
      if (!axis) {
        if (Math.max(Math.abs(dx), Math.abs(dy)) < 12) return;
        axis = Math.abs(dx) >= Math.abs(dy) ? 'x' : 'y';
        if (axis === 'y' && !onHand) return at = null; // scrolling
        el.setPointerCapture(e.pointerId);
      }
      if (axis === 'x') {
        const i = Math.max(0, Math.min(order.length - 1, first + Math.round(dx / 32)));
        if (order[i] !== setKey.now) setKey.to(order[i]);
        keys(i);
      } else if (Math.abs(dy) > 24) { const h = dy < 0 ? 'right' : 'left'; onHand(h); say(`<b>${h === 'right' ? 'Right' : 'Left'} hand</b>`); }
    });
    const end = () => { at = null; clearTimeout(gone); gone = setTimeout(() => show.classList.remove('on'), 500); };
    el.addEventListener('pointerup', end); el.addEventListener('pointercancel', end);
    el.addEventListener('click', e => { if (axis) { e.stopPropagation(); axis = ''; } }, true); // a drag is not a tap on a note
  }
  // How a page works. On a phone it would cover the music, so there it shows on the first visit only.
  function hint(text) {
    try { const k = 'hint ' + location.pathname; if (PHONE_SIZE.matches) { if (localStorage[k]) return; localStorage[k] = 1; } } catch {}
    document.getElementById('status').textContent = text;
  }
  const onSize = (el, f) => new ResizeObserver(f).observe(el);

  // ---------- pitch from audio (YIN), one note at a time ----------
  function detect(buf, sr, lo = 55, hi = 2100) {
    let rms = 0;
    for (const v of buf) rms += v * v;
    if (Math.sqrt(rms / buf.length) < 0.008) return null;
    const max = Math.min(Math.floor(sr / lo), buf.length >> 1), min = Math.max(2, Math.floor(sr / hi)), W = buf.length - max;
    const d = new Float32Array(max + 1);
    let sum = 0;
    d[0] = 1;
    for (let tau = 1; tau <= max; tau++) {
      let e = 0;
      for (let i = 0; i < W; i++) { const x = buf[i] - buf[i + tau]; e += x * x; }
      sum += e;
      d[tau] = sum ? e * tau / sum : 1;
    }
    for (let tau = min; tau < max; tau++) {
      if (d[tau] >= 0.15) continue;
      while (tau + 1 < max && d[tau + 1] < d[tau]) tau++;
      const a = d[tau - 1], b = d[tau], c = d[tau + 1], den = a - 2 * b + c;
      return sr / (tau + (den ? (a - c) / (2 * den) : 0));
    }
    return null;
  }

  // ---------- input ----------
  const held = new Map(), listeners = [];
  const input = { held, latch: false, sound: true, base: 60, cents: null, tune: {}, finder: null, ear: null, deafUntil: 0 };
  let ctx;
  const audio = () => { ctx ||= new AudioContext(); if (ctx.state === 'suspended') ctx.resume(); return ctx; };
  function tone(midi) {
    const a = audio(), o = a.createOscillator(), g = a.createGain(), now = a.currentTime;
    o.type = 'triangle';
    o.frequency.value = 440 * 2 ** ((midi - 69) / 12);
    g.gain.setValueAtTime(0, now);
    g.gain.linearRampToValueAtTime(0.18, now + 0.01);
    g.gain.exponentialRampToValueAtTime(0.0001, now + 1.6);
    o.connect(g).connect(a.destination);
    o.start(); o.stop(now + 1.7);
    input.deafUntil = performance.now() + 1500; // keep the microphone from hearing the app itself
  }
  const hear = midis => midis.forEach(tone); // sound only: does not count as playing
  const emit = (type, midi, src) => listeners.forEach(f => f({ type, midi, src, held: [...held.keys()] }));
  function on(midi, src = 'screen') {
    // real playing replaces anything left held on the screen
    if (src === 'midi' || src === 'mic' || src === 'keys') for (const [m, from] of held) if (from === 'screen' || from === 'silent') held.delete(m);
    if (held.has(midi)) return;
    held.set(midi, src);
    if (input.sound && src !== 'midi' && src !== 'mic' && src !== 'silent') tone(midi);
    emit('on', midi, src);
  }
  function off(midi, src) { if (held.delete(midi)) emit('off', midi, src); }
  const clear = () => [...held.keys()].forEach(m => off(m));
  const press = m => { if (input.latch && held.has(m)) off(m, 'unlatch'); else on(m); };
  const release = m => { if (!input.latch) off(m); };

  function computerKeys() {
    const K = 'awsedftgyhujkolp;', down = new Map();
    addEventListener('keydown', e => {
      if (e.repeat || e.metaKey || e.ctrlKey || e.altKey || /^(SELECT|INPUT)$/.test(e.target.tagName)) return;
      const k = e.key.toLowerCase(), i = K.indexOf(k);
      if (k === 'z' || k === 'x') { input.base = Math.min(84, Math.max(24, input.base + (k === 'z' ? -12 : 12))); return; }
      if (k === 'escape') return clear();
      if (i < 0) return;
      down.set(k, input.base + i);
      on(input.base + i, 'keys');
    });
    addEventListener('keyup', e => { const k = e.key.toLowerCase(); if (down.has(k)) { off(down.get(k)); down.delete(k); } });
    addEventListener('blur', () => { down.clear(); if (!input.latch) clear(); });
  }

  let ports = null;
  async function midi(say) {
    if (!navigator.requestMIDIAccess) return say('This browser has no MIDI. Use Chrome.');
    try {
      const a = ports ||= await navigator.requestMIDIAccess();
      const hook = () => {
        const ins = [...a.inputs.values()];
        ins.forEach(p => p.onmidimessage = ({ data: [s, n, v] }) => {
          if ((s & 0xf0) === 0x90 && v) on(n, 'midi');
          else if ((s & 0xf0) === 0x80 || (s & 0xf0) === 0x90) off(n);
        });
        say(ins.length ? 'Listening to ' + ins.map(p => p.name).join(', ') : 'No MIDI device found yet. Plug one in.');
      };
      a.onstatechange = hook; hook();
    } catch (e) { say('MIDI was not allowed: ' + e.message); }
  }

  // The note model, for pianos: hears chords. Its first answer is a quick guess; a wrong one comes back as 'retract'.
  // It runs in a worker at its own 16 kHz and is kept once loaded, so turning the microphone on again is instant.
  let ear = null;
  function pianoEar() {
    return ear ||= (async () => {
      const c = new AudioContext({ sampleRate: 16000, latencyHint: 'interactive' }), worker = new Worker('model-worker.js');
      addEventListener('pointerdown', () => { if (mic && c.state === 'suspended') c.resume(); });
      for (const f of ['synth.js', 'piano-worklet.js']) await c.audioWorklet.addModule(f);
      const node = new AudioWorkletNode(c, 'piano', { outputChannelCount: [1] }), pipe = new MessageChannel();
      node.port.postMessage({ type: 'port', port: pipe.port1 }, [pipe.port1]);
      worker.postMessage({ type: 'port', port: pipe.port2 }, [pipe.port2]);
      node.connect(c.destination); // silent in microphone mode, but it keeps the audio running
      const info = await (await fetch('models/release.json')).json();
      await new Promise((ok, no) => {
        worker.onmessage = ({ data: d }) => { if (d.type === 'ready') ok(); if (d.type === 'error') no(new Error(d.message)); };
        worker.postMessage({ type: 'model', url: new URL('models/' + info.file, location.href).href, info });
      });
      return { ctx: c, worker, node };
    })().catch(e => { ear = null; throw e; });
  }
  // Turns the model's messages into notes played and stopped.
  function follow() {
    const mine = new Map(); // note -> { t: when struck, heard: has rung clearly }
    let ringing = [], firm = [];
    const takeBack = m => { if (mine.delete(m) && held.delete(m)) emit('retract', m, 'mic'); };
    // A real note rings clearly within a tenth of a second. Dropping those that do not removes over a third of the wrong ones.
    const tidy = () => { for (const [m, n] of mine) {
      if (firm.includes(m)) n.heard = true;
      if (!n.heard) { if (performance.now() - n.t > 130) takeBack(m); }
      else if (!ringing.includes(m)) { mine.delete(m); off(m, 'mic'); }
    } };
    const heard = d => {
      if (d.type !== 'heard') return;
      ({ sounding: ringing, firm } = d);
      for (const [what, m] of d.events) {
        if (what === 'retract') takeBack(m);
        else if (what !== 'confirm' && performance.now() >= input.deafUntil) { held.delete(m); mine.set(m, { t: performance.now(), heard: false }); on(m, 'mic'); }
      }
      tidy();
    };
    const id = setInterval(tidy, 40);
    return { heard, stop() { clearInterval(id); mine.forEach((_, m) => off(m, 'mic')); mine.clear(); } };
  }
  function hearPiano({ ctx: c, worker, node }, stream) {
    const from = c.createMediaStreamSource(stream), notes = follow();
    worker.onmessage = ({ data }) => notes.heard(data);
    c.resume();
    from.connect(node);
    node.port.postMessage({ type: 'mic', on: true });
    worker.postMessage({ type: 'source', name: 'mic' });
    return () => {
      worker.onmessage = null; from.disconnect();
      node.port.postMessage({ type: 'mic', on: false }); worker.postMessage({ type: 'source', name: 'off' }); c.suspend();
      notes.stop();
    };
  }

  // Inside the Android app the microphone and the model run natively, about 0.2 s quicker than through the browser.
  const phone = typeof Phone !== 'undefined' && Phone.ready() ? {
    open(piano, heard) {
      phone.heard = heard;
      return new Promise((ok, no) => { phone.opened = problem => problem ? no(new Error(problem)) : ok(); Phone.open(piano); });
    },
    read(buf) { // the newest sound, at 48 kHz
      const s = atob(Phone.sound(buf.length));
      for (let i = 0; i < buf.length; i++) buf[i] = ((s.charCodeAt(2 * i) | s.charCodeAt(2 * i + 1) << 8) << 16 >> 16) / 32768;
    },
    close() { phone.heard = () => {}; Phone.close(); },
  } : null;

  let mic = null;
  const remember = v => { try { sessionStorage.mic = v; } catch {} };
  async function microphone(say) {
    if (mic) { mic.stop(); mic = null; remember(''); return say('Microphone off'); }
    let native = false;
    if (phone) try {
      const piano = input.ear === 'piano', notes = piano ? follow() : null;
      const heard = d => {
        if (d.type === 'heard') return notes?.heard(d);
        phone.open(piano, heard).catch(e => { mic?.stop(); mic = null; say('The microphone stopped: ' + e.message); }); // lost, for example headphones pulled out: open it again
      };
      await phone.open(piano, heard).catch(e => { notes?.stop(); throw e; });
      native = true;
      if (piano) {
        mic = { stop() { phone.close(); notes.stop(); } };
        input.cents = null;
        remember('1');
        return say('Microphone on. Listening for a piano, single notes or chords.');
      }
    } catch (e) { if (e.message === 'denied') return say('Microphone was not allowed. You can allow it in the phone’s settings.'); } // anything else: use the browser's
    try {
      const stream = native ? null : await navigator.mediaDevices.getUserMedia({ audio: { echoCancellation: false, noiseSuppression: false, autoGainControl: false } });
      if (input.ear === 'piano') {
        say('Loading the note model');
        let stop;
        try { stop = hearPiano(await pianoEar(), stream); } catch (e) { stream.getTracks().forEach(t => t.stop()); return say('The note model did not load: ' + e.message); }
        mic = { stop() { stream.getTracks().forEach(t => t.stop()); stop(); } };
        input.cents = null;
        remember('1');
        return say('Microphone on. Listening for a piano, single notes or chords.');
      }
      const buf = new Float32Array(input.finder ? 8192 : 4096);
      let read = phone?.read, rate = 48000;
      if (!native) {
        const an = audio().createAnalyser(); an.fftSize = buf.length;
        audio().createMediaStreamSource(stream).connect(an);
        read = b => an.getFloatTimeDomainData(b); rate = ctx.sampleRate;
      }
      let cur = null, cand = null, n = 0, quiet = 0;
      let mine = [], next = '', seen = 0, silent = 0;
      const several = () => { // a finder that can hear more than one note: [{ midi, cents }], [] unsure, null quiet
        const got = performance.now() < input.deafUntil ? null : input.finder(buf, rate);
        silent = got ? 0 : silent + 1;
        if (got && !got.length || !got && silent < 5) return;
        const now = (got || []).map(n => n.midi), id = now.join();
        input.tune = Object.fromEntries((got || []).map(n => [n.midi, n.cents]));
        input.cents = got?.[0]?.cents ?? null;
        if (id === mine.join()) { next = id; if (now.length) emit('tune', now[0], 'mic'); return; }
        seen = id === next ? seen + 1 : 1; next = id;
        if (got && seen < 3) return; // the same answer three times running, about a tenth of a second
        const gone = mine.filter(m => !now.includes(m) && held.delete(m)), kept = mine;
        mine = now;
        now.filter(m => !kept.includes(m)).forEach(m => on(m, 'mic'));
        gone.forEach(m => emit('off', m, 'mic'));
      };
      const id = setInterval(() => {
        read(buf);
        if (input.finder) return several();
        const f = performance.now() < input.deafUntil ? null : detect(buf, rate);
        if (!f) { if (++quiet > 4 && cur !== null) { off(cur); cur = null; } return; }
        quiet = 0;
        const x = 69 + 12 * Math.log2(f / 440), m = Math.round(x);
        input.cents = Math.round((x - m) * 100);
        n = m === cand ? n + 1 : 1; cand = m;
        if (n >= 3 && m !== cur) { if (cur !== null) off(cur); cur = m; on(m, 'mic'); }
        else if (m === cur) emit('tune', m, 'mic');
      }, 30);
      mic = { stop() { clearInterval(id); if (native) phone.close(); stream?.getTracks().forEach(t => t.stop()); if (cur !== null) off(cur); mine.forEach(m => off(m, 'mic')); input.cents = null; } };
      remember('1');
      say(input.finder ? 'Microphone on. One string, or two together.' : 'Microphone on. One note at a time.');
    } catch (e) { say('Microphone was not allowed: ' + e.message); }
  }

  // ---------- shared page furniture ----------
  const KEYS = [['D♭ / B♭m', -5], ['A♭ / Fm', -4], ['E♭ / Cm', -3], ['B♭ / Gm', -2], ['F / Dm', -1], ['C / Am', 0], ['G / Em', 1], ['D / Bm', 2], ['A / F♯m', 3], ['E / C♯m', 4], ['B / G♯m', 5], ['F♯ / D♯m', 6]];
  const APP = typeof location !== 'undefined' && location.hostname === 'appassets.androidplatform.net'; // inside the Android app
  const PAGES = [['mirror', 'Mirror'], ['trail', 'Trail'], ['cello', 'Cello'], ['read', 'Read'], ['collect', 'Teach it'], ['lab', 'Lab']].filter(([p]) => !APP || p !== 'collect'); // recording needs serve.js
  // On a phone the music gets the screen. One bar holds Listen, the page's own main buttons (`bar`) and Options;
  // Options opens a sheet with the rest: the header's tools and whatever the page marks with data-more.
  const svg = d => `<svg viewBox="0 0 24 24" width="26" height="26" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">${d}</svg>`;
  const ICON = {
    mic: svg('<rect x="9" y="2.5" width="6" height="11.5" rx="3" fill="currentColor"/><path d="M5.5 11.5a6.5 6.5 0 0 0 13 0M12 18v3.5M8.5 21.5h7"/>'),
    gear: svg('<path d="M4 7h9M19 7h1M4 17h1M11 17h9"/><circle cx="16" cy="7" r="2.6"/><circle cx="8" cy="17" r="2.6"/>'),
    piano: svg('<rect x="3" y="5" width="18" height="14" rx="1.5"/><path d="M9 13v6M15 13v6"/><path d="M9 5v8M15 5v8" stroke-width="4.4" stroke-linecap="butt"/>'),
    cello: svg('<path d="M12 1.5v8M12 19.5v3"/><path d="M12 7.5c-3 0-4 1.6-4 3.2 0 1.300.9 1.700.9 2.600S6.500 14.700 6.500 16.700c0 2 2.200 3.200 5.500 3.200s5.500-1.200 5.500-3.200c0-2-2.400-2.500-2.400-3.400s.9-1.300.9-2.600c0-1.600-1-3.200-4-3.200z" fill="currentColor"/>'),
  };
  const PHONE_SIZE = typeof matchMedia === 'undefined' ? {} : matchMedia('(max-width: 700px), (max-height: 500px)');
  function phoneLayout(h, ids, ears) {
    const small = PHONE_SIZE, at = document.querySelector('main + .piano');
    const make = (tag, cls, html = '') => { const e = document.createElement(tag); e.className = cls; e.innerHTML = html; return e; };
    const bar = make('div', 'bar'), sheet = make('dialog', 'sheet'), more = make('button', 'more', ICON.gear), done = make('button', 'done', 'Done');
    const tools = h.querySelector('.tools'), status = h.querySelector('#status');
    more.setAttribute('aria-label', 'Options'); more.title = 'Options'; sheet.setAttribute('aria-label', 'Options');
    more.onclick = () => sheet.showModal(); done.onclick = () => sheet.close();
    sheet.onclick = e => { if (e.target === sheet) sheet.close(); }; // a tap beside it
    if (at) at.before(bar); else document.querySelector('main').after(bar);
    document.body.append(sheet);
    if (tools) sheet.append(make('div', 'opts', `${ears ? '<label>Microphone hears <select id="ear"><option value="piano">Piano</option><option value="cello">Cello</option></select></label>' : ''}<button id="midi">Connect a MIDI piano</button>`));
    sheet.append(done);
    if (tools) { // on a phone messages show for a moment, then make room for the music
      let gone;
      addEventListener('pointerdown', () => status.classList.remove('show'));
      new MutationObserver(() => { status.classList.add('show'); clearTimeout(gone); gone = setTimeout(() => status.classList.remove('show'), 2000 + 45 * status.textContent.length); }).observe(status, { childList: true, characterData: true, subtree: true });
    }
    const by = id => document.getElementById(id), homes = new Map();
    const move = (el, to) => { if (!el) return; if (!homes.has(el)) { const mark = document.createComment(''); el.before(mark); homes.set(el, mark); } to.append(el); };
    const arrange = () => {
      document.documentElement.classList.toggle('phone', small.matches);
      if (small.matches) {
        ['mic', ...ids].forEach(id => move(by(id), bar));
        [...document.querySelectorAll('[data-more]')].forEach(el => move(el, sheet));
        if (tools) { move(tools, sheet); move(status, bar); }
        bar.append(more); sheet.append(done);
      } else {
        sheet.close();
        homes.forEach((mark, el) => mark.after(el));
        if (tools) tools.append(more); else more.remove();
      }
    };
    small.addEventListener('change', arrange);
    arrange();
  }

  function setup({ page, key = 0, base = 60, hasKey = true, tools = true, ears = false, bar = [], onKey = () => {} }) {
    input.base = base;
    const h = document.createElement('header');
    h.innerHTML = `<nav>${PAGES.map(([p, n]) => `<a href="${p}.html"${p === page ? ' aria-current="page"' : ''}>${n}</a>`).join('')}</nav>
      <div class="tools">${hasKey ? `<label>Key <select id="key">${KEYS.map(([n, v]) => `<option value="${v}"${v === key ? ' selected' : ''}>${n}</option>`).join('')}</select></label>` : ''}
      <button id="mic" aria-pressed="false" aria-label="Listen">${ICON.mic}<span id="what"></span></button></div>
      <p id="status" role="status">${PHONE_SIZE.matches ? 'Tap the microphone and play.' + (ears ? ' Hold it to choose piano or cello.' : '') : 'Play with the mouse or the computer keys A to ; (W E T Y U O P are the black keys). Z and X change octave.'}</p>`;
    document.body.prepend(h);
    if (!tools) h.querySelector('.tools').remove(); // the page brings its own controls
    phoneLayout(h, bar, ears);
    if (!tools) return;
    const $ = i => document.getElementById(i), say = t => $('status').textContent = t;
    $('midi').onclick = () => { document.querySelector('.sheet').close(); midi(say); };
    const found = t => { if (t.startsWith('Listening')) say(t); }; // connect by itself where that needs no question
    if (APP) midi(found); else navigator.permissions?.query({ name: 'midi' }).then(p => { if (p.state === 'granted') midi(found); }, () => {});
    let busy = Promise.resolve(); // one change at a time: turning on takes a moment
    const toggleMic = () => busy = busy.then(async () => { await microphone(say); $('mic').setAttribute('aria-pressed', !!mic); $('mic').setAttribute('aria-label', mic ? 'Stop listening' : 'Listen'); });
    let chose = false; // the press that opened the choice is not also a tap
    $('mic').onclick = () => { if (chose) chose = false; else toggleMic(); };
    if (ears) { // the note model knows pianos only; bow.js knows the cello
      const choose = v => { input.ear = v; input.finder = v === 'cello' ? Bow.hear : null; $('ear').value = v; $('what').innerHTML = ICON[v]; try { localStorage.ear = v; } catch {} };
      let was = 'piano'; try { was = localStorage.ear || was; } catch {}
      choose(was);
      const change = (v, start) => busy.then(() => { const on = !!mic; if (on && input.ear === v) return; if (on) toggleMic(); busy.then(() => { choose(v); if (on || start) toggleMic(); }); });
      $('ear').onchange = e => { e.target.blur(); change(e.target.value); };
      // Hold the microphone (or right-click it) to choose what it listens to.
      const pick = document.createElement('dialog'); let hold, fresh = false; // fresh: the finger that opened it is still down
      pick.className = 'sheet pick'; pick.setAttribute('aria-label', 'Listen to');
      pick.innerHTML = ['piano', 'cello'].map(v => `<button data-v="${v}">${ICON[v]} ${v[0].toUpperCase() + v.slice(1)}</button>`).join('');
      document.body.append(pick);
      const ask = () => { clearTimeout(hold); if (pick.open) return; chose = fresh = true; pick.querySelectorAll('button').forEach(b => b.setAttribute('aria-pressed', b.dataset.v === input.ear)); pick.showModal(); };
      const take = b => { pick.close(); if (b) change(b.dataset.v, true); };
      pick.onclick = e => { if (fresh) return; const b = e.target.closest('[data-v]'); if (b || e.target === pick) take(b); };
      addEventListener('pointerup', e => { // slide onto a choice and let go, or let go and then tap one
        if (!fresh) return;
        const b = document.elementFromPoint(e.clientX, e.clientY)?.closest('.pick [data-v]');
        if (b) take(b);
        setTimeout(() => fresh = false, 50); // after the click this release may cause
      }, true);
      pick.onclose = () => setTimeout(() => chose = fresh = false, 60);
      $('mic').addEventListener('pointerdown', e => { chose = false; if (e.button === 0) hold = setTimeout(ask, 450); });
      for (const t of ['pointerup', 'pointerleave', 'pointercancel']) $('mic').addEventListener(t, () => clearTimeout(hold));
      $('mic').oncontextmenu = e => { e.preventDefault(); ask(); };
      $('mic').title = 'Listen. Hold to choose piano or cello';
    }
    try { if (sessionStorage.mic) toggleMic(); } catch {} // stay on across pages and live reloads
    let back = false; // in the app, let go of the microphone while something else is on screen
    if (APP) document.addEventListener('visibilitychange', () => {
      if (document.hidden && mic) { back = true; toggleMic(); } else if (!document.hidden && back) { back = false; toggleMic(); }
    });
    addEventListener('pointerdown', () => { if (ctx?.state === 'suspended') ctx.resume(); });
    if (hasKey) {
      setKey = { now: key, to: k => { setKey.now = k; $('key').value = k; onKey(k); } };
      $('key').onchange = e => { e.target.blur(); setKey.to(+e.target.value); };
    }
    computerKeys();
  }

  function piano(el, lo = 36, hi = 84) {
    const black = m => [1, 3, 6, 8, 10].includes(m % 12);
    const whites = []; for (let m = lo; m <= hi; m++) if (!black(m)) whites.push(m);
    const w = 100 / whites.length;
    let h = '';
    whites.forEach((m, i) => h += `<button class="wk" data-m="${m}" style="left:${i * w}%;width:${w}%" aria-label="${name(spellIn(m, 0))}${Math.floor(m / 12) - 1}">${m % 12 ? '' : `<small>C${m / 12 - 1}</small>`}</button>`);
    whites.forEach((m, i) => { if (m < hi && black(m + 1)) h += `<button class="bk" data-m="${m + 1}" style="left:${(i + .68) * w}%;width:${w * .64}%" aria-label="${name(spellIn(m + 1, 0))}${Math.floor(m / 12) - 1}"></button>`; });
    el.innerHTML = `<div class="keys">${h}</div>`;
    const down = new Map(); // finger -> key, so several fingers can hold a chord
    const up = e => { const m = down.get(e.pointerId); if (m !== undefined) (e.type === 'pointercancel' ? off : release)(m); // cancelled: it was a swipe along the keys
      down.delete(e.pointerId); };
    el.addEventListener('pointerdown', e => { const k = e.target.closest('[data-m]'); if (k) { e.preventDefault(); down.set(e.pointerId, +k.dataset.m); press(+k.dataset.m); } });
    addEventListener('pointerup', up); addEventListener('pointercancel', up);
    if (el.scrollWidth > el.clientWidth) el.scrollLeft = el.scrollWidth * whites.indexOf(60) / whites.length - 20; // narrow screens open at middle C
    const reveal = midis => { // on a phone, slide to the notes being played when none of them is in view
      if (!midis.length || el.scrollWidth <= el.clientWidth) return;
      const mid = m => (el.querySelector(`[data-m="${m}"]`)?.offsetLeft ?? -1e4) + 12, xs = midis.map(mid).filter(x => x > 0);
      if (xs.length && !xs.some(x => x > el.scrollLeft && x < el.scrollLeft + el.clientWidth)) el.scrollTo({ left: (Math.min(...xs) + Math.max(...xs)) / 2 - el.clientWidth / 2, behavior: 'smooth' });
    };
    return (midis, marks = {}, { aim = [], last = [] } = {}) => { reveal(midis); el.querySelectorAll('[data-m]').forEach(k => {
      const m = +k.dataset.m; k.classList.toggle('lit', midis.includes(m));
      k.classList.toggle('last', last.includes(m)); k.classList.toggle('aim', aim.includes(m));
      k.querySelector('b')?.remove();
      if (marks[m]) k.insertAdjacentHTML('beforeend', `<b>${marks[m]}</b>`);
    }); };
  }

  return { mod, name, full, spellIn, step, analyse, pianoFingers, staff, page, onSize, dragStaff, hint, detect, input, on, off, hear, computerKeys, midi, press, release, clear, setup, phoneSize: () => document.documentElement.classList.contains('phone'), APP, phone, piano, listen: f => listeners.push(f) };
})();
if (typeof module !== 'undefined') module.exports = M;
