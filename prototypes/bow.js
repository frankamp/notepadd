// Which notes a bowed string instrument is sounding: one, or two on neighbouring strings.
// A note is judged on its whole ladder of overtones, not on the first repeat in the sound: a low A
// played on the G string has an overtone at the open A string's pitch that can be louder than itself.
const Bow = (() => {
  const SIZE = 16384, STEP = 5, TOP = 5000; // zero-padded size, cents between tries, highest overtone used
  const re = new Float64Array(SIZE), im = new Float64Array(SIZE), mag = new Float64Array(SIZE / 2);
  const cos = Float64Array.from({ length: SIZE / 2 }, (_, k) => Math.cos(2 * Math.PI * k / SIZE));
  const sin = Float64Array.from({ length: SIZE / 2 }, (_, k) => -Math.sin(2 * Math.PI * k / SIZE));
  function fft() {
    for (let i = 1, j = 0; i < SIZE; i++) {
      let b = SIZE >> 1;
      for (; j & b; b >>= 1) j ^= b;
      j ^= b;
      if (i < j) { const a = re[i]; re[i] = re[j]; re[j] = a; }
    }
    for (let len = 2; len <= SIZE; len <<= 1) {
      const h = len >> 1, d = SIZE / len;
      for (let i = 0; i < SIZE; i += len) for (let k = 0; k < h; k++) {
        const p = i + k, q = p + h, c = cos[k * d], s = sin[k * d], r = re[q] * c - im[q] * s, t = re[q] * s + im[q] * c;
        re[q] = re[p] - r; im[q] = im[p] - t; re[p] += r; im[p] += t;
      }
    }
  }

  // The clear peaks in the sound, as { f: hertz, w: weight }. Weights are gentle on loudness, so a weak
  // fundamental still counts and one loud overtone cannot decide alone.
  function peaks(x, sr) {
    const n = Math.min(x.length, SIZE);
    im.fill(0); re.fill(0);
    for (let i = 0; i < n; i++) re[i] = x[i] * (0.5 - 0.5 * Math.cos(2 * Math.PI * i / n));
    fft();
    const hz = sr / SIZE, end = Math.min(SIZE / 2 - 2, Math.ceil(TOP / hz)), from = Math.ceil(50 / hz);
    let top = 0, sum = 0;
    for (let i = 0; i <= end + 1; i++) { mag[i] = Math.hypot(re[i], im[i]); if (i >= from) { top = Math.max(top, mag[i]); sum += mag[i] ** 2; } }
    if (Math.sqrt(2 * sum / (SIZE * n * 0.375)) < 0.002) return null; // quiet, not counting rumble below 50 Hz
    const near = Math.ceil(1.5 * SIZE / n), out = []; // half a peak's width
    for (let i = from; i < end; i++) {
      const v = mag[i];
      if (v < top * 0.01 || v < mag[i - 1] || v <= mag[i + 1]) continue;
      let hill = true;
      for (let j = 2; j <= near && hill; j++) hill = v >= mag[Math.max(0, i - j)] && v >= mag[i + j];
      if (!hill) continue;
      const a = Math.log(mag[i - 1] + 1e-12), b = Math.log(v), c = Math.log(mag[i + 1] + 1e-12);
      out.push({ f: (i + (a - c) / (2 * (a - 2 * b + c))) * hz, w: Math.sqrt(v / top) - 0.08 });
    }
    return out;
  }

  const hzOf = m => 440 * 2 ** ((m - 69) / 12);
  // How one pitch fits: which peaks are its overtones, and how much of its ladder is missing.
  function fit(P, f0, width) {
    const own = new Float32Array(P.length);
    let got = 0, missing = 0, hits = 0, cents = 0, cw = 0, gone = 0;
    for (let k = 1, i = 0; k <= 16 && k * f0 < TOP; k++) {
      const f = k * f0, tol = Math.max(width, f * 0.012);
      let best = -1;
      while (i < P.length && P[i].f < f - tol) i++;
      for (let j = i; j < P.length && P[j].f <= f + tol; j++) if (best < 0 || Math.abs(P[j].f - f) < Math.abs(P[best].f - f)) best = j;
      const want = (f < 200 ? 0.3 : 1) / Math.sqrt(k); // small microphones barely hear below 200 Hz
      if (best < 0) { missing += want; if (k === 1 || k === 5 || k === 7) gone++; continue; }
      const close = 1 - (Math.abs(P[best].f - f) / tol) ** 2 * 0.6;
      own[best] = close; got += P[best].w * close; hits++;
      const c = 1200 * Math.log2(P[best].f / f), wt = P[best].w * Math.min(k, 6); cents += c * wt; cw += wt;
    }
    if (gone === 3) missing += 2; // two notes a fifth apart look like one low note with these overtones missing
    return { f0, own, got, missing, hits, off: cw ? cents / cw : 0 };
  }

  // strings: open strings as MIDI numbers, low to high. reach: how far up each string to look.
  // Returns [{ midi, cents }], low to high; [] when unsure; null when it is quiet.
  function hear(x, sr, { strings = [36, 43, 50, 57], reach = 24, span = 6 } = {}) {
    const P = peaks(x, sr);
    if (!P) return null;
    if (!P.length) return [];
    const width = 0.6 * sr / Math.min(x.length, SIZE), total = P.reduce((s, p) => s + p.w, 0);
    const lone = f => f.got / total - 0.09 * f.missing;
    const cand = [];
    for (let m = strings[0] - 1; m <= strings.at(-1) + reach; m++) {
      let best = null;
      for (let c = -50; c < 50; c += STEP) {
        const f = fit(P, hzOf(m + c / 100), width); f.s = lone(f);
        if (!best || f.s > best.s) best = f;
      }
      const at = 69 + 12 * Math.log2(best.f0 / 440) + best.off / 100;
      cand.push({ ...best, m, at });
    }
    cand.sort((a, b) => b.s - a.s);
    const one = cand[0];
    if (one.got / total < 0.45 || one.hits < 2 && one.m < 62) return [];
    let out = [one], score = one.s;
    // A second note has to explain plenty that the first cannot.
    const few = cand.slice(0, 24);
    for (let i = 0; i < few.length; i++) for (let j = i + 1; j < few.length; j++) {
      const a = few[i], b = few[j], gap = Math.abs(a.m - b.m);
      if (gap < 1 || gap % 12 === 0 || gap === 19 || !playable(Math.min(a.m, b.m), Math.max(a.m, b.m), strings, reach, span)) continue;
      let both = 0, onlyA = 0, onlyB = 0;
      for (let k = 0; k < P.length; k++) {
        const u = a.own[k], v = b.own[k];
        both += P[k].w * Math.max(u, v);
        if (u > v) onlyA += P[k].w * (u - v); else onlyB += P[k].w * (v - u);
      }
      const s = both / total - 0.09 * (a.missing + b.missing) - 0.10;
      if (s > score && Math.min(onlyA, onlyB) / total > 0.12) { score = s; out = [a, b]; }
    }
    return out.map(n => ({ midi: Math.round(n.at), cents: Math.round((n.at - Math.round(n.at)) * 100) })).sort((a, b) => a.midi - b.midi);
  }

  // Can one hand hold these two on neighbouring strings? Returns [string, semitones up] pairs, easiest first.
  function holds(lo, hi, strings = [36, 43, 50, 57], reach = 24, span = 6) {
    const out = [];
    for (let s = 0; s + 1 < strings.length; s++) for (const [a, b] of [[lo, hi], [hi, lo]]) {
      const n = a - strings[s], q = b - strings[s + 1];
      if (n < 0 || q < 0 || n > reach || q > reach) continue;
      if (n && q && Math.abs(n - q) > span) continue;
      out.push([{ s, n }, { s: s + 1, n: q }]);
    }
    return out.sort((u, v) => Math.max(u[0].n, u[1].n) - Math.max(v[0].n, v[1].n));
  }
  const playable = (lo, hi, strings, reach, span) => holds(lo, hi, strings, reach, span).length > 0;
  return { hear, holds };
})();
if (typeof module !== 'undefined') module.exports = Bow;
