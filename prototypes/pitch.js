// How far a recorded note sits from an expected frequency, judged on its harmonics.
// Works across the whole piano, where the bottom octave has almost no fundamental.
const Pitch = (() => {
  const SIZE = 1 << 16;
  function spectrum(x) {
    const re = new Float64Array(SIZE), im = new Float64Array(SIZE), n = Math.min(x.length, SIZE);
    for (let i = 0; i < n; i++) re[i] = x[i] * (0.5 - 0.5 * Math.cos(2 * Math.PI * i / n));
    for (let i = 1, j = 0; i < SIZE; i++) {
      let b = SIZE >> 1;
      for (; j & b; b >>= 1) j ^= b;
      j ^= b;
      if (i < j) [re[i], re[j]] = [re[j], re[i]];
    }
    for (let len = 2; len <= SIZE; len <<= 1) {
      const h = len >> 1, a = -2 * Math.PI / len, c = new Float64Array(h), s = new Float64Array(h);
      for (let k = 0; k < h; k++) { c[k] = Math.cos(a * k); s[k] = Math.sin(a * k); }
      for (let i = 0; i < SIZE; i += len) for (let k = 0; k < h; k++) {
        const p = i + k, q = p + h, r = re[q] * c[k] - im[q] * s[k], t = re[q] * s[k] + im[q] * c[k];
        re[q] = re[p] - r; im[q] = im[p] - t; re[p] += r; im[p] += t;
      }
    }
    const mag = new Float64Array(SIZE / 2);
    let top = 0;
    for (let i = 0; i < mag.length; i++) { mag[i] = Math.hypot(re[i], im[i]); top = Math.max(top, mag[i]); }
    return mag.map(v => Math.log(v + top * 1e-4)); // floor at -80 dB, so silence between harmonics is not over-counted
  }
  // Strings are stiff: harmonic k is a little sharp. Typical piano values, larger toward the ends.
  const stiff = m => Math.exp(-9.2 + Math.abs(m - 45) * 0.06) * (m < 45 ? 0.8 : 1);
  function score(S, sr, hz, m) {
    let sum = 0, n = 0;
    const B = stiff(m);
    for (let k = 1; k <= 8; k++) {
      const f = k * hz * Math.sqrt((1 + B * k * k) / (1 + B));
      if (f > Math.min(sr / 2, 9000) * 0.95) break;
      if (f < 60) continue;
      const b = Math.round(f * SIZE / sr), w = m > 88 ? 2 : 1;
      let v = -1e9;
      for (let j = b - w; j <= b + w; j++) v = Math.max(v, S[j]);
      sum += v; n++;
    }
    return n ? sum / n : -1e9;
  }
  const hzOf = (m, cents = 0) => 440 * 2 ** ((m - 69) / 12 + cents / 1200);
  // Best pitch within +-range semitones of key m whose expected offset is `cents`. Returns cents from that expectation.
  function offset(x, sr, m, cents = 0, range = 3) {
    const S = spectrum(x);
    let best = 0, top = -1e9;
    for (let c = -range * 100 - 50; c <= range * 100 + 50; c += 4) {
      const v = score(S, sr, hzOf(m, cents + c), m + c / 100);
      if (v > top) { top = v; best = c; }
    }
    return best;
  }
  // Octave mistakes fool a harmonic match. Too high: the odd harmonics are missing. Too low: there are extra ones in between.
  function octave(x, sr, m, cents = 0) {
    const S = spectrum(x), B = stiff(m), hz = hzOf(m, cents);
    const at = ks => {
      const v = ks.map(k => k * hz * Math.sqrt((1 + B * k * k) / (1 + B))).filter(f => f > 60 && f < sr * 0.45).map(f => {
        const b = Math.round(f * SIZE / sr); let t = -1e9;
        for (let j = b - 2; j <= b + 2; j++) t = Math.max(t, S[j]);
        return t;
      }).sort((a, b) => b - a);
      return v.length ? v[m < 80 ? Math.min(1, v.length - 1) : 0] : -1e9; // second strongest; up high there may be only one
    };
    const odd = at([1, 3, 5]), even = at([2, 4, 6]), half = at([0.5, 1.5, 2.5]);
    if (m < 97 && odd < even - 3.2) return 12;
    if (half > Math.max(odd, even) - (m < 80 ? 2 : 0)) return -12;
    return 0;
  }
  return { offset, octave, hzOf };
})();
if (typeof module !== 'undefined') module.exports = Pitch;
