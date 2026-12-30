// Hears one struck note at a time and decides which key it was. No page code here, so it can be tested in Node.
const Takes = (() => {
  const NAMES = 'C C# D D# E F F# G G# A A# B'.split(' ');
  const name = m => NAMES[m % 12] + (Math.floor(m / 12) - 1);
  const level = b => { let s = 0; for (const v of b) s += v * v; return Math.sqrt(s / b.length) + 1e-7; };
  const join = bs => { const x = new Float32Array(bs.reduce((n, b) => n + b.length, 0)); let i = 0; for (const b of bs) { x.set(b, i); i += b.length; } return x; };

  // Feed audio blocks. Emits {type:'ready'}, {type:'start'}, {type:'take', x, clipped}, {type:'quiet'}.
  class Catcher {
    constructor(sr, block, longest = 4) { Object.assign(this, { sr, dt: block / sr, longest, state: 'room', room: [], before: [], got: [], calm: 0, hits: 0 }); }
    wait() { this.state = 'wait'; this.before = []; this.hits = 0; }
    feed(b) {
      const l = this.level = level(b), t = n => n * this.dt;
      if (this.state === 'room') {
        this.room.push(l);
        if (t(this.room.length) < 1.5) return null;
        this.floor = Math.max(this.room.sort((a, b) => a - b)[this.room.length >> 1], 2e-5);
        this.wait();
        return { type: 'ready' };
      }
      if (this.state === 'wait') {
        this.before.push(b);
        if (t(this.before.length) > 0.3) this.before.shift();
        this.hits = l > this.floor * 6 ? this.hits + 1 : 0;
        if (this.hits < 2) return null;
        this.state = 'take'; this.got = this.before; this.top = l; this.low = 0;
        return { type: 'start' };
      }
      if (this.state === 'take') {
        this.got.push(b);
        this.top = Math.max(this.top, l);
        this.low = l < Math.max(this.floor * 2, this.top * 0.004) ? this.low + 1 : 0;
        const n = t(this.got.length);
        if (n < this.longest && !(n > 0.8 && t(this.low) > 0.15)) return null;
        this.state = 'settle'; this.calm = 0;
        const x = join(this.got);
        let peak = 0; for (const v of x) peak = Math.max(peak, Math.abs(v));
        return { type: 'take', x, clipped: peak > 0.985, seconds: n };
      }
      // settle: wait until the key is let go before listening again
      this.calm = l < Math.max(this.floor * 2.5, this.top * 0.03) ? this.calm + 1 : 0;
      if (t(this.calm) < 0.15) return null;
      this.wait();
      return { type: 'quiet' };
    }
  }

  // The piano's own tuning, in cents off standard, drawn through the Cs that have been played.
  function curve(cs) {
    const p = Object.entries(cs).map(([m, c]) => [+m, c]).sort((a, b) => a[0] - b[0]);
    return m => {
      if (!p.length) return 0;
      if (m <= p[0][0]) return p[0][1];
      for (let i = 1; i < p.length; i++) if (m <= p[i][0]) {
        const [a, ca] = p[i - 1], [b, cb] = p[i];
        return ca + (cb - ca) * (m - a) / (b - a);
      }
      return p.at(-1)[1];
    };
  }

  // Is this the key asked for? `expect` is its likely offset in cents; `checkOctave` for jumps, not for stepwise playing.
  function judge(Pitch, x, sr, m, expect, checkOctave) {
    const body = x.subarray(Math.floor(0.4 * sr), Math.floor(0.4 * sr) + (1 << 16));
    const d = Pitch.offset(body, sr, m, expect), semis = Math.round(d / 100);
    if (checkOctave) { const o = Pitch.octave(body, sr, m, expect + (semis ? 0 : d)); if (o) return { ok: false, off: o, cents: expect + d }; }
    // Top keys have too few harmonics to be sure, so order alone decides there.
    return { ok: m >= 101 || Math.abs(d) <= 60, off: semis, cents: expect + d };
  }

  function wav(x, sr) {
    const b = new DataView(new ArrayBuffer(44 + x.length * 2)), s = (o, t) => [...t].forEach((c, i) => b.setUint8(o + i, c.charCodeAt(0)));
    s(0, 'RIFF'); b.setUint32(4, 36 + x.length * 2, true); s(8, 'WAVEfmt '); b.setUint32(16, 16, true); b.setUint16(20, 1, true); b.setUint16(22, 1, true);
    b.setUint32(24, sr, true); b.setUint32(28, sr * 2, true); b.setUint16(32, 2, true); b.setUint16(34, 16, true); s(36, 'data'); b.setUint32(40, x.length * 2, true);
    for (let i = 0; i < x.length; i++) b.setInt16(44 + i * 2, Math.max(-1, Math.min(1, x[i])) * 32767, true);
    return b.buffer;
  }

  const CS = [24, 36, 48, 60, 72, 84, 96, 108];
  const CHORDS = [[60], [48, 60], [57, 64], [60, 64, 67], [54, 57, 61], [55, 59, 62, 65], [62, 65, 69], [48, 64, 67, 72], [59, 60], [52, 56, 59],
    [66], [50, 57, 62, 66], [58, 62, 65], [57, 60, 64, 67], [64, 65, 67], [43, 59, 62, 67], [61, 64, 68], [53, 57, 60], [45, 57, 61, 64], [63, 67, 70],
    [40, 52], [72, 76, 79], [54, 60], [47, 54, 59, 62], [60, 62, 64, 67], [56, 60, 63], [38, 54, 57, 62], [65, 69, 72, 75], [59, 62, 66], [57, 61, 66]];
  const steps = {
    cs: () => [...CS.map(m => ({ midis: [m], pack: 'cs', file: name(m) + '_0.wav' })), ...CS.toReversed().map(m => ({ midis: [m], pack: 'cs', file: name(m) + '_1.wav' }))],
    keys: layer => Array.from({ length: 88 }, (_, i) => ({ midis: [i + 21], pack: '', file: `${name(i + 21)}_${layer}.wav` })),
    chords: () => CHORDS.map((midis, i) => ({ midis, pack: 'chords', file: String(i).padStart(2, '0') + '.wav' })),
  };
  return { Catcher, curve, judge, wav, steps, name, level };
})();
if (typeof module !== 'undefined') module.exports = Takes;
