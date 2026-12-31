// A small sampled piano. The speakers and the model each run one, from the same notes, so neither waits for the other.
globalThis.Synth = class {
  constructor() { this.voices = []; this.keys = []; this.pcm = null; this.count = 0; }
  bank(keys, pcm) { this.keys = keys; this.pcm = pcm; this.voices = []; }
  // at: the sample to start on; anything already past starts now. Returns the sample it will really start on.
  on({ midi, cents, gain, at = 0 }) {
    if (!this.keys.length) return null;
    const k = this.keys.reduce((a, b) => Math.abs(b.midi - midi) < Math.abs(a.midi - midi) ? b : a);
    this.off(midi);
    const start = Math.max(this.count, at);
    this.voices.push({ midi, k, start, pos: 0, rate: 2 ** ((midi - k.midi + cents / 100) / 12), gain: gain * k.peak / 32768, fade: 1, off: false });
    return start;
  }
  off(midi) { for (const v of this.voices) if (v.midi === midi) v.off = true; }
  fill(out) {
    for (let i = 0; i < out.length; i++) {
      let s = 0;
      for (const v of this.voices) {
        if (this.count < v.start) continue;
        const p = v.pos | 0;
        if (p + 1 >= v.k.size) { v.fade = 0; continue; }
        const a = this.pcm[v.k.start + p], b = this.pcm[v.k.start + p + 1];
        s += (a + (b - a) * (v.pos - p)) * v.gain * v.fade;
        v.pos += v.rate;
        if (v.off) v.fade *= 0.9965; // damper
      }
      out[i] = Math.tanh(s);
      this.count++;
    }
    this.voices = this.voices.filter(v => v.fade > 0.001);
  }
};
