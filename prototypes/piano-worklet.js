// Makes the piano sound. The very same samples go to the speakers and to the model.
registerProcessor('piano', class extends AudioWorkletProcessor {
  constructor() {
    super();
    Object.assign(this, { voices: [], keys: [], pcm: null, noise: 0, block: new Float32Array(256), n: 0, count: 0, out: null, mic: false });
    this.port.onmessage = ({ data: d }) => {
      if (d.type === 'port') this.out = d.port;
      if (d.type === 'bank') { this.keys = d.keys; this.pcm = d.pcm; this.voices = []; }
      if (d.type === 'noise') this.noise = d.level;
      if (d.type === 'mic') this.mic = d.on;
      if (d.type === 'on' && this.keys.length) {
        const k = this.keys.reduce((a, b) => Math.abs(b.midi - d.midi) < Math.abs(a.midi - d.midi) ? b : a);
        for (const v of this.voices) if (v.midi === d.midi) v.off = true;
        this.voices.push({ midi: d.midi, k, pos: 0, rate: 2 ** ((d.midi - k.midi + d.cents / 100) / 12), gain: d.gain * k.peak / 32768, fade: 1, off: false, id: d.id, fresh: true });
      }
      if (d.type === 'off') for (const v of this.voices) if (v.midi === d.midi) v.off = true;
    };
  }
  process([input], [output]) {
    const o = output[0], mic = this.mic && input[0];
    for (const v of this.voices) if (v.fresh) { v.fresh = false; this.port.postMessage({ id: v.id, start: this.count }); }
    for (let i = 0; i < o.length; i++) {
      let s = 0;
      for (const v of this.voices) {
        const p = v.pos | 0;
        if (p + 1 >= v.k.size) { v.fade = 0; continue; }
        const a = this.pcm[v.k.start + p], b = this.pcm[v.k.start + p + 1];
        s += (a + (b - a) * (v.pos - p)) * v.gain * v.fade;
        v.pos += v.rate;
        if (v.off) v.fade *= 0.9965; // damper
      }
      o[i] = Math.tanh(s);
      this.block[this.n++] = (mic ? mic[i] : o[i]) + (Math.random() - 0.5) * this.noise;
      this.count++;
      if (this.n === 256) { this.out?.postMessage({ pcm: this.block.slice(), end: this.count }); this.n = 0; }
    }
    this.voices = this.voices.filter(v => v.fade > 0.001);
    return true;
  }
});
