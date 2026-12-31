// The audio thread: plays the piano to the speakers, or passes the microphone to the model. Never both.
registerProcessor('piano', class extends AudioWorkletProcessor {
  constructor() {
    super();
    Object.assign(this, { synth: new Synth(), mic: false, block: new Float32Array(256), n: 0, model: null });
    this.port.onmessage = ({ data: d }) => {
      if (d.type === 'port') this.model = d.port;
      if (d.type === 'bank') this.synth.bank(d.keys, d.pcm);
      if (d.type === 'mic') { this.mic = d.on; this.n = 0; }
      if (d.type === 'on') this.synth.on(d);
      if (d.type === 'off') this.synth.off(d.midi);
    };
  }
  process([input], [output]) {
    if (!this.mic) this.synth.fill(output[0]);
    else if (input[0]) for (const v of input[0]) {
      this.block[this.n++] = v;
      if (this.n === 256) { this.model?.postMessage(this.block.slice()); this.n = 0; }
    }
    return true;
  }
});
