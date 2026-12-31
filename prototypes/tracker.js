// Turns the model's probabilities into live events. The same rules as Tracker in ml/common.py.
class Tracker {
  constructor(guess = 0.5, sure = 0.5) { Object.assign(this, { guess, sure, t: 0, pending: new Map(), last: new Map() }); }
  step(g, s) {
    const out = [];
    for (let k = 0; k < 88; k++) {
      if (g[k] <= this.guess && s[k] <= this.sure) continue;
      if (s[k] > this.sure && this.pending.has(k)) {
        this.pending.delete(k); this.last.set(k, this.t); out.push(['confirm', k + 21]);
      } else if (this.t - (this.last.get(k) ?? -99) > 6 && !this.pending.has(k)) {
        this.last.set(k, this.t);
        if (s[k] > this.sure) out.push(['late', k + 21]);
        else { this.pending.set(k, this.t); out.push(['guess', k + 21]); }
      }
    }
    for (const [k, t] of this.pending) if (this.t - t > 5) { this.pending.delete(k); out.push(['retract', k + 21]); }
    this.t++;
    return out;
  }
}
if (typeof module !== 'undefined') module.exports = Tracker;
