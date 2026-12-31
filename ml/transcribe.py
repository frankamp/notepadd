"""Print the notes in a sound file, or live from the microphone.

  uv run transcribe.py runs/base.pt song.wav
  uv run transcribe.py runs/base.pt --mic
"""
import argparse
import queue

import numpy as np
import soundfile as sf
import torch
from scipy.signal import resample_poly

from common import HOP, LOOKAHEAD, SR, Tracker, decode, name
from evaluate import load, predict


class Live:
    """Feed 16 kHz audio in any size; get Tracker events back. Carries its state forward, never looks back."""

    def __init__(self, net, guess_thr=0.5, sure_thr=0.5):
        self.net, self.state, self.rest = net, net.start(1), np.zeros(0, np.float32)
        self.tracker = Tracker(guess_thr, sure_thr)

    @torch.no_grad()
    def feed(self, x):
        self.rest, events = np.concatenate([self.rest, x.astype(np.float32)]), []
        while len(self.rest) >= HOP:
            (g, s, _), self.state = self.net.step(torch.from_numpy(self.rest[None, :HOP].copy()), self.state)
            self.rest = self.rest[HOP:]
            events += self.tracker.step(g[0, 0].sigmoid().numpy(), s[0, 0].sigmoid().numpy())
        return events


def main():
    p = argparse.ArgumentParser()
    p.add_argument("model")
    p.add_argument("file", nargs="?")
    p.add_argument("--mic", action="store_true")
    p.add_argument("--thr", type=float, default=0.5)
    p.add_argument("--guess", type=float, default=0.5)
    a = p.parse_args()
    net = load(a.model)
    if a.mic:
        import sounddevice as sd
        torch.set_num_threads(1)
        q, live = queue.Queue(), Live(net, a.guess, a.thr)
        mark = {"guess": "{}?", "confirm": "{}", "retract": "not {}", "late": "{} (late)"}
        with sd.InputStream(samplerate=SR, channels=1, blocksize=HOP, latency="low", callback=lambda d, *_: q.put(d[:, 0].copy())):
            print("Listening. Ctrl-C to stop.  C4? is a guess, C4 is confirmed.")
            while True:
                got = live.feed(q.get())
                if got:
                    print("  ".join(mark[w].format(name(m)) for w, m in got), flush=True)
    x, sr = sf.read(a.file, dtype="float32", always_2d=True)
    g = np.gcd(sr, SR)
    x = resample_poly(x.mean(1), SR // g, sr // g).astype(np.float32)
    x = np.pad(x, (0, LOOKAHEAD * HOP + -len(x) % HOP))[None]
    _, on, fr = predict(net, x)
    for s, e, m, c in decode(on[0, LOOKAHEAD:], fr[0, LOOKAHEAD:], a.thr):
        print(f"{s:8.2f}  {e:8.2f}  {name(m):4s} {c:.0%}")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        pass
