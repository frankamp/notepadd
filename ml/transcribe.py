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

from common import HOP, LO, LOOKAHEAD, SR, decode, name
from evaluate import load, predict


class Live:
    """Feed 16 kHz audio in any size; get [(seconds, midi, confidence)] back as notes start."""
    CONTEXT = 96  # frames kept, more than the model looks back

    def __init__(self, net, thr=0.5):
        self.net, self.thr = net, thr
        self.buf, self.rest = np.zeros(self.CONTEXT * HOP, np.float32), np.zeros(0, np.float32)
        self.frame, self.recent, self.last = 0, np.zeros((0, 88), np.float32), {}

    @torch.no_grad()
    def feed(self, x):
        self.rest = np.concatenate([self.rest, x.astype(np.float32)])
        n = min(len(self.rest) // HOP, 32)
        found = []
        while n:
            new, self.rest = self.rest[:n * HOP], self.rest[n * HOP:]
            self.buf = np.concatenate([self.buf[n * HOP:], new])
            p = self.net(torch.from_numpy(self.buf[None]))[0][0, -n:].sigmoid().numpy()
            for row in p:
                self.recent = np.vstack([self.recent[-1:], row])
                if len(self.recent) == 2:
                    for k in np.flatnonzero((self.recent[0] > self.thr) & (self.recent[0] >= row)):
                        if self.frame - self.last.get(k, -99) > 4:  # one report per strike
                            self.last[k] = self.frame
                            found.append(((self.frame - 1 - LOOKAHEAD) * HOP / SR, int(k) + LO, float(self.recent[0][k])))
                self.frame += 1
            n = min(len(self.rest) // HOP, 32)
        return found


def main():
    p = argparse.ArgumentParser()
    p.add_argument("model")
    p.add_argument("file", nargs="?")
    p.add_argument("--mic", action="store_true")
    p.add_argument("--thr", type=float, default=0.5)
    a = p.parse_args()
    net = load(a.model)
    if a.mic:
        import sounddevice as sd
        q, live = queue.Queue(), Live(net, a.thr)
        with sd.InputStream(samplerate=SR, channels=1, blocksize=HOP * 2, callback=lambda d, *_: q.put(d[:, 0].copy())):
            print("Listening. Ctrl-C to stop.")
            while True:
                got = live.feed(q.get())
                if got:
                    print("  ".join(f"{name(m)} ({c:.0%})" for _, m, c in sorted(got, key=lambda g: g[1])), flush=True)
    x, sr = sf.read(a.file, dtype="float32", always_2d=True)
    g = np.gcd(sr, SR)
    x = resample_poly(x.mean(1), SR // g, sr // g).astype(np.float32)
    x = np.pad(x, (0, LOOKAHEAD * HOP + -len(x) % HOP))[None]
    on, fr = predict(net, x)
    for s, e, m, c in decode(on[0], fr[0], a.thr):
        print(f"{s:8.2f}  {e:8.2f}  {name(m):4s} {c:.0%}")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        pass
