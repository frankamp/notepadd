"""Convert the network part of one 16 ms step to LiteRT (.tflite) for native Android, and check it.

The pitch part (Notes.stack) is left out: it runs on the processor in full precision. The rest takes the
features [1, 90, 1, 88] and 7 states (all zero at the start) and returns the three answers [1, 3, 88]
as probabilities, then the 7 new states. The two layers that remember nothing have no state here. Needs its own environment, litert-torch is not in pyproject.toml:

  uv venv -p 3.12 /tmp/lite && uv pip install -p /tmp/lite/bin/python litert-torch==0.12.0 soundfile
  /tmp/lite/bin/python export_litert.py weights/base.pt demo.flac network.tflite
"""
import sys
from pathlib import Path

import litert_torch
import numpy as np
import soundfile as sf
import torch

from common import HOP, SR, Tracker
from evaluate import load


def keeps(m):
    return m.start(1).numel() > 0


class Network(torch.nn.Module):
    def __init__(self, net):
        super().__init__()
        self.net = net

    def forward(self, features, *state):
        x, state, new = self.net.inp(self.net.norm(features)), iter(state), []
        for m in self.net.body:
            if keeps(m):
                x, s = m(x, next(state))
                new.append(s)
            else:
                x, _ = m(x, None)
        return (self.net.out(torch.relu(x))[:, :, 0].sigmoid(), *new)


def convert(src, clip, out):
    net = load(src).eval()
    core, start = Network(net).eval(), [s for s in net.start(1) if s.numel()]
    with torch.no_grad():
        lite = litert_torch.convert(core, (net.stack(torch.zeros(1, 4096)), *start[1:]))
    lite.export(str(out))

    pcm, sr = sf.read(clip, dtype="float32", always_2d=True)
    assert sr == SR, f"the clip must be {SR} Hz"
    pcm = torch.from_numpy(pcm[:, 0].copy())
    hist, a, b, off = start[0], start[1:], [s.numpy() for s in start[1:]], 0.0
    want, got = Tracker(), Tracker()
    same = count = 0
    with torch.no_grad():
        for i in range(0, len(pcm) - HOP + 1, HOP):
            h = torch.cat([hist, pcm[None, i:i + HOP]], 1)
            f, hist = net.stack(h), h[:, HOP:]
            p, *a = core(f, *a)
            q, *b = lite(f.numpy(), *b)
            off = max(off, float(np.abs(p.numpy() - q).max()))
            x, y = want.step(p[0, 0].numpy(), p[0, 1].numpy()), got.step(q[0, 0], q[0, 1])
            same += x == y
            count += 1
    print(f"{out}  {Path(out).stat().st_size / 1e6:.2f} MB, largest difference {off:.1e}, same notes in {same} of {count} steps")
    if off > 1e-3 or same != count:
        raise SystemExit("the converted model does not match")


if __name__ == "__main__":
    convert(sys.argv[1], sys.argv[2], sys.argv[3])
