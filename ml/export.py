"""Export to ONNX for the browser and check that it gives the same answers.

  uv run export.py runs/base.pt      input "pcm" [1, samples], outputs "onset" and "sounding" [1, frames, 88]
"""
import sys
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch

from common import HOP
from evaluate import load


class Wrapped(torch.nn.Module):
    def __init__(self, net):
        super().__init__()
        self.net = net

    def forward(self, pcm):
        a, b = self.net(pcm)
        return a.sigmoid(), b.sigmoid()


net = load(sys.argv[1])
net.portable = True
net = Wrapped(net).eval()  # the wrapper too: exporting restores each module's own mode
out = Path(sys.argv[1]).with_suffix(".onnx")
torch.onnx.export(net, (torch.randn(1, 96 * HOP) * 0.1,), out, input_names=["pcm"], output_names=["onset", "sounding"],
                  opset_version=17, dynamo=False, dynamic_axes={"pcm": {1: "samples"}, "onset": {1: "frames"}, "sounding": {1: "frames"}})
x = torch.randn(1, 130 * HOP) * 0.05
s = ort.InferenceSession(out, providers=["CPUExecutionProvider"])
with torch.no_grad():
    want = net(x)
got = s.run(None, {"pcm": x.numpy()})
print(f"{out}  {out.stat().st_size / 1e6:.1f} MB, largest difference {max(np.abs(g - w.numpy()).max() for g, w in zip(got, want)):.1e}")
