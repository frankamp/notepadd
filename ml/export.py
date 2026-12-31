"""Export one 16 ms step to ONNX for the browser, and check it against the original over a few seconds.

  uv run export.py runs/base.pt

Inputs: "pcm" [1, 256] and state0..N (start them all at zero). Outputs: "guess", "sure", "sounding" [1, 88],
then next0..N, to be passed back in as the state of the next step.
"""
import sys
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch

from common import HOP
from evaluate import load


class Step(torch.nn.Module):
    def __init__(self, net):
        super().__init__()
        self.net = net

    def forward(self, pcm, *state):
        out, new = self.net.step(pcm, list(state))
        return (*(o[:, 0].sigmoid() for o in out), *new)


def slim(path):
    """Leave out the two fixed sound-to-pitch tables, 11 of the 11 MB. The page works them out itself (tables.js)."""
    m = onnx.load(path)
    for node in m.graph.node:
        if node.op_type != "Constant":
            continue
        t = node.attribute[0].t
        name = {(4096, 582): "long", (512, 582): "quick"}.get(tuple(t.dims))
        if name:
            init = m.graph.initializer.add()
            init.name, init.data_type = node.output[0], t.data_type
            init.dims.extend(t.dims)
            init.data_location = onnx.TensorProto.EXTERNAL
            for k, v in (("location", name), ("offset", "0"), ("length", str(len(t.raw_data)))):
                e = init.external_data.add()
                e.key, e.value = k, v
            node.op_type = "drop"
    keep = [n for n in m.graph.node if n.op_type != "drop"]
    assert len(m.graph.node) - len(keep) == 2, "expected exactly two tables"
    del m.graph.node[:]
    m.graph.node.extend(keep)
    Path(path).write_bytes(m.SerializeToString())


def export(src, out):
    net = Step(load(src)).eval()  # the wrapper too: exporting restores each module's own mode
    state = net.net.start(1)
    n, path = len(state), Path(out)
    torch.onnx.export(net, (torch.randn(1, HOP), *state), path, opset_version=17, dynamo=False,
                      input_names=["pcm", *(f"state{i}" for i in range(n))], output_names=["guess", "sure", "sounding", *(f"next{i}" for i in range(n))])
    run = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
    used = {i.name for i in run.get_inputs()}
    mine, off = [s.numpy() for s in state], 0.0
    with torch.no_grad():
        for _ in range(150):
            x = torch.randn(1, HOP) * 0.05
            *want, = net(x, *state)
            feed = {"pcm": x.numpy(), **{f"state{i}": s for i, s in enumerate(mine)}}
            got = run.run(None, {k: v for k, v in feed.items() if k in used})
            off = max(off, *(np.abs(g - w.numpy()).max() for g, w in zip(got[:3], want[:3])))
            state, mine = want[3:], got[3:]
    print(f"{path}  {path.stat().st_size / 1e6:.1f} MB, {n} states, largest difference {off:.1e}")
    if off > 1e-4:
        raise SystemExit("the exported model does not match")
    slim(path)
    print(f"  slimmed to {path.stat().st_size / 1e6:.2f} MB")


if __name__ == "__main__":
    export(sys.argv[1], Path(sys.argv[1]).with_suffix(".onnx"))
