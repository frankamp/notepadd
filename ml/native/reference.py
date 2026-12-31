"""The sound of demo.flac and what PyTorch answers at every step, to check the native engine. Argument: output folder."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
import numpy as np
import soundfile as sf
import torch

from common import HOP
from evaluate import load

ml, out = Path(__file__).parent.parent, Path(sys.argv[1])
pcm, _ = sf.read(ml / "demo.flac", dtype="float32", always_2d=True)
pcm = pcm[:len(pcm) // HOP * HOP, 0].copy()
net = load(ml / "weights/base.pt")
state, want = net.start(1), []
with torch.no_grad():
    for i in range(0, len(pcm), HOP):
        y, state = net.step(torch.from_numpy(pcm[None, i:i + HOP]), state)
        want.append(np.stack([v[0, 0].sigmoid().numpy() for v in y]))
pcm.tofile(out / "pcm.f32")
np.stack(want).astype("f4").tofile(out / "want.f32")
