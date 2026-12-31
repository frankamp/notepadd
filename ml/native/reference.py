"""One window of demo.flac and the features PyTorch makes of it, to check pitch.cpp. Argument: output folder."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
import soundfile as sf
import torch

from model import WIN, Notes

pcm, _ = sf.read(Path(__file__).parent.parent / "demo.flac", dtype="float32", always_2d=True)
at = len(pcm) // 2
win = torch.from_numpy(pcm[at:at + WIN, 0].copy())[None]
out = Path(sys.argv[1])
win.numpy().tofile(out / "win.f32")
Notes().stack(win).numpy().tofile(out / "feat.f32")
