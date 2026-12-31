"""Give the Lab page a model and two pianos to play it with.

  uv run publish.py runs/base.pt --watch     follow training: republish at every checkpoint, on this computer only
  uv run publish.py runs/base.pt --release   the one version kept in the repository, for everyone
"""
import json
import re
import sys
import time
from pathlib import Path

import numpy as np
import torch

from common import PACKS, SR
from export import export

OUT = Path(__file__).parent.parent / "prototypes" / "models"
WEIGHTS = Path(__file__).parent / "weights"


def piano(name, layer, every=3):
    """One loudness, every third key, first four seconds."""
    ix, bank = np.load(PACKS / name / "index.npz"), np.load(PACKS / name / "bank.npy", mmap_mode="r")
    keys, parts, at = [], [], 0
    for i in np.flatnonzero(ix["layer"] == layer):
        if (int(ix["midi"][i]) - 21) % every:
            continue
        s, n = int(ix["start"][i]), min(int(ix["size"][i]), 4 * SR)
        parts.append(bank[s:s + n])
        keys.append({"midi": int(ix["midi"][i]), "start": at, "size": n, "peak": float(ix["peak"][i] / ix["peak"][ix["layer"] == layer].max())})
        at += n
    np.concatenate(parts).tofile(OUT / f"{name}.pcm")
    (OUT / f"{name}.json").write_text(json.dumps(keys))


def publish(ckpt, release=False):
    """The Lab uses live.json, which follows training here, or else release.json, which is in the repository."""
    kind = "release" if release else "live"
    step = torch.load(ckpt, map_location="cpu").get("step")
    log = ckpt.with_suffix(".log")
    if step is None and log.exists():  # older checkpoints: saved every 1000 steps
        step = int(re.findall(r"step\s+(\d+)", log.read_text())[-1]) // 1000 * 1000
    export(ckpt, OUT / f"{kind}.onnx")
    info = {"file": f"{kind}.onnx", "name": ckpt.stem, "step": step, "stamp": int(ckpt.stat().st_mtime)}
    (OUT / "info.tmp").write_text(json.dumps(info))
    (OUT / "info.tmp").replace(OUT / f"{kind}.json")
    if release:
        WEIGHTS.mkdir(exist_ok=True)
        kept = torch.load(ckpt, map_location="cpu")
        torch.save({"model": kept["model"], "step": step}, WEIGHTS / f"{ckpt.stem}.pt")


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    ckpt, seen = Path(sys.argv[1]), None
    for name, layer in (("iowa", 0), ("salamander", 10)):
        if (PACKS / name).exists():
            piano(name, layer)
    while True:
        if ckpt.exists() and (now := ckpt.stat().st_mtime) != seen:
            publish(ckpt, "--release" in sys.argv)
            seen = now
        if "--watch" not in sys.argv:
            break
        time.sleep(5)
