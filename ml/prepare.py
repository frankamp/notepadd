"""Turn a folder of single-note recordings into a pack the synthesizer can play.

A pack is bank.npy (all samples end to end, 16-bit, each scaled to full range) and
index.npz (one row per sample). Missing keys are filled by shifting the nearest one.

  uv run prepare.py salamander | iowa | mine
"""
import re
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

from common import KEYS, LO, PACKS, RAW, SR, midi

SECONDS = 8


def sources(pack):
    if pack == "salamander":  # every other loudness layer of 16
        for f in (RAW / "salamander").rglob("*.flac"):
            m = re.fullmatch(r"([A-G]#?\d)v(\d+)", f.stem)
            if m and int(m[2]) % 2 == 0:
                # the file called C8 sounds at 4434 Hz, which is C#8
                yield f, 109 if m[1] == "C8" else midi(m[1]), int(m[2])
    elif pack == "iowa":
        for f in (RAW / "iowa").glob("*.aiff"):
            yield f, midi(f.stem.split(".")[-1]), 0
    else:  # written by the Teach it page: C4_2.wav is key C4, loudness 2
        for f in (RAW / pack).glob("*.wav"):
            n, layer = f.stem.split("_")
            yield f, midi(n), int(layer)


def load(job):
    path, note, layer = job
    x, sr = sf.read(path, dtype="float32", always_2d=True)
    x = x.mean(1)
    x -= x.mean()
    if sr != SR:
        g = np.gcd(sr, SR)
        x = resample_poly(x, SR // g, sr // g).astype(np.float32)
    env = np.sqrt(np.convolve(x * x, np.ones(80) / 80, "same"))
    start = max(0, int(np.argmax(env > 0.08 * env.max())) - 48)  # 3 ms before the attack
    x = x[start:start + SECONDS * SR].copy()
    n = min(len(x), SR // 10)
    x[-n:] *= np.linspace(1, 0, n, dtype=np.float32)
    return note, layer, x


def shift(x, semis):
    if not semis:
        return x
    up, down = (185, 196) if semis > 0 else (196, 185)  # 196/185 is one semitone within 0.03 cents
    for _ in range(abs(semis)):
        x = resample_poly(x, up, down).astype(np.float32)
    return x


def fill(job):
    note, layer, x, target = job
    x = shift(x, target - note)
    x = x[:SECONDS * SR]
    peak = float(np.abs(x).max()) or 1.0
    block = x[: len(x) // 256 * 256].reshape(-1, 256)
    db = 20 * np.log10(np.sqrt((block ** 2).mean(1)) + 1e-9)
    loud = np.flatnonzero(db > db.max() - 35)  # audible until 35 dB below its loudest
    return target, layer, peak, int(loud[-1] + 1) * 256, (x / peak * 32767).astype(np.int16)


def main(pack):
    jobs = list(sources(pack))
    if not jobs:
        sys.exit(f"no samples found for '{pack}'")
    with ProcessPoolExecutor() as ex:
        got = list(ex.map(load, jobs, chunksize=4))
        todo = []
        for layer in sorted({g[1] for g in got}):
            have = {g[0]: g[2] for g in got if g[1] == layer}
            for t in range(LO, LO + KEYS):
                src = min(have, key=lambda n: (abs(n - t), n))
                if abs(src - t) <= 3:
                    todo.append((src, layer, have[src], t))
        rows = list(ex.map(fill, todo, chunksize=8))
    out = PACKS / pack
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / "bank.npy", np.concatenate([r[4] for r in rows]))
    size = np.array([len(r[4]) for r in rows])
    np.savez(out / "index.npz", midi=[r[0] for r in rows], layer=[r[1] for r in rows], peak=[r[2] for r in rows],
             audible=[r[3] for r in rows], size=size, start=np.cumsum(size) - size)
    print(f"{pack}: {len(jobs)} recordings -> {len(rows)} playable samples, "
          f"{len({r[0] for r in rows})} keys, {size.sum() * 2 / 1e6:.0f} MB")


if __name__ == "__main__":
    main(sys.argv[1])
