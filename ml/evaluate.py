"""Score a model on synthesized playing of a pack, or on real takes saved by the Teach it page.

  uv run evaluate.py runs/base.pt --pack iowa
  uv run evaluate.py runs/base.pt --real mine-chords mine-cs
"""
import argparse
import json

import numpy as np
import soundfile as sf
import torch
from scipy.signal import resample_poly

from common import HOP, LO, LOOKAHEAD, RAW, SR, decode, name
from model import Notes
from synth import Pack, clip


def load(path, dev="cpu"):
    net = Notes()
    net.load_state_dict(torch.load(path, map_location="cpu")["model"])
    return net.eval().to(dev)


@torch.no_grad()
def predict(net, x):
    """pcm [batch, samples] whose last LOOKAHEAD hops are run-out -> aligned probabilities."""
    dev = next(net.parameters()).device
    return [o[:, LOOKAHEAD:].sigmoid().cpu().numpy() for o in net(torch.from_numpy(x).to(dev))]


def match(true, got, tol=0.05):
    """Notes are (time, midi); each may be matched once."""
    left, hit = list(got), 0
    for t, k in true:
        near = [g for g in left if g[1] == k and abs(g[0] - t) <= tol]
        if near:
            left.remove(min(near, key=lambda g: abs(g[0] - t)))
            hit += 1
    return hit


def prf(hit, true, got):
    p, r = hit / max(got, 1), hit / max(true, 1)
    return p, r, 2 * p * r / max(p + r, 1e-9)


def synthetic(net, pack, clips, thr, seed=999):
    rng, P = np.random.default_rng(seed), Pack(pack)
    tot, band, group, fr = np.zeros(3), {}, {}, np.zeros(3)
    for _ in range(clips // 20):
        x, on, frame = (np.stack(v) for v in zip(*[clip([P], [1.0], rng) for _ in range(20)]))
        po, pf = predict(net, x)
        fr += [((pf > 0.5) & (frame > 0)).sum(), frame.sum(), (pf > 0.5).sum()]
        for b in range(len(x)):
            starts = np.argwhere((on[b] > 0) & (np.pad(on[b], ((1, 0), (0, 0)))[:-1] == 0))
            true = [(t * HOP / SR, k + LO) for t, k in starts if t > 0]
            got = [(n[0], n[2]) for n in decode(po[b], pf[b], thr) if n[0] > 0]
            tot += [match(true, got), len(true), len(got)]
            for lo, hi in ((21, 40), (40, 60), (60, 80), (80, 109)):
                tr, g = ([n for n in v if lo <= n[1] < hi] for v in (true, got))
                band.setdefault((lo, hi - 1), np.zeros(3))[:] += [match(tr, g), len(tr), len(g)]
            used = set()  # whole chords: every note found and nothing extra within 60 ms
            for t, _ in sorted(true):
                if any(abs(t - u) < 0.12 for u in used):
                    continue
                used.add(t)
                want = {k for s, k in true if -0.001 <= s - t < 0.06}
                have = {k for s, k in got if -0.05 <= s - t < 0.11}
                g = group.setdefault(len(want), [0, 0])
                g[0] += want == have
                g[1] += 1
    return tot, band, group, fr


def report(net, pack, clips, thr):
    tot, band, group, fr = synthetic(net, pack, clips, thr)
    print(f"[{pack}] {int(tot[1])} notes at threshold {thr}")
    print("  note starts  precision %.3f  recall %.3f  F1 %.3f" % prf(*tot))
    print("  sounding     precision %.3f  recall %.3f  F1 %.3f" % prf(*fr))
    for (lo, hi), v in sorted(band.items()):
        print(f"  {name(lo)}-{name(hi)}: F1 {prf(*v)[2]:.3f} ({int(v[1])} notes)")
    print("  struck together, all right and nothing extra: " + ", ".join(f"{n}: {a / b:.0%} of {b}" for n, (a, b) in sorted(group.items()) if n <= 6))


def real(net, pack, thr):
    folder, exact, tot = RAW / pack, 0, np.zeros(3)
    takes = json.loads((folder / "takes.json").read_text())
    for file, t in sorted(takes.items()):
        x, sr = sf.read(folder / file, dtype="float32", always_2d=True)
        g = np.gcd(sr, SR)
        x = resample_poly(x.mean(1), SR // g, sr // g).astype(np.float32)
        x = np.pad(x, (0, LOOKAHEAD * HOP + -len(x) % HOP))[None]
        po, pf = predict(net, x)
        want, got = set(t["midis"]), {n[2] for n in decode(po[0], pf[0], thr)}
        exact += want == got
        tot += [len(want & got), len(want), len(got)]
        if want != got:
            show = lambda ks: " ".join(name(m) for m in sorted(ks)) or "nothing"
            print(f"  {file}: played {show(want)}, missed {show(want - got)}, extra {show(got - want)}")
    print(f"[{pack}] {exact} of {len(takes)} takes exactly right.  precision %.3f  recall %.3f  F1 %.3f" % prf(*tot))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("model")
    p.add_argument("--pack")
    p.add_argument("--real", nargs="+", default=[])
    p.add_argument("--clips", type=int, default=400)
    p.add_argument("--thr", type=float, default=0.5)
    a = p.parse_args()
    net = load(a.model, "mps" if torch.backends.mps.is_available() else "cpu")
    if a.pack:
        report(net, a.pack, a.clips, a.thr)
    for pack in a.real:
        real(net, pack, a.thr)
