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

from common import HOP, LO, LOOKAHEAD, RAW, SR, Tracker, decode, name
from model import Notes
from synth import Pack, clip


def load(path, dev="cpu"):
    net = Notes()
    net.load_state_dict(torch.load(path, map_location="cpu")["model"])
    return net.eval().to(dev)


@torch.no_grad()
def predict(net, x):
    """pcm [batch, samples] -> guess, sure, sounding probabilities, frame by frame as they come out live."""
    dev = next(net.parameters()).device
    return [o.sigmoid().cpu().numpy() for o in net(torch.from_numpy(x).to(dev))]


def live(guess, sure, true, tally, g_thr, s_thr):
    """Play one clip through the Tracker and tally what a player would have seen."""
    tr, shown, left = Tracker(g_thr, s_thr), [], list(true)
    for f in range(len(guess)):
        now = (f + 1) * HOP / SR  # the sound this answer needed has only just arrived
        for what, k in tr.step(guess[f], sure[f]):
            if what in ("guess", "late"):
                shown.append([now, k, what == "late"])
            elif what == "retract":
                next(s for s in reversed(shown) if s[1] == k).append("gone")
    for s in shown:
        near = [n for n in left if n[1] == s[1] and -0.02 <= s[0] - n[0] <= 0.15]
        gone = len(s) > 3
        tally["shown"] += 1
        tally["taken back"] += gone
        if near and not gone:
            left.remove(near[0])
            tally["right"] += 1
            tally["ms"].append((s[0] - near[0][0] - HOP / SR / 2) * 1000)  # labels are to the nearest frame
        elif not gone:
            tally["wrong, stayed"] += 1
    tally["played"] += len(true)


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


def synthetic(net, pack, clips, thr, g_thr, seed=999):
    rng, P = np.random.default_rng(seed), Pack(pack)
    tot, band, group, fr = np.zeros(3), {}, {}, np.zeros(3)
    tally = {k: 0 for k in ("played", "shown", "right", "taken back", "wrong, stayed")} | {"ms": []}
    for _ in range(clips // 20):
        x, on, frame = (np.stack(v) for v in zip(*[clip([P], [1.0], rng) for _ in range(20)]))
        pg, ps, pf = predict(net, x)
        po, pf = ps[:, LOOKAHEAD:], pf[:, LOOKAHEAD:]
        fr += [((pf > 0.5) & (frame > 0)).sum(), frame.sum(), (pf > 0.5).sum()]
        for b in range(len(x)):
            starts = np.argwhere((on[b] > 0) & (np.pad(on[b], ((1, 0), (0, 0)))[:-1] == 0))
            true = [(t * HOP / SR, k + LO) for t, k in starts if t > 0]
            got = [(n[0], n[2]) for n in decode(po[b], pf[b], thr) if n[0] > 0]
            tot += [match(true, got), len(true), len(got)]
            live(pg[b], ps[b], true, tally, g_thr, thr)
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
    return tot, band, group, fr, tally


def report(net, pack, clips, thr, g_thr):
    tot, band, group, fr, live = synthetic(net, pack, clips, thr, g_thr)
    print(f"[{pack}] {int(tot[1])} notes at threshold {thr}")
    print("  note starts  precision %.3f  recall %.3f  F1 %.3f" % prf(*tot))
    print("  sounding     precision %.3f  recall %.3f  F1 %.3f" % prf(*fr))
    for (lo, hi), v in sorted(band.items()):
        print(f"  {name(lo)}-{name(hi)}: F1 {prf(*v)[2]:.3f} ({int(v[1])} notes)")
    print("  struck together, all right and nothing extra: " + ", ".join(f"{n}: {a / b:.0%} of {b}" for n, (a, b) in sorted(group.items()) if n <= 6))
    ms, n = np.array(live["ms"] or [np.nan]), max(live["shown"], 1)
    print(f"  live: {live['right'] / live['played']:.0%} of notes shown, half within {np.median(ms):.0f} ms, 90% within {np.percentile(ms, 90):.0f} ms")
    print(f"        of everything shown, {live['taken back'] / n:.0%} was taken back and {live['wrong, stayed'] / n:.0%} was wrong and stayed")


def real(net, pack, thr):
    folder, exact, tot = RAW / pack, 0, np.zeros(3)
    takes = json.loads((folder / "takes.json").read_text())
    for file, t in sorted(takes.items()):
        x, sr = sf.read(folder / file, dtype="float32", always_2d=True)
        g = np.gcd(sr, SR)
        x = resample_poly(x.mean(1), SR // g, sr // g).astype(np.float32)
        x = np.pad(x, (0, LOOKAHEAD * HOP + -len(x) % HOP))[None]
        _, ps, pf = predict(net, x)
        want, got = set(t["midis"]), {n[2] for n in decode(ps[0, LOOKAHEAD:], pf[0, LOOKAHEAD:], thr)}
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
    p.add_argument("--thr", type=float, default=0.5, help="how sure the final answer must be")
    p.add_argument("--guess", type=float, default=0.5, help="how sure the quick guess must be: lower is faster and wronger")
    a = p.parse_args()
    net = load(a.model, "mps" if torch.backends.mps.is_available() else "cpu")
    if a.pack:
        report(net, a.pack, a.clips, a.thr, a.guess)
    for pack in a.real:
        real(net, pack, a.thr)
