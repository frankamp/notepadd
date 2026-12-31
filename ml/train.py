"""Train on synthesized playing, or fine-tune on your own piano.

  uv run train.py --name base
  uv run train.py --name mine --init runs/base.pt --packs mine:3 salamander:1 --steps 3000 --lr 3e-4
"""
import argparse
import copy
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, IterableDataset, get_worker_info

from common import GUESS, LOOKAHEAD, RUNS
from model import Notes
from synth import Pack, clip


class Clips(IterableDataset):
    def __init__(self, packs, weights, seed):
        self.names, self.w, self.seed = packs, np.array(weights) / sum(weights), seed

    def __iter__(self):
        rng = np.random.default_rng([self.seed, get_worker_info().id])
        packs = [Pack(n) for n in self.names]
        while True:
            yield clip(packs, self.w, rng)


def loss_of(net, x, on, fr):
    guess, sure, sounding = net(x)  # full precision: half gave NaNs on Apple GPUs and saved little
    T, bce = on.shape[1], F.binary_cross_entropy_with_logits
    a = bce(guess[:, GUESS:GUESS + T], on, pos_weight=on.new_tensor(4.0))
    b = bce(sure[:, LOOKAHEAD:], on, pos_weight=on.new_tensor(4.0))
    c = bce(sounding[:, LOOKAHEAD:], fr, pos_weight=on.new_tensor(1.5))
    return 8 * a + 8 * b + 2 * c


def check_device(net, dev, packs):
    """GPU backends have returned silently wrong numbers here. Compare one step with the CPU before trusting it."""
    rng, P = np.random.default_rng(0), Pack(packs[0])
    batch = [torch.from_numpy(np.stack(v)) for v in zip(*[clip([P], [1.0], rng) for _ in range(2)])]
    grads = []
    for d in ("cpu", dev):
        n = copy.deepcopy(net).to(d)
        loss_of(n, *(b.to(d) for b in batch)).backward()
        grads.append(torch.cat([p.grad.flatten().cpu() for p in n.parameters()]))
    off = ((grads[0] - grads[1]).norm() / grads[0].norm()).item()
    print(f"device check: {dev} gradients differ from cpu by {off:.1e}", flush=True)
    if not off < 1e-3:
        raise SystemExit(f"{dev} is computing wrong results with torch {torch.__version__}. Not training on it.")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--name", default="base")
    p.add_argument("--packs", nargs="+", default=["salamander"], help="pack or pack:weight")
    p.add_argument("--init")
    p.add_argument("--steps", type=int, default=10000)
    p.add_argument("--batch", type=int, default=24)
    p.add_argument("--lr", type=float, default=2e-3)
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--seed", type=int, default=1)
    a = p.parse_args()
    dev = "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(a.seed)
    spec = [s.split(":") for s in a.packs]
    net = Notes().to(dev)
    if a.init:
        net.load_state_dict(torch.load(a.init, map_location=dev)["model"])
    ema = {k: v.detach().clone() for k, v in net.state_dict().items()}
    opt = torch.optim.AdamW(net.parameters(), a.lr, weight_decay=1e-3)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=a.steps, pct_start=0.05)
    data = DataLoader(Clips([s[0] for s in spec], [float(s[1]) if len(s) > 1 else 1 for s in spec], a.seed), a.batch, num_workers=a.workers, prefetch_factor=4)
    RUNS.mkdir(exist_ok=True)

    def save():
        tmp = RUNS / f"{a.name}.tmp"
        torch.save({"model": {k: v.cpu() for k, v in ema.items()}, "args": vars(a), "step": i}, tmp)
        tmp.replace(RUNS / f"{a.name}.pt")

    print(f"{sum(q.numel() for q in net.parameters()):,} parameters on {dev}", flush=True)
    check_device(net, dev, [s[0] for s in spec])
    t0, run = time.time(), []
    for i, (x, on, fr) in enumerate(data, 1):
        x, on, fr = x.to(dev), on.to(dev), fr.to(dev)
        loss = loss_of(net, x, on, fr)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        sched.step()
        d = min(0.999, i / (i + 20))
        with torch.no_grad():
            for k, v in net.state_dict().items():
                ema[k].lerp_(v, 1 - d) if v.is_floating_point() else ema[k].copy_(v)
        run.append(loss.detach())
        if i % 100 == 0 or i == a.steps:
            mean = torch.stack(run).mean().item()
            if not np.isfinite(mean):
                raise SystemExit("loss is not finite, stopping")
            print(f"step {i:6d}  loss {mean:.4f}  {time.time() - t0:.0f}s", flush=True)
            run = []
        if i % 1000 == 0 or i == a.steps:
            save()
        if i == a.steps:
            break


if __name__ == "__main__":
    main()
