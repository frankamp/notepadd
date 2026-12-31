"""PCM in, notes out, one 16 ms step at a time.

Every layer looks only at the present and at a small state it carries forward, so running live never
reprocesses the past: step(audio, state) -> answers, state. Training runs the same code over whole clips.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from common import HOP, KEYS, SR

PER = 3          # pitch bins per semitone
WIN = 4096       # longest view of the sound, 256 ms, to tell close pitches apart
QUICK = 512      # sharpest view, 32 ms, to catch the attack
TOP = KEYS + 9   # semitones covered, up to about 7.4 kHz
# Semitones to the sub-octave, the note, and its overtones. The far ones (up to the 40th) only exist for
# low keys, where they give the pitch away long before the slow fundamental does.
HARM = [-12, 0, 12, 19, 24, 28, 31, 34, 36, 40, 43, 48, 55, 60, 64]


def bank(longest):
    k = torch.zeros(2, PER * TOP, longest)
    for b in range(PER * TOP):
        f = 27.5 * 2 ** ((b - 1) / (12 * PER))  # each key's middle bin is its pitch
        n = int(min(longest, max(QUICK, 34 * SR / f)))
        t = torch.arange(n, dtype=torch.float64)
        u, peak = (t + 0.5) / n, 0.8  # lopsided window: leans on the newest sound
        w = torch.where(u < peak, torch.sin(math.pi / 2 * u / peak), torch.cos(math.pi / 2 * (u - peak) / (1 - peak))) ** 2
        w = w / w.sum() * 2
        ph = 2 * math.pi * f / SR * t
        k[0, b, -n:], k[1, b, -n:] = (w * ph.cos()).float(), (w * ph.sin()).float()
    return k.reshape(-1, longest)


class Look(nn.Module):
    """Compare with a few recent moments and with neighbouring keys. State: the last frames it needs."""

    def __init__(self, ch, kt=1, kf=1, dil=1):
        super().__init__()
        # One convolution per moment. The same as a dilated convolution, which torch 2.16 gets wrong
        # on Apple GPUs when it is also depthwise.
        self.back = [i * dil for i in range(kt)]
        self.look = nn.ModuleList(nn.Conv2d(ch, ch, (1, kf), padding=(0, kf // 2), groups=ch, bias=False) for _ in self.back)
        self.norm = nn.BatchNorm2d(ch)
        self.mix = nn.Conv2d(ch, ch, 1)
        self.ch = ch

    def start(self, b):
        return self.mix.weight.new_zeros(b, self.ch, self.back[-1], KEYS)

    def forward(self, x, s):
        T, P = x.shape[2], self.back[-1]
        h = torch.cat([s, x], 2) if P else x
        y = sum(look(h[:, :, P - b:P - b + T]) for look, b in zip(self.look, self.back))
        return x + self.mix(F.relu(self.norm(y))), h[:, :, T:] if P else s


class Memory(nn.Module):
    """Each key keeps running averages that fade at learned speeds, 30 ms to 4 s. State: those averages.

    An average cannot lock on to a mistake the way fed-back answers can: new sound always washes it out.
    """

    def __init__(self, ch):
        super().__init__()
        tau = torch.logspace(math.log10(0.03), math.log10(4.0), ch) * SR / HOP
        a = torch.exp(-1 / tau)  # how much survives each step
        self.keep = nn.Parameter(torch.log(a / (1 - a)))
        self.norm = nn.BatchNorm2d(2 * ch)
        self.mix = nn.Conv2d(2 * ch, ch, 1)
        self.ch = ch

    def start(self, b):
        return self.keep.new_zeros(b, self.ch, 1, KEYS)

    def forward(self, x, s):
        B, C, T, K = x.shape
        a = torch.sigmoid(self.keep)
        if T == 1:
            m = s * a[:, None, None] + x * (1 - a)[:, None, None]
        else:  # the same sum for a whole clip at once
            t = torch.arange(T, device=x.device)
            lag = (t[:, None] - t[None]).clamp(min=0)
            w = torch.exp(lag * F.logsigmoid(self.keep)[:, None, None]) * (t[:, None] >= t[None]) * (1 - a)[:, None, None]
            m = torch.bmm(w, x.permute(1, 2, 0, 3).reshape(C, T, B * K).contiguous()).reshape(C, T, B, K).permute(2, 0, 1, 3).contiguous()
            m = m + s * torch.exp((t + 1) * F.logsigmoid(self.keep)[:, None])[None, :, :, None]
        return x + self.mix(F.relu(self.norm(torch.cat([m, x], 1)))), m[:, :, -1:]


class Notes(nn.Module):
    def __init__(self, ch=80):
        super().__init__()
        self.register_buffer("long", bank(WIN), persistent=False)
        self.register_buffer("quick", bank(QUICK), persistent=False)
        feats = 2 * PER * len(HARM)
        self.norm = nn.BatchNorm2d(feats)
        self.inp = nn.Conv2d(feats, ch, 1)
        self.body = nn.ModuleList([
            Look(ch, 3, 5), Look(ch, 1, 25), Memory(ch),
            Look(ch, 3, 3, 2), Look(ch, 1, 25), Memory(ch),
            Look(ch, 3, 3, 4), Memory(ch), Look(ch, 3, 5)])
        self.out = nn.Conv2d(ch, 3, 1)
        nn.init.constant_(self.out.bias, -4.0)

    def start(self, batch=1):
        """The state before any sound."""
        return [self.long.new_zeros(batch, WIN - HOP)] + [m.start(batch) for m in self.body]

    def stack(self, x):
        """Audio with its history -> each key lined up with its overtones: [batch, features, frames, 88]."""
        def view(x, k):
            n = k.shape[1]
            # contiguous() matters: torch 2.16 on Apple GPUs silently gets this product wrong on a view
            return (x[:, None] if x.shape[1] == n else x.unfold(1, n, HOP).contiguous()) @ k.T
        y = torch.cat([view(x, self.long), view(x[:, WIN - QUICK:], self.quick)], 2)
        B, T, _ = y.shape
        re, im = y.reshape(B, T, 2, 2, PER * TOP).unbind(3)
        p = torch.log10(re ** 2 + im ** 2 + 1e-10) / 2  # [batch, frames, long or quick, bins]
        n, bins, ch = PER * KEYS, PER * TOP, []
        for h in HARM:
            o = h * PER
            a, b = max(o, 0), min(o + n, bins)
            ch.append(F.pad(p[..., a:b], (a - o, o + n - b), value=-5.0))
        f = torch.stack(ch, 2).reshape(B, T, 2 * len(HARM), KEYS, PER)
        return f.permute(0, 2, 4, 1, 3).reshape(B, 2 * len(HARM) * PER, T, KEYS)

    def step(self, pcm, state):
        """pcm [batch, any whole number of hops]. Returns [batch, frames, 88] logits: guess, sure, sounding."""
        h = torch.cat([state[0], pcm], 1)
        with torch.no_grad():
            f = self.stack(h)
        x, new = self.inp(self.norm(f)), [h[:, pcm.shape[1]:]]
        for m, s in zip(self.body, state[1:]):
            x, s = m(x, s)
            new.append(s)
        x = self.out(F.relu(x))
        return (x[:, 0], x[:, 1], x[:, 2]), new

    def forward(self, pcm):
        return self.step(pcm, self.start(pcm.shape[0]))[0]
