"""PCM in, 88 onset and 88 sounding logits per 16 ms frame out. Causal, so it can run live."""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from common import HOP, KEYS, SR

PER = 3               # pitch bins per semitone
WIN = 4096            # longest analysis window, 256 ms
HARM = [-12, 0, 12, 19, 24, 28, 31, 34, 36]  # sub-octave, fundamental, harmonics 2 to 8, in semitones


def filterbank():
    bins = PER * (KEYS + 9)  # up to about 7.4 kHz
    k = torch.zeros(2, bins, WIN)
    for b in range(bins):
        f = 27.5 * 2 ** ((b - 1) / (12 * PER))  # each key's middle bin is its pitch
        n = int(min(WIN, max(512, 34 * SR / f)))
        t = torch.arange(n, dtype=torch.float64)
        w = torch.hann_window(n, dtype=torch.float64)
        w = w / w.sum() * 2
        ph = 2 * math.pi * f / SR * t
        k[0, b, -n:], k[1, b, -n:] = (w * ph.cos()).float(), (w * ph.sin()).float()  # windows end at "now"
    return k.reshape(2 * bins, WIN)


class Block(nn.Module):
    """Look along time (past only) or across keys, then mix channels. Residual."""

    def __init__(self, ch, kt=1, kf=1, dil=1):
        super().__init__()
        # One convolution per moment looked at: now, dil frames ago, 2 x dil ago. The same as a dilated
        # convolution, which torch 2.16 computes wrongly on Apple GPUs when it is also depthwise.
        self.back = [i * dil for i in range(kt)]
        self.look = nn.ModuleList(nn.Conv2d(ch, ch, (1, kf), padding=(0, kf // 2), groups=ch, bias=False) for _ in self.back)
        self.norm = nn.BatchNorm2d(ch)
        self.mix = nn.Conv2d(ch, ch, 1)

    def forward(self, x):
        T = x.shape[2]
        y = sum(look(F.pad(x, (0, 0, b, 0))[:, :, :T] if b else x) for look, b in zip(self.look, self.back))
        return x + self.mix(F.relu(self.norm(y)))


class Notes(nn.Module):
    portable = False  # export.py sets this: a plain convolution, which every runtime supports

    def __init__(self, ch=80):
        super().__init__()
        self.register_buffer("fb", filterbank(), persistent=False)
        self.norm = nn.BatchNorm2d(PER * len(HARM))
        self.inp = nn.Conv2d(PER * len(HARM), ch, 1)
        shape = [(3, 5, 1), (1, 25, 1), (3, 3, 2), (1, 25, 1), (3, 3, 4), (1, 25, 1), (3, 3, 8), (3, 5, 1)]
        self.body = nn.Sequential(*[Block(ch, *s) for s in shape])
        self.out = nn.Conv2d(ch, 2, 1)
        nn.init.constant_(self.out.bias, -4.0)

    def spectrum(self, pcm):
        x = F.pad(pcm, (WIN - HOP, 0))
        if self.portable:
            y = F.conv1d(x[:, None], self.fb[:, None], stride=HOP)
        else:
            # contiguous() matters: torch 2.16 on Apple GPUs silently gets this product wrong on a view
            y = (x.unfold(1, WIN, HOP).contiguous() @ self.fb.T).transpose(1, 2)
        re, im = y.chunk(2, 1)
        return torch.log10(re ** 2 + im ** 2 + 1e-10).transpose(1, 2) / 2  # [batch, frames, bins]

    def stack(self, pcm):
        """Line up each key with its own harmonics: [batch, harmonics x fine bins, frames, 88]."""
        s = self.spectrum(pcm)
        n, bins = PER * KEYS, s.shape[-1]
        ch = []
        for h in HARM:
            o = h * PER
            a, b = max(o, 0), min(o + n, bins)
            ch.append(F.pad(s[..., a:b], (a - o, o + n - b), value=-5.0))
        x = torch.stack(ch, 1)  # [batch, harmonics, frames, fine bins]
        B, H, T, _ = x.shape
        return x.reshape(B, H, T, KEYS, PER).permute(0, 1, 4, 2, 3).reshape(B, H * PER, T, KEYS)

    def forward(self, pcm):
        with torch.no_grad(), torch.autocast(pcm.device.type, enabled=False):
            x = self.stack(pcm)
        x = self.out(F.relu(self.body(self.inp(self.norm(x)))))
        return x[:, 0], x[:, 1]  # onset, sounding: [batch, frames, 88]
