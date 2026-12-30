"""Makes labelled practice audio from sample packs: random playing, then a random room and microphone."""
import numpy as np
from scipy.signal import fftconvolve

from common import HOP, KEYS, LO, LOOKAHEAD, PACKS, SR

SHAPES = [(0, 4, 7), (0, 3, 7), (0, 4, 7, 10), (0, 4, 7, 11), (0, 3, 7, 10), (0, 3, 6), (0, 5, 7), (0, 2, 7), (0, 7), (0, 12), (0, 4), (0, 3)]


class Pack:
    def __init__(self, name):
        self.bank = np.load(PACKS / name / "bank.npy", mmap_mode="r")
        ix = np.load(PACKS / name / "index.npz")
        self.start, self.size, self.peak, self.audible = ix["start"], ix["size"], ix["peak"], ix["audible"]
        self.rows = {}
        for i in np.lexsort((ix["layer"], ix["midi"])):
            self.rows.setdefault(int(ix["midi"][i]), []).append(int(i))
        self.top = float(self.peak.max())

    def sample(self, midi, vel):
        rows = self.rows[midi]
        i = rows[min(int(vel * len(rows)), len(rows) - 1)]
        s = self.start[i]
        return self.bank[s:s + self.size[i]].astype(np.float32) * (self.peak[i] / self.top / 32767), int(self.audible[i])


def _key(rng, keys):
    m = rng.integers(LO, LO + KEYS) if rng.random() < 0.3 else int(round(rng.normal(62, 13)))
    return int(np.clip(m, keys[0], keys[-1]))


def compose(rng, keys, start, end):
    """[(on, off, midi, velocity)]. Half is musical, half is arbitrary notes so wrong notes are heard as played."""
    ev, t = [], start + rng.uniform(0, 0.6)
    style = rng.choice(["chords", "melody", "random", "both", "repeat"], p=[0.27, 0.18, 0.25, 0.22, 0.08])
    loud = rng.uniform(0.15, 0.9)
    pace = rng.uniform(0.12, 0.9)
    vel = lambda: float(np.clip(rng.normal(loud, 0.12), 0, 0.999))
    cur = _key(rng, keys)
    while t < end:
        step = pace * rng.choice([0.5, 1, 1, 2])
        hold = step * rng.uniform(0.4, 1.6)
        if style == "random":
            ks = {_key(rng, keys) for _ in range(rng.choice([1, 2, 3, 4, 5, 6], p=[.25, .22, .2, .15, .1, .08]))}
        elif style == "repeat":
            ks = {cur} if rng.random() < 0.8 else {cur := _key(rng, keys)}
        else:
            ks = set()
            if style in ("melody", "both"):
                cur = int(np.clip(cur + rng.choice([-4, -3, -2, -1, 0, 1, 2, 3, 4, 7, -7]), keys[0], keys[-1]))
                ks.add(cur)
            if style == "chords" or (style == "both" and rng.random() < 0.5):
                shape, root = SHAPES[rng.integers(len(SHAPES))], _key(rng, keys)
                ks |= {root + s + 12 * int(rng.random() < 0.2) for s in shape}
        roll = 0.0 if rng.random() < 0.7 else rng.uniform(0, 0.09)
        for i, k in enumerate(sorted(k for k in ks if k in keys)):
            on = t + max(0, rng.normal(0, 0.006)) + i * roll
            ev.append((on, on + max(0.06, hold), k, vel()))
        t += max(0.09, step)
    if rng.random() < 0.35:  # sustain pedal: notes ring until it lifts
        lift = np.arange(start, end + 8, rng.uniform(0.8, 3))
        ev = [(on, max(off, float(lift[np.searchsorted(lift, off)])), k, v) for on, off, k, v in ev]
    return ev


def mistuning(rng):
    """Cents each key is off, fixed for a whole clip like a real piano, and how far apart its strings have drifted."""
    worn = rng.choice([3, 8, 15], p=[0.4, 0.4, 0.2])
    cents = rng.normal(0, worn, KEYS)
    bad = rng.random(KEYS) < rng.choice([0, 0.05, 0.2], p=[0.4, 0.4, 0.2])  # a few keys well out
    cents[bad] += rng.uniform(-35, 35, bad.sum())
    split = np.where(rng.random(KEYS) < 0.3, rng.uniform(1, 12, KEYS), 0)
    # stay on the right side of halfway to the next key, or the label would be a guess
    return np.stack([np.clip(cents, -40, 40), split], 1)


def bend(s, cents):
    return np.interp(np.arange(0, len(s) - 1, 2 ** (cents / 1200)), np.arange(len(s)), s).astype(np.float32)


def mix(a, b):
    n = min(len(a), len(b))
    return 0.6 * a[:n] + 0.4 * b[:n]


def play(pack, rng, ev, n):
    """Events (seconds) -> audio of n samples, onset and sounding labels."""
    T = n // HOP
    x = np.zeros(n + SR, np.float32)
    onset, frame = np.zeros((T, KEYS), np.float32), np.zeros((T, KEYS), np.float32)
    tune = mistuning(rng)
    tune[:, 0] = np.clip(tune[:, 0] + rng.normal(0, 8), -45, 45)
    again = {}
    for on, off, k, v in sorted(ev, reverse=True):  # latest first, so each knows when its key is struck again
        cut = min(off, again.get(k, 1e9))
        if again.get(k, 1e9) - on < 0.06:
            continue
        again[k] = on
        s, audible = pack.sample(k, v)
        cents, split = tune[k - LO]
        s = bend(s, cents) if split < 1 else mix(bend(s, cents), bend(s, cents + split))
        a, length = int(round(on * SR)), int((cut - on) * SR)
        fade = int(SR * rng.uniform(0.04, 0.12))
        if length + fade < len(s):
            s = s[:length + fade]
            s[-fade:] *= np.linspace(1, 0, fade, dtype=np.float32) ** 2
        lo, hi = max(a, 0), min(a + len(s), len(x))
        if hi > lo:
            x[lo:hi] += s[lo - a:hi - a]
        f0 = a // HOP
        f1 = (a + min(length + fade // 2, audible)) // HOP
        if f1 > 0 and f0 < T:
            frame[max(f0, 0):max(f1, f0 + 1, 1), k - LO] = 1
        if 0 <= f0 < T:
            onset[f0:f0 + 2, k - LO] = 1
    return x[:n], onset, frame


def room(x, rng, hard=1.0):
    """Reverb, microphone response, noise, knocks and level."""
    n = len(x)
    if rng.random() < 0.7 * hard:
        rt = rng.uniform(0.1, 0.7)
        t = np.arange(int(rt * SR)) / SR
        ir = rng.standard_normal(len(t)) * 10 ** (-3 * t / rt)
        ir *= rng.uniform(0.1, 0.8) / np.sqrt((ir ** 2).sum())
        ir[0] = 1
        x = fftconvolve(x, ir)[:n]
    f = np.fft.rfftfreq(n, 1 / SR)
    octv = np.log2(np.maximum(f, 20) / 20)
    curve = sum(rng.normal(0, 3.5 * hard) * np.cos(octv * w + rng.uniform(0, 6.28)) for w in (0.5, 1.1, 2.3, 4.1))
    cut = rng.uniform(20, 180)  # laptop microphones lose the bass
    hp = f ** 2 / (f ** 2 + cut ** 2)
    x = np.fft.irfft(np.fft.rfft(x) * 10 ** (curve / 20) * hp, n)
    ref = np.abs(x).max() if np.abs(x).max() > 1e-4 else 0.1
    colour = rng.uniform(0, 1.2)
    spec = np.fft.rfft(rng.standard_normal(n)) / np.maximum(f, 30) ** colour
    noise = np.fft.irfft(spec, n)
    x = x + noise / (noise.std() + 1e-9) * ref * 10 ** (rng.uniform(-75, -32) / 20)
    if rng.random() < 0.25 * hard:  # key and bench knocks
        for p in rng.integers(0, n - 800, rng.integers(1, 5)):
            x[p:p + 800] += rng.standard_normal(800) * np.exp(-np.arange(800) / rng.uniform(20, 200)) * ref * rng.uniform(0.02, 0.4)
    x = x / (np.abs(x).max() + 1e-9) * 10 ** (rng.uniform(-36, -0.5) / 20)
    if rng.random() < 0.1 * hard:
        x = np.tanh(x * rng.uniform(1, 4))
    return x.astype(np.float32)


def clip(packs, weights, rng, frames=256, hard=1.0):
    """One example: pcm of (frames + LOOKAHEAD) hops, onset and sounding labels of `frames`."""
    pack = packs[rng.choice(len(packs), p=weights)]
    n = (frames + LOOKAHEAD) * HOP
    keys = range(min(pack.rows), max(pack.rows) + 1)
    ev = [] if rng.random() < 0.04 else compose(rng, keys, -2.0, n / SR)
    x, onset, frame = play(pack, rng, [e for e in ev if e[2] in pack.rows], n)
    return room(x, rng, hard), onset[:frames], frame[:frames]
