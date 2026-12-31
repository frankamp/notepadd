"""Shared constants, note names and decoding of model output into notes."""
import re
from pathlib import Path

import numpy as np

SR = 16000          # model sample rate
HOP = 256           # 16 ms per frame
LO, KEYS = 21, 88   # MIDI 21 (A0) to 108 (C8)
GUESS = 1           # the quick answer in frame t is about frame t - 1: 16 to 32 ms after the strike
LOOKAHEAD = 4       # the sure answer, and sounding, are about frame t - 4: 64 to 80 ms after
RAW = Path(__file__).parent / "data" / "raw"
PACKS = Path(__file__).parent / "data" / "packs"
RUNS = Path(__file__).parent / "runs"

_PC = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}
_NAMES = "C C# D D# E F F# G G# A A# B".split()


def midi(name):
    m = re.fullmatch(r"([A-G])([#b]?)(\d)", name)
    return _PC[m[1]] + {"#": 1, "b": -1, "": 0}[m[2]] + 12 * (int(m[3]) + 1)


def name(m):
    return f"{_NAMES[m % 12]}{m // 12 - 1}"


def decode(onset, frame, on_thr=0.5, off_thr=0.3):
    """Probabilities [frames, 88], already aligned -> [(start_s, end_s, midi, confidence)]."""
    T = len(onset)
    pad = np.pad(onset, ((2, 2), (0, 0)))
    peak = (onset > on_thr) & (onset > pad[1:-3]) & (onset > pad[:-4]) & (onset >= pad[3:-1]) & (onset >= pad[4:])
    notes = []
    for k in range(KEYS):
        starts = np.flatnonzero(peak[:, k])
        for i, s in enumerate(starts):
            stop = starts[i + 1] if i + 1 < len(starts) else T
            quiet = np.flatnonzero(frame[s + 3:stop, k] < off_thr)
            e = s + 3 + quiet[0] if len(quiet) else stop
            notes.append((s * HOP / SR, min(e, T) * HOP / SR, k + LO, float(onset[s, k])))
    return sorted(notes)


class Tracker:
    """Live answers. Feed one frame of probabilities (guess, sure) at a time; get events back:

    ("guess", midi)    shown at once
    ("confirm", midi)  the sure answer agrees
    ("retract", midi)  it does not, take it back
    ("late", midi)     the guess missed it, the sure answer did not
    """

    def __init__(self, guess_thr=0.5, sure_thr=0.5):
        self.g, self.s, self.t = guess_thr, sure_thr, 0
        self.pending, self.last = {}, {}

    def step(self, guess, sure):
        out = []
        for k in np.flatnonzero((guess > self.g) | (sure > self.s)):
            k = int(k)
            if sure[k] > self.s and k in self.pending:
                del self.pending[k]
                self.last[k] = self.t
                out.append(("confirm", k + LO))
            elif self.t - self.last.get(k, -99) > 6 and k not in self.pending:
                self.last[k] = self.t
                if sure[k] > self.s:
                    out.append(("late", k + LO))
                else:
                    self.pending[k] = self.t
                    out.append(("guess", k + LO))
        for k, t in list(self.pending.items()):
            if self.t - t > LOOKAHEAD - GUESS + 2:
                del self.pending[k]
                out.append(("retract", k + LO))
        self.t += 1
        return out
