"""Shared constants, note names and decoding of model output into notes."""
import re
from pathlib import Path

import numpy as np

SR = 16000          # model sample rate
HOP = 256           # 16 ms per frame
LO, KEYS = 21, 88   # MIDI 21 (A0) to 108 (C8)
LOOKAHEAD = 3       # output frame t describes frame t - LOOKAHEAD (48 ms)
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
