"""Piano sound in, notes out.

  uv run notes.py song.wav                     a table of notes: start, end, name, confidence
  uv run notes.py song.wav -f json             one JSON object per line (also: csv)
  uv run notes.py song.wav -f midi -o song.mid a MIDI file, for any music program
  uv run notes.py song.wav -f npz -o song.npz  the raw probabilities, 88 keys every 16 ms
  uv run notes.py song.wav --events            what a live listener sees: guess, confirm, retract, late
  uv run notes.py mic                          live from the microphone, as events. Ctrl-C to stop
  uv run notes.py mic -f midi -o take.mid      record what you play, saved when you press Ctrl-C
  ... | uv run notes.py -                      raw PCM on stdin: 16 kHz, mono, 16-bit little-endian
  uv run notes.py --devices                    list microphones, for --device
"""
import argparse
import csv
import itertools
import json
import queue
import struct
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from scipy.signal import resample_poly

from common import HOP, LOOKAHEAD, SR, Tracker, decode, name
from evaluate import load

WEIGHTS = Path(__file__).parent / "weights" / "base.pt"
EVENTS = {"guess": "{}?", "confirm": "{}", "retract": "not {}", "late": "{} (late)"}


class Live:
    """Feed 16 kHz audio in any size; get (guess, sure, sounding) rows back, one per 16 ms.

    Carries its state forward and never looks back, so the chunk size changes nothing but speed.
    """

    def __init__(self, net):
        self.net, self.state, self.rest = net, net.start(1), np.zeros(0, np.float32)

    @torch.no_grad()
    def feed(self, x):
        x = np.concatenate([self.rest, x.astype(np.float32)])
        n = len(x) // HOP * HOP
        self.rest = x[n:]
        for i in range(0, n, 64 * HOP):
            out, self.state = self.net.step(torch.from_numpy(x[None, i:min(i + 64 * HOP, n)].copy()), self.state)
            yield from zip(*(o[0].sigmoid().numpy() for o in out))


def from_file(path):
    x, sr = sf.read(path, dtype="float32", always_2d=True)
    g = np.gcd(sr, SR)
    yield resample_poly(x.mean(1), SR // g, sr // g).astype(np.float32)
    yield np.zeros((LOOKAHEAD + 1) * HOP, np.float32)  # let the last answers out


def from_stdin():
    odd = b""
    while data := sys.stdin.buffer.read1(HOP * 2):
        data = odd + data
        n = len(data) // 2 * 2
        odd = data[n:]
        yield np.frombuffer(data[:n], "<i2").astype(np.float32) / 32768
    yield np.zeros((LOOKAHEAD + 1) * HOP, np.float32)


def from_mic(device):
    import sounddevice as sd
    q = queue.Queue()
    with sd.InputStream(samplerate=SR, channels=1, blocksize=HOP, latency="low", device=device, callback=lambda d, *_: q.put(d[:, 0].copy())):
        print("Listening. Ctrl-C to stop.", file=sys.stderr)
        yield from check_mic(q.get() for _ in itertools.count())


def check_mic(blocks):
    """Pass the sound on, but say so when there is nothing in it."""
    loudest, told = 0.0, False
    for n, x in enumerate(blocks, 1):
        loudest = max(loudest, float(np.abs(x).max()))
        t = n * HOP / SR
        if not told and t >= 2 and loudest == 0:
            told = True
            print("\nThe microphone is sending pure silence, which means this terminal is not allowed to use it.\n"
                  "On a Mac: System Settings > Privacy & Security > Microphone, switch on your terminal app,\n"
                  "then quit and reopen it. Or pick another microphone: --devices, then --device.", file=sys.stderr)
        elif not told and t >= 6 and loudest < 0.001:
            told = True
            print("Very quiet so far. Move closer, or raise the input level in System Settings > Sound.", file=sys.stderr)
        yield x


def midi_file(notes):
    """A plain one-track MIDI file. The model does not judge loudness, so every note gets the same."""
    ev = sorted([(round(s * 960), 1, m) for s, _, m, _ in notes] + [(max(round(e * 960), round(s * 960) + 1), 0, m) for s, e, m, _ in notes])
    body, last = b"\x00\xff\x51\x03\x07\xa1\x20\x00\xc0\x00", 0  # 120 beats a minute, piano
    for t, on, m in ev:
        d, last = t - last, t
        var = bytes([d & 127])
        while d := d >> 7:
            var = bytes([d & 127 | 128]) + var
        body += var + bytes([0x90 if on else 0x80, m, 80])
    body += b"\x00\xff\x2f\x00"
    return b"MThd" + struct.pack(">IHHH", 6, 0, 1, 480) + b"MTrk" + struct.pack(">I", len(body)) + body


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("input", nargs="?", help="a sound file (wav, flac, ogg, mp3), 'mic', or '-' for raw PCM on stdin")
    p.add_argument("-f", "--format", choices=["text", "json", "csv", "midi", "npz"], default="text")
    p.add_argument("-o", "--out", help="write here instead of the terminal")
    p.add_argument("--events", action="store_true", help="live events instead of finished notes (the default for mic and stdin)")
    p.add_argument("--notes", action="store_true", help="finished notes, printed at the end, even for mic and stdin")
    p.add_argument("--guess", type=float, default=0.5, help="how sure a quick guess must be, 0 to 1. Lower is sooner and wronger")
    p.add_argument("--sure", type=float, default=0.5, help="how sure the final answer must be, 0 to 1. Higher is fewer wrong notes, more missed")
    p.add_argument("--weights", default=WEIGHTS, help="a model from runs/, instead of the shared one")
    p.add_argument("--device", help="microphone name or number")
    p.add_argument("--devices", action="store_true", help="list microphones and stop")
    a = p.parse_args()
    if a.devices:
        import sounddevice as sd
        for i, d in enumerate(sd.query_devices()):
            if d["max_input_channels"]:
                print(f"{i:3d}  {d['name']}")
        return
    if not a.input:
        p.error("say what to listen to: a sound file, mic, or -")
    binary = a.format in ("midi", "npz")
    if binary and not a.out:
        p.error(f"-f {a.format} needs a file: -o name")
    if binary and a.events:
        p.error(f"--events cannot be written as {a.format}")
    events = a.events or (a.input in ("mic", "-") and not a.notes and not binary)
    if a.input not in ("mic", "-") and not Path(a.input).exists():
        p.error(f"no such file: {a.input}")

    torch.set_num_threads(1)
    live, track, rows = Live(load(a.weights)), Tracker(a.guess, a.sure), []
    source = from_mic(int(a.device) if (a.device or "").isdigit() else a.device) if a.input == "mic" else from_stdin() if a.input == "-" else from_file(a.input)
    out = open(a.out, "w", newline="") if a.out and not binary else sys.stdout
    table = csv.writer(out)
    if a.format == "csv":
        table.writerow(["time", "event", "midi", "note"] if events else ["start", "end", "midi", "note", "confidence"])
    n = 0
    try:
        for x in source:
            for g, s, f in live.feed(x):
                n += 1
                if not events:
                    rows.append((g, s, f))
                    continue
                t, got = round(n * HOP / SR, 3), track.step(g, s)  # the moment the answer was ready
                if a.format == "text" and got:
                    print(f"{t:8.2f}  " + "  ".join(EVENTS[w].format(name(m)) for w, m in got), file=out, flush=True)
                for w, m in got:
                    if a.format == "json":
                        print(json.dumps({"time": t, "event": w, "midi": m, "note": name(m)}), file=out, flush=True)
                    elif a.format == "csv":
                        table.writerow([t, w, m, name(m)])
                        out.flush()
    except KeyboardInterrupt:
        pass
    if events:
        return
    guess, sure, sounding = (np.array([r[i] for r in rows], np.float32).reshape(-1, 88) for i in range(3))
    if a.format == "npz":  # lined up, so row t is about time t x 16 ms in both
        np.savez_compressed(a.out, onset=sure[LOOKAHEAD:], sounding=sounding[LOOKAHEAD:], seconds_per_row=HOP / SR, lowest_midi=21)
        return
    notes = decode(sure[LOOKAHEAD:], sounding[LOOKAHEAD:], a.sure)
    if a.format == "midi":
        Path(a.out).write_bytes(midi_file(notes))
    for s, e, m, c in notes:
        if a.format == "text":
            print(f"{s:8.2f}  {e:8.2f}  {name(m):4s} {c:.0%}", file=out)
        elif a.format == "json":
            print(json.dumps({"start": round(s, 3), "end": round(e, 3), "midi": m, "note": name(m), "confidence": round(c, 3)}), file=out)
        elif a.format == "csv":
            table.writerow([round(s, 3), round(e, 3), m, name(m), round(c, 3)])
    if a.out:
        print(f"{len(notes)} notes -> {a.out}", file=sys.stderr)


if __name__ == "__main__":
    try:
        main()
    except BrokenPipeError:  # the reader, such as head, had enough
        sys.stderr.close()
