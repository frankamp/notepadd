# Note model

It listens to a piano and says which keys were struck, when, and when they stopped. Sound goes in as plain samples (PCM), notes come out. It does not know what a chord is: naming F♯m is left to whatever reads its output (`analyse` in `../prototypes/music.js`).

## Try it

You need [uv](https://docs.astral.sh/uv/). The trained model is included.

```sh
cd ml
uv run notes.py demo.flac
```

```
    0.50      1.46  C4   100%
    1.01      1.94  E4   100%
    1.50      2.45  G4   100%
    2.50      3.62  F#3  100%      <- three keys struck together, F♯ minor
    2.50      3.65  A3   100%
    2.51      3.63  C#4  100%
    4.00      4.62  C5   100%
```

Start, end, note, and how sure it is. That clip is played on the piano it was trained with, so it is the easy case. Exact numbers change as the model is retrained.

### Ways to get sound in

| | |
| --- | --- |
| A sound file | `uv run notes.py song.wav` (also flac, ogg, mp3) |
| The microphone | `uv run notes.py mic`. Pick one with `--devices` and `--device` |
| Another program | `ffmpeg -v error -i video.mp4 -ac 1 -ar 16000 -f s16le - \| uv run notes.py -` |

If the microphone gives nothing on a Mac, allow your terminal app under System Settings > Privacy & Security > Microphone, then quit and reopen it.

On stdin it expects raw samples: 16 kHz, mono, 16-bit little-endian.

### Ways to get notes out

| | |
| --- | --- |
| A table to read | the default |
| JSON, one object per line | `-f json` |
| Spreadsheet | `-f csv -o song.csv` |
| MIDI, for any music program | `-f midi -o song.mid` |
| Raw probabilities, for your own code | `-f npz -o song.npz` |
| What a live listener sees | `--events` |

These combine. `uv run notes.py mic -f midi -o take.mid` records what you play and saves it when you press Ctrl-C. `uv run notes.py mic -f json` streams live events to another program.

### Live events

The microphone and stdin give events as they happen. Add `--notes` for finished notes at the end instead.

```
    2.53  F#3?  A3?  A#3?  C#4?      guesses, 16 to 32 ms after the strike
    2.58  F#3  A3  C#4               confirmed, about 50 ms later
    2.62  not A#3                    taken back
```

| Event | Meaning |
| --- | --- |
| `guess` | Probably this note. Show it now |
| `confirm` | Still sure after hearing more |
| `retract` | It was wrong, take it back |
| `late` | Missed at first, sure now |

`--guess 0.3` speaks sooner and is wrong more often. `--sure 0.7` leaves fewer wrong notes and misses more.

## How it works

```mermaid
flowchart LR
  A["16 ms of sound"] --> B["How loud is each pitch?"]
  B --> C["Line up each key<br>with its overtones"]
  C --> D["Small neural network"]
  M[("Memory of what<br>is still ringing")] <--> D
  D --> G["Guess"]
  D --> S["Sure"]
  D --> R["Still sounding"]
```

1. **Slices.** Sound arrives as 16,000 numbers a second. Every 256 of them, 16 ms, the model takes one step.
2. **Pitches.** It measures the loudness of 291 pitches, three per semitone. It does this twice: a long look (up to 256 ms) that can tell neighbouring low notes apart, and a quick look (32 ms) that catches the hammer strike.
3. **Overtones.** One piano string sounds many pitches at once: the note, then a fainter one an octave up, and so on. The model gathers each key's own set, up to the 40th. That is how it tells a real C5 from the overtone of a C4, and it helps with low notes, whose overtones are easier to tell apart early than their slow fundamentals.
4. **Network.** Nine small layers compare each key with its neighbours and with recent moments. There are about 95,000 learned numbers, 0.4 MB.
5. **Memory.** Each key carries running averages that fade over anywhere from 30 ms to 4 seconds. That is how it knows an old note ringing from a new one struck. It never goes back over old sound, so a step takes about 2 ms of computing.
6. **Two answers.** A guess after 16 to 32 ms, and a sure one after 64 to 80 ms. The first makes it feel instant, the second cleans up.

**How it learned.** It has never heard a person play. `synth.py` invents random playing on a sampled Yamaha grand, then makes it worse: keys out of tune, room echo, noise, a thin microphone, knocks. Because the program chose the notes, it always knows the right answer.

**How good it is.** Scored on 3,755 invented notes per piano, with the mistuning, echo and noise left in, so this is a hard test. It is not yet a score on real recordings.

| | Yamaha, trained on | Iowa piano, never heard |
| --- | --- | --- |
| Struck notes it finds | 95% | 87% |
| Notes it reports that are real | 87% | 72% |
| Both combined (F1, 1.0 is perfect) | 0.91 | 0.79 |
| Three notes struck together, all right and nothing extra | 62% | 31% |
| Typical time to first answer | 24 ms | 24 ms |

**Where it struggles**

- Pianos unlike the one it learned from. Expect missed and phantom notes. Teaching it your piano (below) is the fix.
- Phantom notes above a real one, often at the pitch of an overtone, because overtones really are in the sound.
- The lowest and highest keys, and big chords.
- Anything that is not a piano. It was not trained on cello or voice.
- It does not judge loudness, so MIDI files come out at one even volume.

## Teach it your piano

1. Run `node serve.js` in the project root and open http://localhost:8123/collect.html.
2. **All the Cs**, up and then down. This learns how your piano is tuned.
3. **Every key, medium**, bottom to top. Each key is judged against your piano's own tuning, so mistuned keys are tagged correctly. Soft and Loud are optional but help.
4. **Test chords.** These, and the Cs, are never trained on. They measure real accuracy.

Then, in this folder:

```sh
uv run prepare.py mine
uv run evaluate.py weights/base.pt --real mine-chords mine-cs       # before
uv run train.py --name mine --init weights/base.pt --packs mine:3 salamander:1 --steps 3000 --lr 3e-4
uv run evaluate.py runs/mine.pt --real mine-chords mine-cs       # after
```

Fine-tuning like this is the default. For a full cycle, leave out `--init` and use `--steps 9000 --lr 2e-3`. Recordings stay in `data/`, which git ignores, so back them up yourself.

## Build the base model from scratch

You need [uv](https://docs.astral.sh/uv/) and about 3 GB of disk.

```sh
./download.sh                                    # samples, then sample packs. Safe to run again
uv run train.py --name base                      # about an hour on an M1 Max, saves every 1000 steps
uv run publish.py runs/base.pt --watch           # optional, in another terminal: play each checkpoint in the Lab
uv run evaluate.py runs/base.pt --pack iowa      # score on a piano it has never heard
uv run publish.py runs/base.pt --release         # make it the one version in the repository
```

It trains on the Salamander Grand Piano. The University of Iowa piano is only ever for measuring.

## Weights

There is one version, `weights/base.pt`, and the same model for the browser in `../prototypes/models/release.onnx`. `publish.py --release` replaces both.

## Files

| File | Job |
| --- | --- |
| `download.sh` | Fetches the samples and builds the packs |
| `prepare.py` | Folder of single notes to a playable sample pack |
| `synth.py` | Random playing on a pack, with mistuning, room, microphone and noise |
| `model.py` | The network |
| `train.py` | Training and fine-tuning. Checks the GPU against the CPU first |
| `evaluate.py` | Scores on a pack or on your real takes |
| `notes.py` | The command line: sound in, notes out |
| `export.py` | One 16 ms step as an ONNX file for the browser |
| `publish.py` | Puts a model and two pianos in the Lab page |

## Native on Android (experiment, not in the app)

`export_litert.py` converts everything after the pitch tables to a 0.42 MB LiteRT file and checks it against PyTorch (it needs its own environment, see the top of the file). `native/pitch.cpp` is the pitch part in C++. Timed on a Pixel 10 from adb with the screen off, LiteRT 2.5.0, median per 16 ms step:

| | flat out | one step every 16 ms |
|---|---|---|
| pitch part, processor | 0.2 ms | not measured |
| network, processor, 1 thread | 0.6 ms | 1.2 ms |
| network, graphics chip | 6.1 ms | 6.8 ms |

The whole step takes 8 to 9 ms in the app's WebView, measured with the screen on. With the screen off there were rare stalls of up to 0.26 s on the processor (0.36 s on the graphics chip); not yet checked in an app on screen.
