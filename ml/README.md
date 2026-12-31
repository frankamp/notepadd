# Note model

Piano audio (PCM) in, notes out. It reports which keys were struck, when, and when they stop sounding. It knows nothing about chords or keys: naming F♯m is the job of whatever reads its output (`analyse` in `prototypes/music.js`).

- **Input:** 16 kHz mono samples.
- **Output:** every 16 ms, 88 probabilities each for a quick **guess** (16 to 32 ms after the strike), a **sure** answer (64 to 80 ms after) and what is still **sounding**. `Tracker` in `common.py` turns these into live events: guess, confirm, retract, late.
- It slides forward: each step takes 16 ms of sound plus a small state, and never reprocesses the past. The state is a few recent frames and, for each key, running averages that fade at learned speeds.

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
| `transcribe.py` | Notes from a file, or live with `--mic` |
| `export.py` | One 16 ms step as an ONNX file for the browser |
| `publish.py` | Puts a model and two pianos in the Lab page |
