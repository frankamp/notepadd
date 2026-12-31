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
uv run evaluate.py runs/base.pt --real mine-chords mine-cs       # before
uv run train.py --name mine --init runs/base.pt --packs mine:3 salamander:1 --steps 3000 --lr 3e-4
uv run evaluate.py runs/mine.pt --real mine-chords mine-cs       # after
```

Fine-tuning like this is the default. For a full cycle, leave out `--init` and use `--steps 9000 --lr 2e-3`. Recordings stay in `data/`, which git ignores, so back them up yourself.

## Build the base model from scratch

Get the [Salamander Grand Piano](https://github.com/sfzinstruments/SalamanderGrandPiano) (Alexander Holm, CC BY 3.0) into `data/raw/salamander/`, then:

```sh
uv run prepare.py salamander
uv run train.py --name base
```

A second piano that is never trained on, from the [University of Iowa samples](https://theremin.music.uiowa.edu/MISpiano.html) (free for any use), goes in `data/raw/iowa/`:

```sh
uv run prepare.py iowa
uv run evaluate.py runs/base.pt --pack iowa
```

## Files

| File | Job |
| --- | --- |
| `prepare.py` | Folder of single notes to a playable sample pack |
| `synth.py` | Random playing on a pack, with mistuning, room, microphone and noise |
| `model.py` | The network |
| `train.py` | Training and fine-tuning. Checks the GPU against the CPU first |
| `evaluate.py` | Scores on a pack or on your real takes |
| `transcribe.py` | Notes from a file, or live with `--mic` |
| `export.py` | One 16 ms step as an ONNX file for the browser |
| `publish.py` | Puts a model and two pianos in the Lab page. `--watch` follows training |
