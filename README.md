# notepadd

Learn piano and cello by seeing the music you play. Free, runs on your own computer. Currently a prototype.

## Run the prototype

You need [Node.js](https://nodejs.org) and Chrome. There is nothing to install or build.

```sh
git clone https://github.com/frankamp/notepadd
cd notepadd
node serve.js
```

Open http://localhost:8123 in Chrome. Pages reload when you change a file in `prototypes/`. Press Ctrl-C to stop. If the port is taken, run `PORT=8200 node serve.js` and open that port instead.

| Page | What it does |
| --- | --- |
| Mirror | Piano: the note or chord you are playing, on the staff and by name |
| Trail | Writes the notation as you play. Click a note to lock it and practise copying it |
| Cello | Fingerboard, finger numbers and positions beside the staff |
| Read | A line of music that waits for the right note |
| Teach it | Records your own piano, key by key, to train the [note model](ml/README.md) |
| Lab | Play a keyboard and watch what the note model hears, and how fast. Needs a trained model: see [ml](ml/README.md) |

## Ways to play

- **Mouse:** click the keys on screen.
- **Computer keys:** `A` to `;` are the white keys, and `W E T Y U O P` the black ones. `Z` and `X` change octave. In Trail, `Q` locks or unlocks the last note.
- **Microphone:** click Microphone and allow it. It hears one note at a time for now, so chords need MIDI.
- **MIDI piano:** plug it in, then click Connect piano. Safari does not support this.
