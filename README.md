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
| Lab | Play a keyboard and watch what the note model hears, and how fast. The model is included and still learning, so expect some wrong notes |

## Ways to play

- **Mouse:** click the keys on screen.
- **Computer keys:** `A` to `;` are the white keys, and `W E T Y U O P` the black ones. `Z` and `X` change octave. In Trail, `Q` locks or unlocks the last note.
- **Microphone:** click the microphone and allow it. Mirror and Trail hear piano chords; hold the microphone button to switch to cello. Cello hears two strings together, and Read one note at a time.
- **MIDI piano:** plug it in, then choose Connect a MIDI piano in Options (the sliders button). After the first time it connects by itself. Safari does not support this.

## Android app

The same pages for piano and cello, working offline. It asks only for the microphone and has no internet access. You need Java 17 and the Android SDK:

```sh
cd android
export ANDROID_HOME=~/Library/Android/sdk   # where Android Studio puts it on a Mac
./gradlew assembleDebug
adb install -r app/build/outputs/apk/debug/app-debug.apk
```

Needs Android 11 or newer, with an up to date Android System WebView. "Teach it" is only in the browser version.

## The note model

A small neural network listens to a piano and says which keys were struck, first as a quick guess about 25 ms after the strike, then a surer answer about 50 ms later. Try it in the Lab, or from the command line:

```sh
cd ml
uv run notes.py demo.flac                      # a table of notes
uv run notes.py mic                            # live from your microphone
uv run notes.py song.wav -f midi -o song.mid   # also json, csv and raw probabilities
```

[How it works, every option, and teaching it your own piano](ml/README.md)

### Train it yourself

You do not need this to use the app.

```sh
cd ml
./download.sh                  # piano samples, about 800 MB
uv run train.py --name base    # about an hour on an M1 Max
```

## Credits

- Piano sounds: [Salamander Grand Piano](https://github.com/sfzinstruments/SalamanderGrandPiano) by Alexander Holm, [CC BY 3.0](https://creativecommons.org/licenses/by/3.0/) (also heard in `ml/demo.flac`), and the [University of Iowa Musical Instrument Samples](https://theremin.music.uiowa.edu/MIS.html). Both shortened and resampled for the Lab.
- Music font: [Bravura](https://github.com/steinbergmedia/bravura) by Steinberg, SIL Open Font License.
- [ONNX Runtime Web](https://github.com/microsoft/onnxruntime) by Microsoft, MIT.
- [LiteRT](https://github.com/google-ai-edge/LiteRT) by Google, Apache License 2.0: runs the model in the Android app.

## License

notepadd's own code and its trained note model are under the [MIT License](LICENSE): use them, change them and share them, as long as the copyright notice stays with them. It does not cover the parts from other projects listed in Credits, which keep their own licenses.
