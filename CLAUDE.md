# notepadd

A free, self-owned app for learning piano and cello: reading sheet music, finger positions, chord names. No subscription, no proprietary service.

## Core idea
See the music you are playing. Whatever is played appears at once on the staff and as a name (F♯, F♯m), so reading is learned by observation while playing.

## Status
Prototyping the UI in HTML before choosing a stack or building the real app. Discuss functionality with Josh before going further.

## Rules
- No artifacts or hosted pages. HTML stays local and opens in the local browser.
- Prototypes are plain HTML/CSS/JS in `prototypes/`: no build step, no CDN, works offline.
- Commit each experiment and push it with `./push.sh`, which retries through network drops. Keep big files in commits of their own.
- Remote: https://github.com/frankamp/notepadd (the local folder is spelled `notepaad`).

## Run
`node serve.js` serves `prototypes/` with live reload. Open http://localhost:8123 in Chrome (Web MIDI is not in Safari; localhost lets the browser remember mic and MIDI permission).

## Layout
- `prototypes/music.js`: shared spelling, chord naming, staff drawing, input (mouse, computer keys, MIDI, mic) and sound
- `prototypes/mirror.html`: piano, what you are playing now
- `prototypes/trail.html`: notation that writes itself as you play
- `prototypes/cello.html`: fingerboard, fingers and positions, one string or two
- By microphone, Mirror and Trail use the note model for a piano (chords; `pianoEar` in `music.js`, a wrong quick guess comes back as a `retract` event) and `bow.js` for a cello, chosen by holding the microphone button. Read still hears one note at a time
- `prototypes/bow.js`: hears one or two bowed strings from their overtones (the note model is piano only). An octave across two strings is reported as its lower note
- `prototypes/read.html`: read a line, it waits for the right note
- `prototypes/collect.html`: guided recording of a real piano, saved to `ml/data/raw/`, to train the note model (`takes.js` hears and tags, `pitch.js` checks the key)
- Phone layout (narrower than 700 px or lower than 500): `phoneLayout` in `music.js` puts `.phone` on `<html>`, a bar with the microphone and the page's main buttons, and the rest in an Options sheet (`data-more`). No empty space: `M.page` wraps music onto lines that fill the screen. Dragging the staff (`M.dragStaff`) changes the key sideways and, on Mirror, the hand up and down. There is no sound switch: the phone's volume does that
- `prototypes/fonts/`: Bravura music font (SIL OFL)
- `prototypes/lab.html`: play generated piano into the note model in the browser (`synth.js` is the piano, played by `piano-worklet.js` for the speakers and by `model-worker.js` for the model, `tracker.js` must match `Tracker` in `ml/common.py`)
- `prototypes/models/`: `release.*` is the one shared model, `live.*` follows training and is git-ignored. Weights in `ml/weights/`, one version only. The browser rebuilds the fixed tables in `tables.js`, which must match `bank()` in `ml/model.py`. `prototypes/vendor/`: onnxruntime-web
- `android/`: the Android app, one Java activity showing the pages of `prototypes/` offline in a WebView (`M.APP` is true there; Teach it is left out because it needs `serve.js`). Build with `./gradlew assembleDebug` and Java 17. The microphone and the note model run natively there (`app/src/main/cpp/`, offered to the pages as `M.phone`), because the WebView's microphone is about 0.2 s late; without it the pages use the browser's. `src/main/assets/network.tflite` comes from `ml/export_litert.py`: make it again whenever the release model changes. `listen.h` must match `Tracker`. A debug build hears `files/test.f32` (48 kHz floats) instead of the microphone if that file exists
- `android-speed/`: a separate test app that times the model natively, not part of notepadd
- `serve.js`: static files, live reload, and `/api/takes` which saves recordings
- `ml/`: the note model, PCM in and notes out. Chord naming stays downstream. See `ml/README.md`

## Note model
- Speed first: a quick, mostly right answer that is corrected later beats a slower, more accurate one. It must run in real time and never reprocess history.
- Recordings of Josh's piano live in `ml/data/raw/` (git-ignored). Never delete or overwrite them.
- torch on Apple GPUs has returned silently wrong results here (matmul on an unfolded view, dilated depthwise convolution, half precision). `train.py` checks the GPU against the CPU at startup: keep that check.
- The Iowa piano and the test chords are for measuring only. Never train on them.
