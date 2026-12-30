# notepadd

A free, self-owned app for learning piano and cello: reading sheet music, finger positions, chord names. No subscription, no proprietary service.

## Core idea
See the music you are playing. Whatever is played appears at once on the staff and as a name (F♯, F♯m), so reading is learned by observation while playing.

## Status
Prototyping the UI in HTML before choosing a stack or building the real app. Discuss functionality with Josh before going further.

## Rules
- No artifacts or hosted pages. HTML stays local and opens in the local browser.
- Prototypes are plain HTML/CSS/JS in `prototypes/`: no build step, no CDN, works offline.
- Remote: https://github.com/frankamp/notepadd (the local folder is spelled `notepaad`).

## Run
`node serve.js` serves `prototypes/` with live reload. Open http://localhost:8123 in Chrome (Web MIDI is not in Safari; localhost lets the browser remember mic and MIDI permission).

## Layout
- `prototypes/music.js`: shared spelling, chord naming, staff drawing, input (mouse, computer keys, MIDI, mic) and sound
- `prototypes/mirror.html`: piano, what you are playing now
- `prototypes/trail.html`: notation that writes itself as you play
- `prototypes/cello.html`: fingerboard, fingers and positions
- `prototypes/read.html`: read a line, it waits for the right note
- `prototypes/fonts/`: Bravura music font (SIL OFL)
