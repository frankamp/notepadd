#!/usr/bin/env bash
# Fetches the piano samples and builds the packs that train.py uses. Safe to run again: it skips what is there.
# About 800 MB to download. The Iowa server is slow, so allow 10 to 20 minutes.
set -euo pipefail
cd "$(dirname "$0")"
command -v uv >/dev/null || { echo "Install uv first: https://docs.astral.sh/uv/"; exit 1; }
mkdir -p data/raw/salamander data/raw/iowa

# Salamander Grand Piano, a Yamaha C5. Alexander Holm, CC BY 3.0. For training.
if [ -z "$(find data/raw/salamander -name '*.flac' -print -quit)" ]; then
  echo "Salamander Grand Piano (about 700 MB)..."
  curl -fL --retry 3 -o data/raw/salamander.tar.gz.part https://codeload.github.com/sfzinstruments/SalamanderGrandPiano/tar.gz/refs/heads/master
  mv data/raw/salamander.tar.gz.part data/raw/salamander.tar.gz
  tar -xzf data/raw/salamander.tar.gz -C data/raw/salamander
fi

# University of Iowa piano, free for any use. Never trained on: it is how we measure.
# Every third key, and only the first seconds of each (the files are uncompressed, so a part is playable).
echo "University of Iowa piano (about 70 MB)..."
for n in B0 D1 F1 Ab1 B1 D2 F2 Ab2 B2 D3 F3 Ab3 B3 D4 F4 Ab4 B4 D5 F5 Ab5 B5 D6 F6 Ab6 B6 D7 F7 Ab7 B7 C8; do
  f="Piano.mf.$n.aiff"
  [ -s "data/raw/iowa/$f" ] || echo "$f"
done | xargs -P 4 -I{} sh -c 'curl -fsS --retry 3 -m 900 -r 0-2600000 -o "data/raw/iowa/{}.part" "https://theremin.music.uiowa.edu/sound%20files/MIS/Piano_Other/piano/{}" && mv "data/raw/iowa/{}.part" "data/raw/iowa/{}" && echo "  {}"'

for pack in salamander iowa; do
  [ -f "data/packs/$pack/index.npz" ] || uv run prepare.py "$pack"
done
echo "Ready. Next: uv run train.py --name base"
