#!/bin/bash
# Scale-up experiment (separate dir; the frozen 3000-response set in base-plus_cap60 is untouched). Resumable.
cd "$(dirname "$0")/.."
X=".venv/bin/python scripts/extract_wavlm.py --kind si --model microsoft/wavlm-base-plus --cap 60 --out data/audio_feats/bp60_big"
$X --split train --limit 6000
$X --split train --limit 9000
$X --split train --limit 12218
