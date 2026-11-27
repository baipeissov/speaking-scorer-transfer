#!/bin/bash
# WavLM-large extraction + head training (PROTOCOL_wavlm_large_frozen.md). Resumable. Scoring is done separately, once.
cd "$(dirname "$0")/.."; PY=.venv/bin/python
X="$PY scripts/extract_wavlm.py --model microsoft/wavlm-large --cap 60 --out data/audio_feats/large_cap60"
$X --kind si --split dev --limit 876
$X --kind si --split eval --limit 1200
$X --kind si --split train --limit 3000
$X --kind chen
$X --kind oe
$PY scripts/train_audio_head.py --feats data/audio_feats/large_cap60 --name large60 --predict chen
echo LARGE_DONE $(date)
