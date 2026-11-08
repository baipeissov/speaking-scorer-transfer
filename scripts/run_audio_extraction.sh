#!/bin/bash
# Resumable chain: WavLM-base-plus statistics, 60 s cap per response, part-stratified seeded prefixes. S&I audio stays local.
cd "$(dirname "$0")/.."
X=".venv/bin/python scripts/extract_wavlm.py --kind si --model microsoft/wavlm-base-plus --cap 60 --out data/audio_feats/base-plus_cap60"
$X --split dev --limit 876
$X --split train --limit 3000
$X --split eval --limit 1200
$X --split dev --limit 1752
$X --split train --limit 6000
$X --split train --limit 9000
