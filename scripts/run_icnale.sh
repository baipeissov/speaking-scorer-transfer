#!/bin/bash
# ICNALE overnight features (PROTOCOL_icnale_frozen.md). WavLM-large, then ASR (sequential: in parallel they starve each other); then fluency + GOP.
cd "$(dirname "$0")/.."; PY=.venv/bin/python
# restart every 300 files: MPS memory grows over a long run and fills swap (2026-12-01 overnight stall)
for L in $(seq 300 300 4200) 4400; do $PY scripts/extract_wavlm.py --kind icnale --model microsoft/wavlm-large --cap 60 --out data/audio_feats/large_cap60 --limit $L; done
echo WAVLM_DONE $(date)
$PY scripts/asr.py --chen ~/icnale/asr_manifest.csv --model mlx-community/whisper-small-mlx --out ~/icnale/asr_icnale_small.csv > logs/icnale_asr.log 2>&1
echo ASR_DONE $(date)
$PY scripts/fluency_features.py --kind icnale --feats data/audio_feats/large_cap60
$PY scripts/icnale_items.py items
$PY src/pron/extract.py --list ~/icnale/gop_items.csv --out ~/sandi-pron/icnale_gop --log-every 500
echo ICNALE_DONE $(date)
