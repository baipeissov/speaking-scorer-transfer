#!/bin/bash
# ICNALE overnight features (PROTOCOL_icnale_frozen.md). ASR (CPU) runs in parallel with WavLM-large (MPS); then fluency + GOP.
cd "$(dirname "$0")/.."; PY=.venv/bin/python
$PY scripts/asr_chen_small.py --manifest ~/icnale/asr_manifest.csv --out ~/icnale/asr_icnale_small.csv > logs/icnale_asr.log 2>&1 &
ASR=$!
$PY scripts/extract_wavlm.py --kind icnale --model microsoft/wavlm-large --cap 60 --out data/audio_feats/large_cap60
echo WAVLM_DONE $(date)
wait $ASR; echo ASR_DONE $(date)
$PY scripts/fluency_features.py --kind icnale --feats data/audio_feats/large_cap60
$PY scripts/icnale_items.py items
$PY src/pron/extract.py --list ~/icnale/gop_items.csv --out ~/sandi-pron/icnale_gop --log-every 500
echo ICNALE_DONE $(date)
