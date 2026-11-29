#!/bin/bash
# ICNALE protocol, "Channel check on S&I": telephone-simulated S&I eval features. Clean features are untouched.
cd "$(dirname "$0")/.."; PY=.venv/bin/python; export SIM_TELEPHONE=1
$PY scripts/extract_wavlm.py --kind si --split eval --limit 1200 --model microsoft/wavlm-large --cap 60 --out data/audio_feats/large_cap60_tel
FLU_SUFFIX=_tel $PY scripts/fluency_features.py --kind si --split eval --feats data/audio_feats/large_cap60_tel
$PY src/pron/extract.py --list data/pron/si_eval_files.csv --out ~/sandi-pron/si_eval_gop_tel --log-every 500
echo CHANNEL_DONE $(date)
