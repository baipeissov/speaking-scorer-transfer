#!/bin/bash
# Overnight chain (pronunciation protocol): wait for OpenEnded ASR, then OpenEnded GOP + WavLM + fluency, then Chen GOP.
# Features only; no scoring. Usage: bash scripts/run_overnight_pron.sh <asr_pid>
cd "$(dirname "$0")/.."
PY=.venv/bin/python
while kill -0 "$1" 2>/dev/null; do sleep 60; done
$PY - <<'PYEOF'
import os, pandas as pd
m = pd.read_csv("data/pron/oe_manifest.csv", dtype=str)
a = pd.read_csv(os.path.expanduser("~/openended/asr_oe_small.csv"), dtype=str)
d = m.merge(a[["id", "transcript_asr"]], on="id").rename(columns={"audio_path": "audio", "transcript_asr": "transcript"})
d["transcript"] = d["transcript"].fillna("")
d.to_csv("data/pron/oe_items.csv", index=False)
print("oe items", len(d))
PYEOF
$PY src/pron/extract.py --list data/pron/oe_items.csv --out ~/sandi-pron/oe_gop --log-every 100
$PY scripts/extract_wavlm.py --kind oe --model microsoft/wavlm-base-plus --cap 60 --out data/audio_feats/base-plus_cap60
$PY scripts/fluency_features.py --kind oe
$PY src/pron/extract.py --list data/pron/chen_items.csv --out ~/sandi-pron/chen_gop --log-every 5
echo OVERNIGHT_DONE
