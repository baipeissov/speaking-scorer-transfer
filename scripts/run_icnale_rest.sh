#!/bin/bash
# ICNALE after WavLM: ASR (mlx, watchdog restarts it if the output stops growing for 10 min), then fluency, GOP.
cd "$(dirname "$0")/.."; PY=.venv/bin/python; OUT=~/icnale/asr_icnale_small.csv
asr() { $PY scripts/asr.py --chen ~/icnale/asr_manifest.csv --model mlx-community/whisper-small-mlx --out $OUT >> logs/icnale_asr2.log 2>&1; }
while [ $(($(grep -c . $OUT) - 1)) -lt 4400 ]; do
  pgrep -f "scripts/asr.py --chen" >/dev/null || { asr & }
  last=$(stat -f %m $OUT); sleep 60
  if [ $(( $(date +%s) - $(stat -f %m $OUT) )) -gt 600 ]; then pkill -f "scripts/asr.py --chen"; echo "ASR_WATCHDOG_RESTART $(date)"; sleep 5; fi
done
wait; echo ASR_DONE $(date)
$PY scripts/fluency_features.py --kind icnale --feats data/audio_feats/large_cap60
$PY scripts/icnale_items.py items
$PY src/pron/extract.py --list ~/icnale/gop_items.csv --out ~/sandi-pron/icnale_gop --log-every 500
echo ICNALE_DONE $(date)
