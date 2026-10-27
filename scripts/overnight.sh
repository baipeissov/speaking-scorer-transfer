#!/bin/bash
# Overnight S&I run: wait for model -> smoke test -> benchmark -> train -> pick best dev checkpoint
# -> score S&I dev + eval -> fit calibration on dev, apply to eval. Chen is NOT touched.
# Usage: caffeinate -i nohup scripts/overnight.sh > logs/overnight.out 2>&1 &
cd "$(dirname "$0")/.." || exit 1
PY=.venv/bin/python
LOG=logs/status.log
RUN=runs/mlx_qwen3b
say() { echo "$(date '+%F %H:%M') $*" | tee -a $LOG; }
fail() { say "FAILED: $*"; exit 1; }

say "overnight started; waiting for model weights"
until $PY -c "from huggingface_hub import snapshot_download as s; s('mlx-community/Qwen2.5-3B-Instruct-4bit')" >/dev/null 2>&1; do sleep 60; done
say "model ready"

$PY scripts/predict_mlx.py --manifest data/si_manifest.csv --asr data/asr_si_parts.csv --split dev \
    --limit 5 --out results/smoke.csv > logs/smoke.out 2>&1 || { tail -5 logs/smoke.out >> $LOG; fail "scoring smoke test (see logs/smoke.out)"; }
say "scoring smoke test ok (base model, 5 dev responses)"

# benchmark: 20 iters, batch 4
$PY -m mlx_lm lora --model mlx-community/Qwen2.5-3B-Instruct-4bit --train --data data/mlx -c configs_lora.yaml \
    --batch-size 4 --iters 20 --steps-per-report 5 --steps-per-eval 100000 --val-batches 1 \
    --max-seq-length 1024 --grad-checkpoint --mask-prompt --adapter-path runs/bench > logs/bench.out 2>&1 \
    || { tail -5 logs/bench.out >> $LOG; fail "training benchmark (see logs/bench.out)"; }
TPS=$(grep -o "Tokens/sec [0-9.]*" logs/bench.out | tail -1 | awk '{print $2}')
say "benchmark: ${TPS} tokens/s"

if awk "BEGIN{exit !($TPS >= 350)}"; then
    N=0; ITERS=2965; PLAN="full train, 1 epoch"
else
    N=5000; ITERS=2500; PLAN="5k subset, 2 epochs"
fi
$PY scripts/mlx_prepare.py --n-train $N >> $LOG
cat configs_lora.yaml > logs/lora_run.yaml
cat >> logs/lora_run.yaml <<EOF
lr_schedule:
  name: cosine_decay
  warmup: 100
  arguments: [2.0e-5, $ITERS]
EOF
say "training: $PLAN, $ITERS iters (checkpoint + dev loss every 500)"
rm -rf $RUN
$PY -m mlx_lm lora --model mlx-community/Qwen2.5-3B-Instruct-4bit --train --data data/mlx -c logs/lora_run.yaml \
    --batch-size 4 --iters $ITERS --steps-per-report 50 --steps-per-eval 500 --val-batches 75 --save-every 500 \
    --max-seq-length 1024 --grad-checkpoint --mask-prompt --adapter-path $RUN > logs/train.out 2>&1 \
    || { tail -5 logs/train.out >> $LOG; fail "training crashed (checkpoints in $RUN; see logs/train.out)"; }
say "training done: $(grep 'Val loss' logs/train.out | tail -1)"

# best checkpoint by dev loss
BEST=$($PY - <<'PYE'
import re, glob, os
v = {int(m.group(1)): float(m.group(2)) for m in re.finditer(r"Iter (\d+): Val loss ([0-9.]+)", open("logs/train.out").read())}
v = {k: x for k, x in v.items() if os.path.exists(f"runs/mlx_qwen3b/{k:07d}_adapters.safetensors") or os.path.exists("runs/mlx_qwen3b/adapters.safetensors")}
b = min(v, key=v.get); print(b, v[b])
PYE
)
IT=$(echo $BEST | cut -d' ' -f1)
mkdir -p runs/mlx_best && cp $RUN/adapter_config.json runs/mlx_best/
if [ -f $RUN/$(printf '%07d' $IT)_adapters.safetensors ]; then cp $RUN/$(printf '%07d' $IT)_adapters.safetensors runs/mlx_best/adapters.safetensors; else cp $RUN/adapters.safetensors runs/mlx_best/; fi
say "best dev checkpoint: iter/val-loss $BEST"

for S in dev eval; do
  $PY scripts/predict_mlx.py --manifest data/si_manifest.csv --asr data/asr_si_parts.csv --split $S \
      --adapter runs/mlx_best --out results/pred_si_$S.csv --overall > logs/predict_$S.out 2>&1 \
      || { tail -5 logs/predict_$S.out >> $LOG; fail "scoring $S"; }
  say "scored S&I $S"
done
$PY - <<'PYE'
import pandas as pd
for s in ("dev", "eval"):
    d = pd.read_csv(f"results/pred_si_{s}.csv", dtype={"test_id": str})
    d[["test_id", "part", "pred_si"]].rename(columns={"test_id": "submission", "pred_si": "pred"}).to_csv(f"results/calin_{s}.csv", index=False)
PYE
$PY scripts/calibrate.py fit --preds results/calin_dev.csv --manifest data/si_manifest.csv --split dev --out results/calib.json >> $LOG
$PY scripts/calibrate.py apply --preds results/calin_eval.csv --calib results/calib.json --out results/pred_si_eval_cal.csv >> $LOG
say "ALL DONE (S&I dev/eval scored, calibration fitted on dev only, Chen untouched)"
