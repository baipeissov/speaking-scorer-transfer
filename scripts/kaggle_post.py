"""Calibrate + evaluate the Kaggle (HF/PEFT) predictions, same steps as the MLX run in overnight.sh.

    .venv/bin/python scripts/kaggle_post.py

Reads results/kaggle/pred_si_{dev,eval}.csv (+ _overall) written by predict.py on Kaggle.
Calibration is fitted on dev only and applied unchanged to eval. Everything lands in results/kaggle/.
"""
import subprocess
import sys

import pandas as pd

PY = sys.executable
R = "results/kaggle"

man = pd.read_csv("data/si_manifest.csv", dtype={"id": str})[["id", "test_id", "part"]]
for s in ("dev", "eval"):
    d = pd.read_csv(f"{R}/pred_si_{s}.csv", dtype={"id": str}).merge(man, on="id", how="left")
    assert d["test_id"].notna().all(), f"{s}: ids missing from manifest"
    d[["test_id", "part", "pred_si"]].rename(columns={"test_id": "submission", "pred_si": "pred"}) \
        .to_csv(f"{R}/calin_{s}.csv", index=False)

run = lambda *a: subprocess.run([PY, *a], check=True)
run("scripts/calibrate.py", "fit", "--preds", f"{R}/calin_dev.csv", "--manifest", "data/si_manifest.csv",
    "--split", "dev", "--out", f"{R}/calib.json")
run("scripts/calibrate.py", "apply", "--preds", f"{R}/calin_eval.csv", "--calib", f"{R}/calib.json",
    "--out", f"{R}/pred_si_eval_cal.csv")

# overall-level file for evaluate.py: calibrated overall prediction vs human overall
cal = pd.read_csv(f"{R}/pred_si_eval_cal.csv", dtype={"submission": str})
cal = cal[cal["part"] == "overall"][["submission", "pred_cal"]].rename(columns={"submission": "id", "pred_cal": "pred_si"})
raw = pd.read_csv(f"{R}/pred_si_eval_overall.csv", dtype={"id": str})[["id", "score", "scale"]]
raw.merge(cal, on="id")[["id", "score", "scale", "pred_si"]].to_csv(f"{R}/pred_si_eval_overall_cal.csv", index=False)

for name, f in (("si_eval_raw", "pred_si_eval_overall.csv"), ("si_eval_cal", "pred_si_eval_overall_cal.csv")):
    run("scripts/evaluate.py", "--pred", f"{R}/{f}", "--name", name, "--outdir", R)
