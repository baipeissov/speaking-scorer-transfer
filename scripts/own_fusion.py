#!/usr/bin/env python3
"""Stack own model (SIMM) with the Qwen text score: ridge fitted on S&I dev only, applied to eval (and Chen after the protocol commit).
  .venv/bin/python scripts/own_fusion.py --own v2 [--predict chen --chen-file results/own/pred_v2_chen.csv]
Outputs results/own/pred_stack_<own>_<split>.csv"""
import argparse, subprocess, sys
import numpy as np, pandas as pd
from scipy.stats import spearmanr
from sklearn.linear_model import RidgeCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def frame(q, o):
    q = pd.read_csv(q, dtype={"id": str})[["id", "score", "scale", "pred_si"]].rename(columns={"pred_si": "qwen"})
    o = pd.read_csv(o, dtype={"id": str})[["id", "pred_si"]].rename(columns={"pred_si": "own"})
    return q.merge(o, on="id")


def main(a):
    dev = frame("results/kaggle/pred_si_dev.csv", f"results/own/pred_{a.own}_dev.csv")
    sets = {"eval": frame("results/kaggle/pred_si_eval.csv", f"results/own/pred_{a.own}_eval.csv")}
    if a.predict:
        if subprocess.run(["git", "ls-files", "--error-unmatch", "PROTOCOL_own_frozen.md"], capture_output=True).returncode != 0:
            sys.exit("refusing to score Chen: PROTOCOL_own_frozen.md is not committed")
        sets["chen"] = frame(a.chen_qwen, a.chen_file)
    for cols in (["own"], ["qwen", "own"]):
        m = make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-2, 3, 20), cv=5)).fit(dev[cols].to_numpy(), dev["score"])
        print("coef", cols, m[-1].coef_.round(3), "dev n", len(dev))
        for nm, te in sets.items():
            p = m.predict(te[cols].to_numpy()); tag = "+".join(cols)
            pd.DataFrame({"id": te["id"], "score": te["score"], "scale": te["scale"], "pred_si": p}).to_csv(f"results/own/pred_stack_{a.own}_{tag}_{nm}.csv", index=False)
            print(f"  {tag:10s} {nm}: n={len(te)} Spearman {spearmanr(te['score'], p).correlation:.3f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--own", required=True); ap.add_argument("--predict", action="store_true")
    ap.add_argument("--chen-file"); ap.add_argument("--chen-qwen", default="results/kaggle/pred_chen.csv")
    main(ap.parse_args())
