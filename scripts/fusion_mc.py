#!/usr/bin/env python3
"""Multi-corpus fusion: the pre-declared 'all' stack plus the four speechocean762 head scores, fitted on S&I dev only.
  .venv/bin/python scripts/fusion_mc.py [--predict chen]      # Chen refused until PROTOCOL_multicorpus_frozen.md is committed
Variants: all (reference, as fusion.py), so762 (4 head scores only), all+so762 (headline). Output: results/audio/pred_fusionmc_<v>_<set>.csv
"""
import argparse, os, subprocess, sys
import pandas as pd
from scipy.stats import spearmanr
sys.path.insert(0, os.path.dirname(__file__))
from fusion import FLUENCY_COLS, fit_stack, frame

T = ["accuracy", "fluency", "prosodic", "total"]
SO = [f"so_{t}" for t in T]
V = {"all": ["text", "audio", *FLUENCY_COLS], "so762": SO, "all+so762": ["text", "audio", *FLUENCY_COLS, *SO]}


def full(text, audio, flu, name):
    f = frame(text, audio, flu)
    for t in T:
        f = f.merge(pd.read_csv(f"results/audio/pred_so762_{t}_{name}.csv", dtype={"id": str})[["id", "pred_si"]].rename(columns={"pred_si": f"so_{t}"}), on="id")
    return f


def main(a):
    d = "results/audio"
    dev = full("results/kaggle/pred_si_dev.csv", f"{d}/pred_audio_final_dev.csv", "data/fluency_dev.csv", "si_dev")
    sets = {"eval": full("results/kaggle/pred_si_eval.csv", f"{d}/pred_audio_final_eval.csv", "data/fluency_eval.csv", "si_eval")}
    if a.predict == "chen":
        if subprocess.run(["git", "ls-files", "--error-unmatch", "PROTOCOL_multicorpus_frozen.md"], capture_output=True).returncode != 0:
            sys.exit("refusing Chen: PROTOCOL_multicorpus_frozen.md is not committed")
        sets["chen"] = full("results/kaggle/pred_chen.csv", f"{d}/pred_audio_final_chen.csv", "data/fluency_chen.csv", "chen")
    print("dev rows:", len(dev))
    for name, te in sets.items():
        print("==", name)
        for v, cols in V.items():
            m = fit_stack(dev[cols].to_numpy(), dev["score"].to_numpy()); p = m.predict(te[cols].to_numpy())
            pd.DataFrame({"id": te["id"], "score": te["score"], "scale": te["scale"], "pred_si": p}).to_csv(f"{d}/pred_fusionmc_{v}_{name}.csv", index=False)
            print(f"  {v:10s} n={len(te)} Spearman {spearmanr(te['score'], p).correlation:.3f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--predict", choices=["chen"]); main(ap.parse_args())
