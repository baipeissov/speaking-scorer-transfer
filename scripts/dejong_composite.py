#!/usr/bin/env python3
"""Unfitted De Jong-style fluency composite (after Uehara 2026, arXiv 2608.26137, sec 4.2), computed from data/fluency_<name>.csv.

Four features with signs fixed from the SLA literature, never fit to any label: pause ratio (-), mean length of run (+),
speech rate incl. pauses (+), long-pause rate (-). (The paper's 5th feature, ASR word confidence, is not available here.)
Each feature is z-scored with the S&I DEV mean/std (label-free; the paper uses in-sample stats, also reported via --insample),
multiplied by its sign and averaged. Output: results/audio/pred_dejong_<name>.csv (columns id,score,scale,pred_si; pred_si is a
unit-free composite, use Spearman only). No model, no training. Chen is refused until PROTOCOL_audio_frozen.md is committed.
"""
import argparse, subprocess, sys
import numpy as np, pandas as pd

SIGNS = {"pause_ratio": -1, "mean_run": +1, "speech_rate": +1, "long_pause_rate": -1}


def feats(df):
    f = pd.DataFrame({"id": df["id"]})
    f["pause_ratio"] = 1 - df["speech_ratio"]
    f["mean_run"] = df["n_words"] / (df["n_pauses"] + 1)
    f["speech_rate"] = df["speech_rate"]
    f["long_pause_rate"] = df["long_pause_ratio"] * df["pauses_per_s"]
    return f


def composite(f, ref):
    mu, sd = ref[list(SIGNS)].mean(), ref[list(SIGNS)].std().replace(0, 1)
    return sum(s * (f[c] - mu[c]) / sd[c] for c, s in SIGNS.items()) / len(SIGNS)


def main(a):
    if a.name == "chen" and subprocess.run(["git", "ls-files", "--error-unmatch", "PROTOCOL_audio_frozen.md"], capture_output=True).returncode != 0:
        sys.exit("refusing Chen: protocol not committed")
    ref = feats(pd.read_csv("data/fluency_dev.csv", dtype={"id": str}))
    df = pd.read_csv(f"data/fluency_{a.name}.csv", dtype={"id": str})
    f = feats(df)
    p = composite(f, f if a.insample else ref)
    lab = {"chen": "results/kaggle/pred_chen.csv"}.get(a.name, f"results/kaggle/pred_si_{a.name}.csv")
    y = pd.read_csv(lab, dtype={"id": str})[["id", "score", "scale"]]
    out = y.merge(pd.DataFrame({"id": df["id"], "pred_si": p}), on="id")
    out.to_csv(f"results/audio/pred_dejong_{a.name}{'_insample' if a.insample else ''}.csv", index=False)
    print(a.name, len(out))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--name", required=True); ap.add_argument("--insample", action="store_true")
    main(ap.parse_args())
