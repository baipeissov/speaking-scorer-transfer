#!/usr/bin/env python3
"""Late fusion: ridge stack of [Qwen text score, audio-head score, fluency features], fitted on S&I DEV only.

  .venv/bin/python scripts/fusion.py --audio-name bp60 --feats-name base-plus_cap60
  .venv/bin/python scripts/fusion.py --audio-name bp60 --feats-name base-plus_cap60 --predict chen   # after the protocol commit

Variants: text, audio, fluency, text+audio, text+fluency, audio+fluency, all. The stack (standardise + RidgeCV, 5-fold on dev)
is fitted on the dev responses that have all inputs and applied unchanged to eval (and later Chen). Output rows keep the project
format (id,score,scale,pred_si) in results/audio/pred_fusion_<variant>_<split>.csv.
"""
import argparse, os, subprocess, sys
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.linear_model import RidgeCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

# intensive features only (no duration / word-count terms, so length is not smuggled in)
FLUENCY_COLS = ["speech_ratio", "pauses_per_s", "mean_pause", "long_pause_ratio", "speech_rate", "articulation_rate", "filler_rate", "repeat_ratio"]
VARIANTS = ["text", "audio", "fluency", "text+audio", "text+fluency", "audio+fluency", "all"]


def variant_cols(v):
    if v == "all":
        return ["text", "audio", *FLUENCY_COLS]
    out = []
    for part in v.split("+"):
        out += FLUENCY_COLS if part == "fluency" else [part]
    return out


def fit_stack(X, y):
    return make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-2, 3, 20), cv=5)).fit(X, y)


def frame(text_csv, audio_csv, flu_csv):
    t = pd.read_csv(text_csv, dtype={"id": str})[["id", "score", "scale", "pred_si"]].rename(columns={"pred_si": "text"})
    a = pd.read_csv(audio_csv, dtype={"id": str})[["id", "pred_si"]].rename(columns={"pred_si": "audio"})
    f = pd.read_csv(flu_csv, dtype={"id": str})[["id", *FLUENCY_COLS]]
    return t.merge(a, on="id").merge(f, on="id").dropna()


def main(a):
    d = f"results/audio"
    dev = frame("results/kaggle/pred_si_dev.csv", f"{d}/pred_audio_{a.audio_name}_dev.csv", f"data/fluency_dev.csv")
    sets = {}
    if os.path.exists("data/fluency_eval.csv") and not a.skip_eval:
        sets["eval"] = frame("results/kaggle/pred_si_eval.csv", f"{d}/pred_audio_{a.audio_name}_eval.csv", "data/fluency_eval.csv")
    if a.predict == "chen":
        if subprocess.run(["git", "ls-files", "--error-unmatch", "PROTOCOL_audio_frozen.md"], capture_output=True).returncode != 0:
            sys.exit("refusing to score Chen: PROTOCOL_audio_frozen.md is not committed")
        sets["chen"] = frame("results/kaggle/pred_chen.csv", f"{d}/pred_audio_{a.audio_name}_chen.csv", "data/fluency_chen.csv")
    print(f"dev rows with all inputs: {len(dev)}")
    for name, te in sets.items():
        rows = []
        for v in VARIANTS:
            cols = variant_cols(v)
            m = fit_stack(dev[cols].to_numpy(), dev["score"].to_numpy())
            p = m.predict(te[cols].to_numpy())
            pd.DataFrame({"id": te["id"], "score": te["score"], "scale": te["scale"], "pred_si": p}).to_csv(f"{d}/pred_fusion_{v}_{name}.csv", index=False)
            rows.append((v, len(te), spearmanr(te["score"], p).correlation))
        print(f"== {name}"); [print(f"  {v:15s} n={n:5d} Spearman {r:.3f}") for v, n, r in rows]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--audio-name", required=True); ap.add_argument("--feats-name", default="")
    ap.add_argument("--predict", choices=["chen"]); ap.add_argument("--skip-eval", action="store_true")
    main(ap.parse_args())
