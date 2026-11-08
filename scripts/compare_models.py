#!/usr/bin/env python3
"""Compare prediction files on their common ids: Spearman (+95% bootstrap CI), partial rho given response length, and the paired
bootstrap difference vs a reference model with the claim rule ("better" only if the CI of the difference excludes 0).

  .venv/bin/python scripts/compare_models.py --ref qwen --asr data/asr_si_parts.csv --name si_eval \
      qwen=results/kaggle/pred_si_eval.csv audio=results/audio/pred_audio_bp60_eval.csv bert=results/bert/pred_bert_si_eval.csv
"""
import argparse, json, os
import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr


def rho(a, b):
    return float(spearmanr(a, b).correlation)


def paired_bootstrap(y, p1, p2, n=2000, seed=0):
    y, p1, p2 = (np.asarray(v, float) for v in (y, p1, p2))
    rng = np.random.default_rng(seed)
    d = []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        if len(np.unique(y[i])) > 1:
            d.append(rho(y[i], p1[i]) - rho(y[i], p2[i]))
    return {"diff": rho(y, p1) - rho(y, p2), "ci95": [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))]}


def claim(ci):
    return "better" if ci[0] > 0 else "worse" if ci[1] < 0 else "comparable"


def partial_rho(x, y, z):
    rx, ry, rz = (rankdata(v) for v in (x, y, z))
    res = lambda r: r - np.polyval(np.polyfit(rz, r, 1), rz)
    return float(np.corrcoef(res(rx), res(ry))[0, 1])


def align(files):
    df = None
    for name, path in files.items():
        d = pd.read_csv(path, dtype={"id": str})[["id", "score", "pred_si"]].rename(columns={"pred_si": f"pred_{name}"})
        df = d if df is None else df.merge(d.drop(columns="score"), on="id")
    return df


def main(a):
    files = dict(x.split("=", 1) for x in a.preds)
    df = align(files)
    y = df["score"].to_numpy(float)
    words = None
    if a.asr:
        asr = pd.read_csv(a.asr, usecols=["id", "transcript_asr"], dtype={"id": str}).set_index("id")["transcript_asr"].fillna("")
        words = np.array([len(str(asr[i]).split()) for i in df["id"]], float)
    rng = np.random.default_rng(0)
    res = {"n": len(df), "models": {}}
    for name in files:
        p = df[f"pred_{name}"].to_numpy(float)
        v = []
        for _ in range(2000):
            i = rng.integers(0, len(y), len(y))
            if len(np.unique(y[i])) > 1:
                v.append(rho(y[i], p[i]))
        m = {"spearman": rho(y, p), "ci95": [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]}
        if words is not None:
            m["rho_pred_words"] = rho(p, words); m["partial_rho_given_words"] = partial_rho(p, y, words)
        if name != a.ref:
            pb = paired_bootstrap(y, p, df[f"pred_{a.ref}"].to_numpy(float))
            m.update(diff_vs_ref=pb["diff"], diff_ci95=pb["ci95"], claim_vs_ref=claim(pb["ci95"]))
        res["models"][name] = m
    os.makedirs("results/audio", exist_ok=True)
    json.dump(res, open(f"results/audio/compare_{a.name}.json", "w"), indent=2)
    print(f"== {a.name}  n={len(df)} (common ids), reference = {a.ref}")
    for name, m in res["models"].items():
        extra = f"  vs {a.ref}: {m['diff_vs_ref']:+.3f} [{m['diff_ci95'][0]:+.3f}, {m['diff_ci95'][1]:+.3f}] {m['claim_vs_ref']}" if "diff_vs_ref" in m else ""
        pr = f"  partial {m['partial_rho_given_words']:.2f}" if "partial_rho_given_words" in m else ""
        print(f"  {name:22s} {m['spearman']:.3f} [{m['ci95'][0]:.3f}, {m['ci95'][1]:.3f}]{pr}{extra}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", required=True); ap.add_argument("--name", required=True); ap.add_argument("--asr")
    ap.add_argument("preds", nargs="+", help="name=path/to/pred.csv")
    main(ap.parse_args())
