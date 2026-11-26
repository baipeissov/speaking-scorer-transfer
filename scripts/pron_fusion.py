#!/usr/bin/env python3
"""Pronunciation tower on S&I (PROTOCOL_pronunciation_frozen.md, sec. 3-6; H1).

1. File-level GOP (~/sandi-pron/si_deveval_gop) -> response level (submission-part), weighted by n_phones.
2. Fixed speechocean762 heads (~/sandi-pron/heads.pkl) -> 4 outputs P = accuracy, fluency, prosodic, total.
3. Standardise + RidgeCV stack fitted on S&I dev only, applied once to S&I eval, for the sec. 5 configs.
4. H1 claim: headline (T+W+F+P) vs reference (T+W+F), paired test-taker cluster bootstrap of the Spearman difference.
Writes data/pron/pron_si_{dev,eval}.csv (local only), results/pron/si_fusion.json.

    .venv/bin/python scripts/pron_fusion.py
"""
import json
import os
import pickle
import sys

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

sys.path.insert(0, os.path.dirname(__file__))
from fusion import FLUENCY_COLS, fit_stack, frame  # noqa: E402

GOP = os.path.expanduser("~/sandi-pron/si_deveval_gop")
HEADS = os.path.expanduser("~/sandi-pron/heads.pkl")
P_COLS = ["P_accuracy", "P_fluency", "P_prosodic", "P_total"]
CONFIGS = {
    "reference T+W+F": ["text", "audio", *FLUENCY_COLS],
    "headline T+W+F+P": ["text", "audio", *FLUENCY_COLS, *P_COLS],
    "leave out T: W+F+P": ["audio", *FLUENCY_COLS, *P_COLS],
    "leave out W: T+F+P": ["text", *FLUENCY_COLS, *P_COLS],
    "leave out F: T+W+P": ["text", "audio", *P_COLS],
    "P alone": P_COLS,
}
N_BOOT = 2000


def response_pron():
    X = np.load(f"{GOP}/features.npy")
    names = json.load(open(f"{GOP}/feature_names.json"))
    f = pd.DataFrame(X, columns=names)
    f["file_id"] = [l.strip() for l in open(f"{GOP}/ids.txt")]
    m = pd.read_csv("data/pron/si_deveval_map.csv", dtype=str)
    f = f.merge(m, on="file_id")
    f["id"] = f["submission"] + "-" + f["part"]
    h = pickle.load(open(HEADS, "rb"))
    cols = h["features"]
    f = f[f["n_phones"] > 0].dropna(subset=cols)

    def wmean(g):
        w = g["n_phones"].to_numpy(float)
        return pd.Series(np.average(g[cols].to_numpy(float), axis=0, weights=w), index=cols)

    r = f.groupby(["id", "split"]).apply(wmean, include_groups=False).reset_index()
    for t, (kind, models) in h["heads"].items():
        r[f"P_{t}"] = np.mean([mm.predict(r[cols]) for mm in models], 0)
    return r[["id", "split", *P_COLS]]


def cluster_boot_diff(te, p_new, p_ref, seed=0):
    rng = np.random.default_rng(seed)
    sub = te["id"].str.rsplit("-", n=1).str[0].to_numpy()
    groups = {s: np.flatnonzero(sub == s) for s in np.unique(sub)}
    keys = list(groups)
    y = te["score"].to_numpy()
    d = []
    for _ in range(N_BOOT):
        i = np.concatenate([groups[k] for k in rng.choice(keys, len(keys))])
        d.append(spearmanr(y[i], p_new[i]).correlation - spearmanr(y[i], p_ref[i]).correlation)
    return [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))]


def main():
    pr = response_pron()
    os.makedirs("data/pron", exist_ok=True)
    for s in ["dev", "eval"]:
        pr[pr.split == s].drop(columns="split").to_csv(f"data/pron/pron_si_{s}.csv", index=False)
    a = "results/audio/pred_audio_final_{}.csv"
    dev = frame("results/kaggle/pred_si_dev.csv", a.format("dev"), "data/fluency_dev.csv")
    ev = frame("results/kaggle/pred_si_eval.csv", a.format("eval"), "data/fluency_eval.csv")
    dev = dev.merge(pr.drop(columns="split"), on="id")
    ev = ev.merge(pr.drop(columns="split"), on="id")
    print(f"responses with all inputs: dev {len(dev)}, eval {len(ev)}")
    out, preds = {"n_dev": len(dev), "n_eval": len(ev), "configs": {}}, {}
    for name, cols in CONFIGS.items():
        p = fit_stack(dev[cols].to_numpy(), dev["score"].to_numpy()).predict(ev[cols].to_numpy())
        preds[name] = p
        rho = spearmanr(ev["score"], p).correlation
        rmse = float(np.sqrt(np.mean((p - ev["score"]) ** 2)))
        out["configs"][name] = {"spearman": float(rho), "rmse": rmse}
        print(f"  {name:22s} Spearman {rho:.3f}  RMSE {rmse:.3f}")
    ci = cluster_boot_diff(ev, preds["headline T+W+F+P"], preds["reference T+W+F"])
    diff = out["configs"]["headline T+W+F+P"]["spearman"] - out["configs"]["reference T+W+F"]["spearman"]
    verdict = "better" if ci[0] > 0 else "worse" if ci[1] < 0 else "comparable"
    out["H1"] = {"diff": diff, "ci95_testtaker": ci, "verdict": verdict}
    print(f"H1 headline - reference: {diff:+.3f} [{ci[0]:+.3f}, {ci[1]:+.3f}] -> {verdict}")
    os.makedirs("results/pron", exist_ok=True)
    json.dump(out, open("results/pron/si_fusion.json", "w"), indent=1)


if __name__ == "__main__":
    main()
