#!/usr/bin/env python3
"""Paired bootstrap of Spearman differences on S&I eval, resampling TEST TAKERS (clusters) instead of responses.
  .venv/bin/python scripts/cluster_boot.py ref=results/kaggle/pred_si_eval.csv a=... b=...  -> results/own/cluster_boot.json"""
import sys, json, numpy as np, pandas as pd
from scipy.stats import spearmanr
args = dict(a.split("=", 1) for a in sys.argv[1:]); ref = args.pop("ref")
man = pd.read_csv("data/si_manifest.csv", dtype={"id": str}).set_index("id")["test_id"]
P = {"ref": pd.read_csv(ref, dtype={"id": str}).set_index("id")}
for k, v in args.items(): P[k] = pd.read_csv(v, dtype={"id": str}).set_index("id")
ids = sorted(set.intersection(*[set(d.index) for d in P.values()]))
y = P["ref"].loc[ids, "score"].to_numpy(); cl = man.loc[ids].to_numpy(); uc = np.unique(cl)
pos = {c: np.where(cl == c)[0] for c in uc}; rng = np.random.default_rng(0)
pr = {k: d.loc[ids, "pred_si"].to_numpy() for k, d in P.items()}
r = lambda p, i: spearmanr(y[i], p[i]).correlation
out = {"n": len(ids), "clusters": len(uc), "ref": r(pr["ref"], slice(None))}
D = {k: [] for k in args}
for _ in range(2000):
    idx = np.concatenate([pos[c] for c in rng.choice(uc, len(uc))])
    b = r(pr["ref"], idx)
    for k in args: D[k].append(r(pr[k], idx) - b)
for k in args:
    lo, hi = np.percentile(D[k], [2.5, 97.5]); d = r(pr[k], slice(None)) - out["ref"]
    out[k] = {"rho": out["ref"] + d, "diff": d, "ci95": [lo, hi], "claim": "better" if lo > 0 else "worse" if hi < 0 else "comparable"}
    print(k, out[k])
json.dump(out, open("results/own/cluster_boot.json", "w"), indent=1)
