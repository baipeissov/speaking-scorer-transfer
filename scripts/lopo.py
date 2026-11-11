#!/usr/bin/env python3
"""Leave-one-part-out transfer inside S&I (no Chen): train on three parts, test on the held-out part of S&I eval.
Models: SIMM MLP (audio+flu), MLP flu-only, ridge on intensive fluency, ridge on audio stats (layer-mean). Early stopping on dev of the SEEN parts.
  .venv/bin/python scripts/lopo.py   -> results/own/lopo.csv"""
import os, sys, numpy as np, pandas as pd
from scipy.stats import spearmanr
from sklearn.linear_model import RidgeCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
sys.path.insert(0, os.path.dirname(__file__))
import own_model as om

om.INTENSIVE_ONLY = True
S = {s: om.load(s) for s in ("train", "dev", "eval")}
man = pd.read_csv("data/si_manifest.csv", dtype={"id": str}).set_index("id")
mu, sd = S["train"]["F"].mean(0), S["train"]["F"].std(0) + 1e-6
for D in S.values():
    D["F"] = ((D["F"] - mu) / sd).clip(-5, 5).astype("float32"); D["part"] = man.loc[D["ids"], "part"].to_numpy()
def sub(D, m): return {k: (np.asarray(v)[m] if k != "ids" else [i for i, b in zip(v, m) if b]) for k, v in D.items()}
rows = []
for part in sorted(set(S["eval"]["part"])):
    tr, dv = sub(S["train"], S["train"]["part"] != part), sub(S["dev"], S["dev"]["part"] != part)
    te = sub(S["eval"], S["eval"]["part"] == part)
    out = {}
    for name, mods in (("mlp_audio+flu", ["audio", "flu"]), ("mlp_flu", ["flu"])):
        ms = [om.train(tr, dv, mods, s)[0] for s in range(3)]
        out[name] = np.mean([om.predict(m, te) for m in ms], 0)
    rf = make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-2, 3, 20))).fit(tr["F"], tr["y"]); out["ridge_flu"] = rf.predict(te["F"])
    fa = lambda D: D["A"].mean(2).reshape(len(D["y"]), -1)
    ra = make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(0, 5, 20))).fit(fa(tr), tr["y"]); out["ridge_audio"] = ra.predict(fa(te))
    for k, p in out.items():
        rows.append({"held_out": part, "model": k, "n": len(te["y"]), "spearman": spearmanr(te["y"], p).correlation}); print(rows[-1], flush=True)
pd.DataFrame(rows).to_csv("results/own/lopo.csv", index=False)
print(pd.DataFrame(rows).pivot(index="model", columns="held_out", values="spearman").round(3))
