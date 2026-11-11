#!/usr/bin/env python3
"""Post-hoc: how many labelled IELTS recordings are needed to fix the LEVEL? Linear map pred->band fitted on k random Chen recordings,
evaluated on the other 45-k; 500 repeats. Ranking (Spearman) is unchanged by a monotone map, so only RMSE / within-0.5 are reported.
  .venv/bin/python scripts/calib_samples.py  -> results/own/calib_samples.csv"""
import numpy as np, pandas as pd
from sklearn.linear_model import LinearRegression
from common import si_to_ielts  # frozen mapping (default C); we also fit from raw to avoid the mapping
F = {"qwen": "results/kaggle/pred_chen.csv", "all(text+audio+fluency)": "results/audio/pred_fusion_all_chen.csv"}
rng = np.random.default_rng(0); rows = []
for name, f in F.items():
    d = pd.read_csv(f, dtype={"id": str}); x = d["pred_si"].to_numpy()[:, None]; y = d["score"].to_numpy()
    for k in (0, 3, 5, 10, 15, 20):
        rm, w5 = [], []
        for _ in range(500):
            idx = rng.permutation(len(y)); tr, te = idx[:k], idx[k:]
            if k == 0:
                p = si_to_ielts(d["pred_si"].to_numpy()[te], offset=80)  # mapping A (corrected)
            elif k < 3:
                continue
            else:
                p = LinearRegression().fit(x[tr], y[tr]).predict(x[te])
            e = p - y[te]; rm.append(np.sqrt(np.mean(e ** 2))); w5.append(np.mean(np.abs(e) <= 0.5))
        rows.append({"model": name, "k_labelled": k, "rmse": np.mean(rm), "within_0.5": np.mean(w5)}); print(rows[-1])
pd.DataFrame(rows).to_csv("results/own/calib_samples.csv", index=False)
