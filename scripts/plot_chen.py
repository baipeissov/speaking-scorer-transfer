"""Per-recording scatter for the Chen result (paper Figure 1). Reads results/kaggle/pred_chen.csv, writes paper/chen_scatter.pdf.

    .venv/bin/python scripts/plot_chen.py
x = reference IELTS band, y = predicted band (main mapping C), small horizontal jitter, dashed identity line,
black line through the mean prediction per band. Prints the per-band means so they can be checked against Table 2.
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from common import si_to_ielts

matplotlib.rcParams.update({"pdf.fonttype": 42, "font.family": "serif", "font.size": 8})

d = pd.read_csv("results/kaggle/pred_chen.csv")
d["pred"] = si_to_ielts(d["pred_si"].to_numpy(float))
means = d.groupby("score")["pred"].mean()
print(means.round(2).to_string())

fig, ax = plt.subplots(figsize=(3.4, 3.2))
jit = np.random.default_rng(0).uniform(-0.08, 0.08, len(d))
ax.scatter(d["score"] + jit, d["pred"], s=10, color="0.25", alpha=0.7, linewidths=0)
lo, hi = 4.7, 8.3
ax.plot([lo, hi], [lo, hi], "--", color="0.5", lw=0.8)
ax.plot(means.index, means.values, "-o", color="black", lw=1.0, ms=3)
ax.set_xlim(lo, hi); ax.set_ylim(lo, hi)
ax.set_xlabel("Reference IELTS band"); ax.set_ylabel("Predicted band")
fig.tight_layout()
fig.savefig("paper/chen_scatter.pdf")
