#!/usr/bin/env python3
"""Paper figure: Spearman (95% CI) of the main models on S&I eval, Chen, OpenEnded, ICNALE -> paper/transfer_overview.pdf.
Aggregate numbers only (results/open_model/open_runs.json, results/icnale/icnale_runs.json; text-scorer CIs from the logged results)."""
import json, matplotlib; matplotlib.use("pdf")
import matplotlib.pyplot as plt, numpy as np
o = json.load(open("results/open_model/open_runs.json")); i = json.load(open("results/icnale/icnale_runs.json"))["main"]
def g(run, k): v = o[run][k]; return (v["spearman"], *v["ci95"])
sets = ["S&I eval\n(in domain, n=1200)", "Chen / IELTS\n(n=45)", "OpenEnded\n(n=1000)", "ICNALE\n(n=948)"]; runs = ["O1", "O2", "O4", "O3"]
M = {"Text (Qwen, S&I)": [(0.706, 0.674, 0.735), (0.799, 0.618, 0.908), (0.579, 0.520, 0.633), (i["T"]["spearman"], *i["T"]["ci95"])],
     "Audio (WavLM-large, S&I)": [g(r, "W_SI") for r in runs], "Text + audio + fluency (S&I)": [g(r, "T+W+F") for r in runs],
     "Open-data model (speechocean762)": [g(r, "open") for r in runs]}
cols = ["#257de0", "#f47230", "#00b894", "#f2a600"]; mk = ["o", "s", "D", "^"]  # validated categorical palette + shapes
plt.rcParams.update({"font.size": 8, "font.family": "serif"})
fig, ax = plt.subplots(figsize=(6.3, 3.3)); x = np.arange(4); w = 0.17
for j, (k, v) in enumerate(M.items()):
    a = np.array(v)
    ax.errorbar(x + (j - 1.5) * w, a[:, 0], yerr=[a[:, 0] - a[:, 1], a[:, 2] - a[:, 0]], fmt=mk[j], ms=5, color=cols[j], elinewidth=1.2,
                capsize=0, mec="white", mew=0.6, label=k)
ax.set_xticks(x); ax.set_xticklabels(sets); ax.set_ylabel("Spearman's ρ (95% CI)"); ax.set_ylim(0, 1)
ax.grid(axis="y", color="#e5e5e5", lw=0.6); ax.set_axisbelow(True)
for sp in ("top", "right"): ax.spines[sp].set_visible(False)
for sp in ("left", "bottom"): ax.spines[sp].set_color("#999")
fig.legend(*ax.get_legend_handles_labels(), frameon=False, ncol=2, loc="lower center", fontsize=7.5, handletextpad=0.3, columnspacing=2)
fig.tight_layout(rect=(0, 0.12, 1, 1)); fig.savefig("paper/transfer_overview.pdf")
