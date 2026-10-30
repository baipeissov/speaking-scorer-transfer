"""Metrics, bootstrap CIs, per-band errors and the ceiling plot.

    python scripts/evaluate.py --pred results/pred_si_eval.csv --name si_eval
    python scripts/evaluate.py --pred results/pred_chen.csv --name chen
    python scripts/evaluate.py --pred results/pred_chen.csv --name chen_mapA --mapping A

In-domain (scale=si): metrics on the S&I scale.
Out-of-domain (scale=ielts): Spearman is the PRIMARY metric (needs no
mapping). Mapped metrics use the fixed CEFR->IELTS map in common.py.
"""
import argparse
import json
import os

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr

from common import SENSITIVITY_OFFSETS, round_to_half, si_to_ielts


MAPPINGS = {"C": "C_main", "A": "A_level_start", "B": "B_level_middle"}


def metrics(y, p):
    err = p - y
    return {
        "n": int(len(y)),
        "spearman": float(spearmanr(y, p).correlation),
        "pearson": float(pearsonr(y, p)[0]),
        "rmse": float(np.sqrt(np.mean(err ** 2))),
        "bias": float(np.mean(err)),
        "within_0.5": float(np.mean(np.abs(round_to_half(p) - y) <= 0.5)),
        "within_1.0": float(np.mean(np.abs(round_to_half(p) - y) <= 1.0)),
    }


def bootstrap(y, p, n_boot=2000, seed=0):
    rng = np.random.default_rng(seed)
    keys = metrics(y, p).keys()
    samples = {k: [] for k in keys if k != "n"}
    for _ in range(n_boot):
        i = rng.integers(0, len(y), len(y))
        if len(np.unique(y[i])) < 2:
            continue
        for k, v in metrics(y[i], p[i]).items():
            if k != "n":
                samples[k].append(v)
    return {k: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))] for k, v in samples.items()}


def main(a):
    df = pd.read_csv(a.pred)
    scale = df["scale"].iloc[0]
    y = df["score"].to_numpy(float)
    p_raw = df["pred_si"].to_numpy(float)
    offset = SENSITIVITY_OFFSETS[MAPPINGS[a.mapping]]
    p = si_to_ielts(p_raw, offset=offset) if scale == "ielts" else p_raw
    unit = "IELTS band" if scale == "ielts" else "S&I scale"

    res = {"name": a.name, "unit": unit, "mapping": a.mapping, "point": metrics(y, p), "ci95": bootstrap(y, p)}
    if scale == "ielts":  # primary: rank agreement on raw model output, no mapping
        res["spearman_unmapped"] = float(spearmanr(y, p_raw).correlation)
        # mapping sensitivity (A = level start, C = main, B = level middle); Spearman is unaffected
        res["sensitivity"] = {k: metrics(y, si_to_ielts(p_raw, offset=o)) for k, o in SENSITIVITY_OFFSETS.items()}

    df["pred_mapped"] = p
    df["error"] = p - y
    by_band = df.groupby("score").agg(n=("error", "size"), mean_pred=("pred_mapped", "mean"),
                                      bias=("error", "mean"), mae=("error", lambda e: e.abs().mean()))
    res["by_level"] = by_band.reset_index().to_dict("records")

    os.makedirs(a.outdir, exist_ok=True)
    json.dump(res, open(f"{a.outdir}/{a.name}_metrics.json", "w"), indent=2)
    print(json.dumps({k: res[k] for k in ("point", "ci95")}, indent=2))
    print(f"\nby level ({unit}):\n{by_band.round(2).to_string()}")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(4.2, 4))
    jitter = np.random.default_rng(0).uniform(-0.08, 0.08, len(y))
    ax.scatter(y + jitter, p, s=14, color="black", alpha=0.6)
    lo, hi = min(y.min(), p.min()) - 0.3, max(y.max(), p.max()) + 0.3
    ax.plot([lo, hi], [lo, hi], "--", color="grey", lw=1)
    ax.plot(by_band.index, by_band["mean_pred"], "-o", color="black", lw=1.2, ms=4, label="mean prediction")
    ax.set_xlabel(f"Human score ({unit})"); ax.set_ylabel(f"Predicted ({unit})")
    ax.set_xlim(lo, hi); ax.set_ylim(lo, hi); ax.legend(frameon=False, fontsize=8)
    fig.tight_layout(); fig.savefig(f"{a.outdir}/{a.name}_scatter.pdf"); fig.savefig(f"{a.outdir}/{a.name}_scatter.png", dpi=200)
    print(f"saved {a.outdir}/{a.name}_metrics.json and scatter plot")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--outdir", default="results")
    ap.add_argument("--mapping", choices=list(MAPPINGS), default="C",
                    help="S&I->IELTS offset for the main mapped metrics: C pre-specified (default), A corrected (see protocol)")
    main(ap.parse_args())
