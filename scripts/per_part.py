#!/usr/bin/env python3
"""Per-part results and response-length correlations (Kate's comment: is length driving the score?).

  .venv/bin/python scripts/per_part.py --pred results/kaggle/pred_si_eval.csv --asr data/asr_si_parts.csv --kind si --name qwen_si_eval
  .venv/bin/python scripts/per_part.py --pred results/kaggle/pred_chen.csv --asr data/asr_chen_small.csv --kind chen \
      --manifest data/chen_manifest.csv --name qwen_chen

Groups: S&I part (P1,P3,P4,P5; from the id suffix) or Chen IELTS part (1,2,3; from the manifest), plus ALL.
Per group: n, Spearman (+95% bootstrap CI), Pearson, RMSE, bias, within +-0.5 on the raw prediction; for Chen RMSE/bias/within are
on the IELTS scale under mapping A (corrected) and C (pre-specified). Length (words in the ASR transcript):
Spearman(pred, words), Spearman(human score, words), and partial Spearman(pred, score | words).
Only counts and statistics are printed; no transcript text is read out.
"""
import argparse, json, os
import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr

from common import SENSITIVITY_OFFSETS, round_to_half, si_to_ielts


def rho(x, y):
    return float(spearmanr(x, y).correlation)


def partial_rho(x, y, z):
    rx, ry, rz = (rankdata(v) for v in (x, y, z))
    res = lambda r: r - np.polyval(np.polyfit(rz, r, 1), rz)
    return float(np.corrcoef(res(rx), res(ry))[0, 1])


def boot_ci(x, y, n=2000, seed=0):
    rng = np.random.default_rng(seed)
    v = []
    for _ in range(n):
        i = rng.integers(0, len(x), len(x))
        if len(np.unique(x[i])) > 1 and len(np.unique(y[i])) > 1:
            v.append(rho(x[i], y[i]))
    return [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]


def row(d, chen):
    y, p, w = d["score"].to_numpy(float), d["pred_si"].to_numpy(float), d["words"].to_numpy(float)
    r = {"n": len(d), "spearman": rho(y, p), "spearman_ci95": boot_ci(y, p), "pearson": float(np.corrcoef(y, p)[0, 1]),
         "words_median": float(np.median(w)), "words_min": int(w.min()), "words_max": int(w.max()),
         "rho_pred_words": rho(p, w), "rho_score_words": rho(y, w), "partial_rho_pred_score_given_words": partial_rho(p, y, w)}
    if chen:
        for k, o in (("A", SENSITIVITY_OFFSETS["A_level_start"]), ("C", SENSITIVITY_OFFSETS["C_main"])):
            m = si_to_ielts(p, offset=o); e = m - y
            r[f"map{k}"] = {"rmse": float(np.sqrt(np.mean(e ** 2))), "bias": float(e.mean()),
                            "within_0.5": float(np.mean(np.abs(round_to_half(m) - y) <= 0.5)),
                            "within_1.0": float(np.mean(np.abs(round_to_half(m) - y) <= 1.0))}
    else:
        e = p - y
        r.update({"rmse": float(np.sqrt(np.mean(e ** 2))), "bias": float(e.mean()),
                  "within_0.5": float(np.mean(np.abs(round_to_half(p) - y) <= 0.5))})
    return r


def main(a):
    df = pd.read_csv(a.pred, dtype={"id": str})
    asr = pd.read_csv(a.asr, usecols=["id", "transcript_asr"], dtype={"id": str}).set_index("id")["transcript_asr"].fillna("")
    df["words"] = [len(str(asr[i]).split()) for i in df["id"]]
    chen = a.kind == "chen"
    if chen:
        man = pd.read_csv(a.manifest, dtype={"id": str}).set_index("id")
        df["group"] = ["IELTS-P%d" % man.loc[i, "ielts_part"] for i in df["id"]]
    else:
        df["group"] = [i[-2:] for i in df["id"]]
    res = {g: row(d, chen) for g, d in sorted(df.groupby("group"))}
    res["ALL"] = row(df, chen)
    os.makedirs(a.out, exist_ok=True)
    json.dump(res, open(f"{a.out}/per_part_{a.name}.json", "w"), indent=2)
    cols = ["n", "spearman", "pearson", "rho_pred_words", "rho_score_words", "partial_rho_pred_score_given_words", "words_median"]
    t = pd.DataFrame(res).T
    t["ci95"] = [f"[{v[0]:.2f}, {v[1]:.2f}]" for v in t["spearman_ci95"]]
    show = cols[:2] + ["ci95"] + cols[2:]
    if chen:
        t["rmse_A"] = [v["rmse"] for v in t["mapA"]]; t["bias_A"] = [v["bias"] for v in t["mapA"]]
        t["rmse_C"] = [v["rmse"] for v in t["mapC"]]; t["bias_C"] = [v["bias"] for v in t["mapC"]]
        show += ["rmse_A", "bias_A", "rmse_C", "bias_C"]
    else:
        show += ["rmse", "bias", "within_0.5"]
    print(f"== {a.name}")
    t = t[show]
    for c in t.columns:
        if c != "ci95":
            t[c] = t[c].astype(float)
    print(t.round(3).to_string())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred", required=True); ap.add_argument("--asr", required=True)
    ap.add_argument("--kind", choices=["si", "chen"], required=True); ap.add_argument("--name", required=True)
    ap.add_argument("--manifest", default="data/chen_manifest.csv"); ap.add_argument("--out", default="results/per_part")
    main(ap.parse_args())
