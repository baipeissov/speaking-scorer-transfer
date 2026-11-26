"""Post-hoc mapping D (2026-11-26, suggested by Dr Banno): S&I score -> IELTS via the official IELTS-CEFR bands
(ielts.org: B1 4.0-5.0, B2 5.5-6.5, C1 7.0-8.0), skipping the CES. Integer S&I score = start of a level (as mapping A);
each level spans 1.5 IELTS bands, so IELTS = 1.5*s - 0.5 (s=3 B1 -> 4.0, s=4 B2 -> 5.5, s=5 C1 -> 7.0).
Also: Spearman of each BERT part grader on Chen. Secondary/descriptive only; Spearman (primary) is unaffected.

    PYTHONPATH=scripts .venv/bin/python scripts/mapping_d.py
"""
import json
import os

import pandas as pd

from evaluate import bootstrap, metrics


def map_d(s):
    return 1.5 * s - 0.5


def main():
    out = {}
    for name, path in [("qwen", "results/kaggle/pred_chen.csv"), ("bert_avg", "results/bert/pred_bert_chen.csv")]:
        df = pd.read_csv(path)
        y, p = df["score"].to_numpy(float), map_d(df["pred_si"].to_numpy(float))
        out[f"{name}_mapD"] = {"point": metrics(y, p), "ci95": bootstrap(y, p)}
    b = pd.read_csv("results/bert/pred_bert_chen.csv")
    y = b["score"].to_numpy(float)
    out["bert_per_part_spearman"] = {
        c: {"rho": metrics(y, b[c].to_numpy(float))["spearman"], "ci95": bootstrap(y, b[c].to_numpy(float))["spearman"]}
        for c in ["pred_P1", "pred_P3", "pred_P4", "pred_P5", "pred_si"]}
    os.makedirs("results/posthoc", exist_ok=True)
    with open("results/posthoc/mapD_bertparts_chen.json", "w") as f:
        json.dump(out, f, indent=1)
    print(json.dumps(out))


if __name__ == "__main__":
    main()
