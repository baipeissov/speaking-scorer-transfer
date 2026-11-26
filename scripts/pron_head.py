#!/usr/bin/env python3
"""Pronunciation head on speechocean762 (PROTOCOL_pronunciation_DRAFT.md sec. 4).

Inputs: GOP features from src/pron/extract.py (data/pron/so762_gop) + data/so762_labels.csv.
- Features: all GOP statistics except n_phones, n_frames.
- Train on so762 train only; 80/20 speaker-disjoint split (seed 0) chooses ridge vs small MLP per target.
- The chosen head is refit on all of train (MLP: 3 seeds averaged) and the test split is scored ONCE.
Writes results/pron/so762_head.json (PCC + Spearman per target) and saves fitted heads to ~/sandi-pron/heads.pkl.

    .venv/bin/python scripts/pron_head.py
"""
import json
import os
import pickle

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import GroupShuffleSplit
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

FEAT = os.path.expanduser("~/sandi-pron/so762_gop")
TARGETS = ["accuracy", "fluency", "prosodic", "total"]
DROP = {"n_phones", "n_frames"}
SEEDS = [0, 1, 2]


def load():
    X = np.load(f"{FEAT}/features.npy")
    ids = [l.strip() for l in open(f"{FEAT}/ids.txt")]
    names = json.load(open(f"{FEAT}/feature_names.json"))
    keep = [i for i, n in enumerate(names) if n not in DROP]
    f = pd.DataFrame(X[:, keep], index=ids, columns=[names[i] for i in keep])
    lab = pd.read_csv("data/so762_labels.csv", dtype={"id": str}).set_index("id")
    d = lab.join(f, how="inner")
    d["spk"] = d.index.str[:5]  # speechocean762 ids: first 5 digits = speaker
    return d, [names[i] for i in keep]


def ridge():
    return make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-3, 3, 13)))


def mlp(seed):
    return make_pipeline(StandardScaler(), MLPRegressor(hidden_layer_sizes=(64,), alpha=1e-2, max_iter=2000, early_stopping=True,
                                                         random_state=seed))


def fit_pred(kind, Xtr, ytr, Xte):
    if kind == "ridge":
        return ridge().fit(Xtr, ytr).predict(Xte), [ridge().fit(Xtr, ytr)]
    ms = [mlp(s).fit(Xtr, ytr) for s in SEEDS]
    return np.mean([m.predict(Xte) for m in ms], 0), ms


def score(y, p):
    return {"pcc": float(pearsonr(y, p)[0]), "spearman": float(spearmanr(y, p).correlation), "n": int(len(y))}


def main():
    d, cols = load()
    tr, te = d[d.split == "train"], d[d.split == "test"]
    print(f"train {len(tr)}  test {len(te)}  features {len(cols)}  missing {len(d) and 5000 - len(d)}")
    i_fit, i_val = next(GroupShuffleSplit(1, test_size=0.2, random_state=0).split(tr, groups=tr.spk))
    out, heads = {"features": cols, "val": {}, "choice": {}, "test": {}}, {}
    for t in TARGETS:
        val = {k: score(tr[t].iloc[i_val], fit_pred(k, tr[cols].iloc[i_fit], tr[t].iloc[i_fit], tr[cols].iloc[i_val])[0])
               for k in ["ridge", "mlp"]}
        k = max(val, key=lambda k: val[k]["pcc"])
        p, models = fit_pred(k, tr[cols], tr[t], te[cols])
        out["val"][t], out["choice"][t], out["test"][t] = val, k, score(te[t], p)
        heads[t] = (k, models)
        print(f"{t:9s} val ridge {val['ridge']['pcc']:.3f} mlp {val['mlp']['pcc']:.3f} -> {k:5s} "
              f"TEST pcc {out['test'][t]['pcc']:.3f} spearman {out['test'][t]['spearman']:.3f}")
    os.makedirs("results/pron", exist_ok=True)
    json.dump(out, open("results/pron/so762_head.json", "w"), indent=1)
    pickle.dump({"features": cols, "heads": heads}, open(os.path.expanduser("~/sandi-pron/heads.pkl"), "wb"))


if __name__ == "__main__":
    main()
