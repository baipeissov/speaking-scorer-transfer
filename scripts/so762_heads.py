#!/usr/bin/env python3
"""Per-target audio heads on speechocean762 (same frozen WavLM-base-plus statistics), plus zero-shot application to S&I.

Targets: accuracy, fluency, prosodic, total (utterance level, 0-10). Dev = 20% of TRAIN speakers (speaker-disjoint); test = official
test split, touched once. Reports test Spearman/Pearson and the Spearman of each head applied unchanged to S&I dev/eval WavLM stats
vs the S&I part score (exploratory; no Chen here: a Chen run of multi-corpus heads needs its own frozen protocol).
Output: results/audio/so762_heads.json and results/audio/pred_so762_<target>_{si_dev,si_eval}.csv (local only).
"""
import json, os, sys
import numpy as np, pandas as pd, torch
from scipy.stats import pearsonr, spearmanr
sys.path.insert(0, os.path.dirname(__file__))
from train_audio_head import predict, train_head, load_split

FE = "data/audio_feats/base-plus_cap60"
lab = pd.read_csv("data/so762_labels.csv", dtype={"id": str})
spk = {}
for split in ["train", "test"]:
    for line in open(f"data/speechocean762/speechocean762/{split}/wav.scp"):
        u, p = line.split(); spk[u] = p.split("/")[1]
lab["spk"] = lab["id"].map(spk)
tr_spk = sorted(lab[lab.split == "train"].spk.unique()); rng = np.random.default_rng(0)
dev_spk = set(rng.choice(tr_spk, size=len(tr_spk) // 5, replace=False))


def load(ids, split):
    return np.stack([np.load(f"{FE}/so762_{split}/{i}.npz")["x"] for i in ids]).astype("float32")


tr = lab[(lab.split == "train") & ~lab.spk.isin(dev_spk)]; dv = lab[(lab.split == "train") & lab.spk.isin(dev_spk)]; te = lab[lab.split == "test"]
Xtr, Xdv, Xte = load(tr.id, "train"), load(dv.id, "train"), load(te.id, "test")
print(f"so762 train {len(tr)} dev {len(dv)} test {len(te)}", flush=True)
si = {s: load_split(FE, s) for s in ["dev", "eval"]}
res = {}
for t in ["accuracy", "fluency", "prosodic", "total"]:
    ms, dvr = [], []
    for seed in range(3):
        m, b = train_head(Xtr, tr[t].to_numpy("float32"), Xdv, dv[t].to_numpy("float32"), seed=seed, hidden=256, lr=3e-4, dropout=0.2)
        ms.append(m); dvr.append(b)
    torch.save([m.state_dict() for m in ms], f"results/audio/so762_head_{t}.pt")
    p = np.mean([predict(m, Xte) for m in ms], 0); y = te[t].to_numpy()
    res[t] = {"dev_spearman": float(np.mean(dvr)), "test_spearman": float(spearmanr(y, p).correlation), "test_pearson": float(pearsonr(y, p)[0])}
    for s, (ids, X, sc) in si.items():
        ps = np.mean([predict(m, X) for m in ms], 0)
        res[t][f"si_{s}_spearman"] = float(spearmanr(sc, ps).correlation)
        pd.DataFrame({"id": ids, "score": sc, "scale": "si", "pred_si": ps}).to_csv(f"results/audio/pred_so762_{t}_si_{s}.csv", index=False)
    print(t, {k: round(v, 3) for k, v in res[t].items()}, flush=True)
json.dump(res, open("results/audio/so762_heads.json", "w"), indent=1)
