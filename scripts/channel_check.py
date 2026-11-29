#!/usr/bin/env python3
"""S&I channel check (PROTOCOL_icnale_frozen.md): clean vs simulated-telephone S&I eval, models/stacks unchanged
(W = large60, stacks fitted on clean S&I dev). Test-taker bootstrap. -> results/pron/channel_check.json (local only)."""
import json, os, pickle, sys
import numpy as np, pandas as pd
from scipy.stats import spearmanr
sys.path.insert(0, os.path.dirname(__file__))
from fusion import FLUENCY_COLS, frame
from pron_fusion import P_COLS, cluster_boot_diff
from pron_eval_oe_chen import stack_pred, HEADS
from large_eval_heads import ens

def pron(gop):
    f = pd.DataFrame(np.load(f"{gop}/features.npy"), columns=json.load(open(f"{gop}/feature_names.json")))
    f["file_id"] = [l.strip() for l in open(f"{gop}/ids.txt")]
    f = f.merge(pd.read_csv("data/pron/si_deveval_map.csv", dtype=str), on="file_id")
    f["id"] = f.submission + "-" + f.part
    h = pickle.load(open(HEADS, "rb")); c = h["features"]
    f = f[f.n_phones > 0].dropna(subset=c)
    r = f.groupby("id").apply(lambda g: pd.Series(np.average(g[c].to_numpy(float), 0, weights=g.n_phones.to_numpy(float)), index=c), include_groups=False).reset_index()
    for t, (k, ms) in h["heads"].items(): r[f"P_{t}"] = np.mean([m.predict(r[c]) for m in ms], 0)
    return r[["id", *P_COLS]]

dev = frame("results/kaggle/pred_si_dev.csv", "results/audio/pred_audio_large60_dev.csv", "data/fluency_dev.csv")
dev = dev.merge(pd.read_csv("data/pron/pron_si_dev.csv", dtype={"id": str}), on="id")
clean = frame("results/kaggle/pred_si_eval.csv", "results/audio/pred_audio_large60_eval.csv", "data/fluency_eval.csv")
clean = clean.merge(pd.read_csv("data/pron/pron_si_eval.csv", dtype={"id": str}), on="id")
tel = pd.read_csv("results/kaggle/pred_si_eval.csv", dtype={"id": str})[["id", "score", "pred_si"]].rename(columns={"pred_si": "text"})
tel = tel.merge(pd.read_csv("data/fluency_eval_tel.csv", dtype={"id": str})[["id", *FLUENCY_COLS]], on="id")
tel = tel.merge(pron(os.path.expanduser("~/sandi-pron/si_eval_gop_tel")), on="id")
ids = sorted(set(clean.id) & set(tel.id) & {f[:-4] for f in os.listdir("data/audio_feats/large_cap60_tel/eval")})
clean = clean.set_index("id").loc[ids].reset_index(); tel = tel.set_index("id").loc[ids].reset_index()
tel["audio"] = ens("large60", np.stack([np.load(f"data/audio_feats/large_cap60_tel/eval/{i}.npz")["x"] for i in ids]).astype("float32"))
print(f"n = {len(ids)}, test takers = {len({i.rsplit('-',1)[0] for i in ids})}")
sets = {"W": ["audio"], "P": P_COLS, "W+F+P": ["audio", *FLUENCY_COLS, *P_COLS], "T+W+F+P": ["text", "audio", *FLUENCY_COLS, *P_COLS]}
out, y = {"n": len(ids)}, clean.score.to_numpy()
for k, c in sets.items():
    pc = clean.audio.to_numpy() if k == "W" else stack_pred(dev, clean, c)
    pt = tel.audio.to_numpy() if k == "W" else stack_pred(dev, tel, c)
    a, b = spearmanr(y, pc).correlation, spearmanr(y, pt).correlation
    ci = cluster_boot_diff(clean, pt, pc)
    out[k] = {"clean": a, "telephone": b, "diff": b - a, "ci95": ci}
    print(f"{k:8s} clean {a:.3f}  tel {b:.3f}  diff {b-a:+.3f} [{ci[0]:+.3f}, {ci[1]:+.3f}]")
json.dump(out, open("results/pron/channel_check.json", "w"), indent=1, default=float)
