#!/usr/bin/env python3
"""Apply the speechocean762 heads (results/audio/so762_head_<target>.pt, 3 seeds) to cached WavLM stats of a test set.
  .venv/bin/python scripts/so762_predict.py --name chen     # refused until PROTOCOL_multicorpus_frozen.md is committed
Output: results/audio/pred_so762_<target>_<name>.csv (id,score,scale,pred_si; pred_si is on the speechocean 0-10 scale: Spearman only).
"""
import argparse, os, subprocess, sys
import numpy as np, pandas as pd, torch
sys.path.insert(0, os.path.dirname(__file__))
from train_audio_head import AudioHead, predict

ap = argparse.ArgumentParser(); ap.add_argument("--name", required=True, choices=["chen"]); a = ap.parse_args()
if subprocess.run(["git", "ls-files", "--error-unmatch", "PROTOCOL_multicorpus_frozen.md"], capture_output=True).returncode != 0:
    sys.exit("refusing: PROTOCOL_multicorpus_frozen.md is not committed")
d = "data/audio_feats/base-plus_cap60/chen"
lab = pd.read_csv("results/kaggle/pred_chen.csv", dtype={"id": str})[["id", "score", "scale"]]
X = np.stack([np.load(f"{d}/{i}.npz")["x"] for i in lab["id"]]).astype("float32")
for t in ["accuracy", "fluency", "prosodic", "total"]:
    ps = []
    for sd in torch.load(f"results/audio/so762_head_{t}.pt"):
        m = AudioHead(X.shape[2], X.shape[3]); m.load_state_dict(sd); ps.append(predict(m, X))
    out = lab.copy(); out["pred_si"] = np.mean(ps, 0); out.to_csv(f"results/audio/pred_so762_{t}_{a.name}.csv", index=False)
    print(t, "written")
