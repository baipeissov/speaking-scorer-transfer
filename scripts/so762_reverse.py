#!/usr/bin/env python3
"""Exploratory reverse transfer: S&I-trained audio heads (MLP head_final_s0-2; ridge on layer-mean stats) applied zero-shot to speechocean762 test (n=2500).
  .venv/bin/python scripts/so762_reverse.py   (prints Spearman vs accuracy/fluency/prosodic/total; no tuning)"""
import numpy as np, pandas as pd, sys, os, torch
sys.path.insert(0, os.path.dirname(__file__))
from scipy.stats import spearmanr
from train_audio_head import AudioHead, predict
import own_model as om
from sklearn.linear_model import RidgeCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
lab = pd.read_csv("data/so762_labels.csv", dtype={"id": str}); te = lab[lab.split == "test"]
X = np.stack([np.load(f"data/audio_feats/base-plus_cap60/so762_test/{i}.npz")["x"] for i in te.id]).astype("float32")
hs = []
for s in range(3):
    h = AudioHead(X.shape[2], X.shape[3]); h.load_state_dict(torch.load(f"results/audio/head_final_s{s}.pt")); hs.append(h)
p_mlp = np.mean([predict(h, X) for h in hs], 0)
tr = om.load("train"); fa = lambda A: A.mean(2).reshape(len(A), -1)
p_r = make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(0, 5, 20))).fit(fa(tr["A"]), tr["y"]).predict(fa(X))
for t in ["accuracy", "fluency", "prosodic", "total"]:
    print(f"{t:9s} mlp_audio {spearmanr(te[t], p_mlp).correlation:.3f}  ridge_audio {spearmanr(te[t], p_r).correlation:.3f}")
