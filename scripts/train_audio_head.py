#!/usr/bin/env python3
"""Train the audio head on cached WavLM statistics (S&I train), select on S&I dev, predict dev/eval (and test sets later).

  .venv/bin/python scripts/train_audio_head.py --feats data/audio_feats/base-plus_cap60 --name bp60
  .venv/bin/python scripts/train_audio_head.py --feats ... --name bp60 --predict chen     # only after PROTOCOL_audio_frozen.md

Head: softmax-weighted sum over layers of [mean, std] statistics -> LayerNorm -> MLP -> part score (S&I scale, 2.0-5.5).
3 seeds are trained; predictions are the seed average. Outputs (local, git-ignored): results/audio/pred_audio_<name>_<split>.csv
(id,score,scale,pred_si) and results/audio/head_<name>_s<seed>.pt.
"""
import argparse, os, sys
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from scipy.stats import spearmanr

sys.path.insert(0, os.path.dirname(__file__))


class AudioHead(nn.Module):
    def __init__(self, L1, D, hidden=256, dropout=0.2, y_mean=3.75):
        super().__init__()
        self.layer_w = nn.Parameter(torch.zeros(L1))
        self.net = nn.Sequential(nn.LayerNorm(2 * D), nn.Linear(2 * D, hidden), nn.GELU(), nn.Dropout(dropout), nn.Linear(hidden, 1))
        nn.init.constant_(self.net[-1].bias, y_mean)

    def forward(self, x):                                   # x: [B, 2, L1, D]
        w = torch.softmax(self.layer_w, 0)
        h = (x * w[None, None, :, None]).sum(2)             # [B, 2, D]
        return self.net(h.flatten(1)).squeeze(-1)


@torch.no_grad()
def predict(model, X, bs=512):
    model.eval()
    return np.concatenate([model(torch.from_numpy(X[i:i + bs]).float()).numpy() for i in range(0, len(X), bs)])


def train_head(Xtr, ytr, Xdv, ydv, seed=0, epochs=60, hidden=256, lr=1e-3, wd=1e-2, dropout=0.2, patience=8, bs=64):
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    model = AudioHead(Xtr.shape[2], Xtr.shape[3], hidden, dropout, float(np.mean(ytr)))
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    best, best_state, bad = -1.0, None, 0
    for ep in range(epochs):
        model.train()
        for idx in np.array_split(rng.permutation(len(Xtr)), max(1, len(Xtr) // bs)):
            loss = nn.functional.mse_loss(model(torch.from_numpy(Xtr[idx]).float()), torch.from_numpy(ytr[idx]).float())
            opt.zero_grad(); loss.backward(); opt.step()
        r = spearmanr(predict(model, Xdv), ydv).correlation
        r = -1.0 if np.isnan(r) else r
        if r > best + 1e-4:
            best, bad = r, 0
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break
    model.load_state_dict(best_state)
    return model, float(best)


def load_split(feats, split, manifest="data/si_manifest.csv"):
    d = os.path.join(feats, split)
    have = {f[:-4] for f in os.listdir(d) if f.endswith(".npz")} if os.path.isdir(d) else set()
    m = pd.read_csv(manifest, dtype={"id": str}); m = m[(m["split"] == split) & m["id"].isin(have)]
    if len(m) == 0:
        return [], np.zeros((0,)), np.zeros(0, dtype="float32")
    X = np.stack([np.load(os.path.join(d, i + ".npz"))["x"] for i in m["id"]]).astype("float32")
    return m["id"].tolist(), X, m["score"].to_numpy("float32")


def main(a):
    os.makedirs("results/audio", exist_ok=True)
    _, Xtr, ytr = load_split(a.feats, "train"); idd, Xdv, ydv = load_split(a.feats, "dev")
    print(f"train n={len(Xtr)} dev n={len(Xdv)} feature shape {Xtr.shape[1:]}", flush=True)
    models = []
    for seed in range(a.seeds):
        m, best = train_head(Xtr, ytr, Xdv, ydv, seed=seed, hidden=a.hidden, lr=a.lr, wd=a.wd, dropout=a.dropout)
        print(f"seed {seed}: best dev Spearman {best:.3f}", flush=True)
        torch.save(m.state_dict(), f"results/audio/head_{a.name}_s{seed}.pt"); models.append(m)
    ens = lambda X: np.mean([predict(m, X) for m in models], axis=0)
    for split in ("dev", "eval"):
        ids, X, y = load_split(a.feats, split)
        if len(ids) == 0:
            continue
        p = ens(X)
        pd.DataFrame({"id": ids, "score": y, "scale": "si", "pred_si": p}).to_csv(f"results/audio/pred_audio_{a.name}_{split}.csv", index=False)
        print(f"{split}: n={len(ids)} Spearman {spearmanr(y, p).correlation:.3f} RMSE {np.sqrt(np.mean((p - y) ** 2)):.3f}")
    if a.predict == "chen":
        import subprocess
        if subprocess.run(["git", "ls-files", "--error-unmatch", "PROTOCOL_audio_frozen.md"], capture_output=True).returncode != 0:
            sys.exit("refusing to score Chen: PROTOCOL_audio_frozen.md is not committed")
        d = os.path.join(a.feats, "chen"); man = pd.read_csv("data/chen_manifest.csv", dtype={"id": str})
        X = np.stack([np.load(os.path.join(d, i + ".npz"))["x"] for i in man["id"]]).astype("float32")
        pd.DataFrame({"id": man["id"], "score": man["score"], "scale": "ielts", "pred_si": ens(X)}).to_csv(f"results/audio/pred_audio_{a.name}_chen.csv", index=False)
        print("wrote Chen predictions")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--feats", required=True); ap.add_argument("--name", required=True)
    ap.add_argument("--seeds", type=int, default=3); ap.add_argument("--hidden", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-3); ap.add_argument("--wd", type=float, default=1e-2)
    ap.add_argument("--dropout", type=float, default=0.2); ap.add_argument("--predict", choices=["chen"])
    main(ap.parse_args())
