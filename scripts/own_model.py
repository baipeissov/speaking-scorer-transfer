#!/usr/bin/env python3
"""Own multimodal grader ("SIMM"): trained from scratch on S&I train only. Towers: WavLM layer statistics (learned layer weights),
fluency features (VAD + ASR text), MiniLM transcript embedding. Fusion MLP -> softmax over the 8 grid scores (2.0..5.5);
prediction = expectation. Loss = CE over grid (soft targets, sigma 0.5 half-steps) + MSE on the expectation. Modality dropout in training.
Selection on S&I dev only. Outputs results/own/pred_<name>_<split>.csv (id,score,scale,pred_si).

  .venv/bin/python scripts/own_model.py --name v1 [--mods audio,flu,text] [--seeds 5]
  ... --predict chen     # refused until PROTOCOL_own_frozen.md is committed
"""
import argparse, os, subprocess, sys
import numpy as np, pandas as pd, torch, torch.nn as nn
from scipy.stats import spearmanr

sys.path.insert(0, os.path.dirname(__file__))
FEATS = "data/audio_feats/base-plus_cap60"
FLU = ["speech_ratio", "pauses_per_s", "mean_pause", "long_pause_ratio", "speech_rate", "articulation_rate", "filler_rate", "repeat_ratio", "n_words", "total_time"]
GRID = torch.arange(4, 12).float() / 2


INTENSIVE_ONLY = False  # --intensive: drop n_words/total_time (length terms) so duration shift cannot leak in


def flu_matrix(df):
    cols = FLU[:-2] if INTENSIVE_ONLY else FLU
    X = df[cols].to_numpy("float64").copy()
    if not INTENSIVE_ONLY: X[:, -2:] = np.log1p(X[:, -2:])
    return X.astype("float32")


def load(split):
    m = pd.read_csv("data/si_manifest.csv", dtype={"id": str}); m = m[m["split"] == split]
    d = os.path.join(FEATS, split); have = {f[:-4] for f in os.listdir(d)}
    f = pd.read_csv(f"data/fluency_{split}.csv", dtype={"id": str}).drop_duplicates("id").set_index("id")
    t = np.load("data/textemb_si.npz", allow_pickle=True); tix = {i: k for k, i in enumerate(t["ids"])}
    m = m[m["id"].isin(have) & m["id"].isin(f.index) & m["id"].isin(tix)]
    ids = m["id"].tolist()
    A = np.stack([np.load(os.path.join(d, i + ".npz"))["x"] for i in ids]).astype("float32")
    return dict(ids=ids, A=A, F=flu_matrix(f.loc[ids].reset_index()), T=t["x"][[tix[i] for i in ids]], y=m["score"].to_numpy("float32"))


class SIMM(nn.Module):
    def __init__(self, L1, D, nflu, ntxt, mods, h=256, drop=0.3, moddrop=0.15):
        super().__init__()
        self.mods, self.moddrop, self.h = mods, moddrop, h
        self.lw = nn.Parameter(torch.zeros(L1))
        self.a = nn.Sequential(nn.LayerNorm(2 * D), nn.Linear(2 * D, h), nn.GELU())
        self.f = nn.Sequential(nn.Linear(nflu, 64), nn.GELU(), nn.Linear(64, h), nn.GELU())
        self.t = nn.Sequential(nn.LayerNorm(ntxt), nn.Linear(ntxt, h), nn.GELU())
        self.head = nn.Sequential(nn.Dropout(drop), nn.Linear(h * len(mods), h), nn.GELU(), nn.Dropout(drop), nn.Linear(h, 8))

    def forward(self, A, F, T):
        zs = []
        for m in self.mods:
            if m == "audio":
                z = self.a((A * torch.softmax(self.lw, 0)[None, None, :, None]).sum(2).flatten(1))
            elif m == "flu":
                z = self.f(F)
            else:
                z = self.t(T)
            if self.training and self.moddrop > 0:
                z = z * (torch.rand(z.shape[0], 1) > self.moddrop).float()
            zs.append(z)
        return self.head(torch.cat(zs, 1))


def expect(logits): return (torch.softmax(logits, -1) * GRID).sum(-1)


def soft_targets(y, sigma=0.5):
    d = (y[:, None] - GRID[None]) / 0.5
    w = torch.exp(-0.5 * (d / sigma) ** 2); return w / w.sum(1, keepdim=True)


@torch.no_grad()
def predict(model, D, bs=512):
    model.eval(); out = []
    for i in range(0, len(D["y"]), bs):
        s = slice(i, i + bs)
        out.append(expect(model(*[torch.from_numpy(D[k][s]) for k in ("A", "F", "T")])).numpy())
    return np.concatenate(out)


def train(Dtr, Ddv, mods, seed, epochs=80, lr=3e-4, wd=1e-2, patience=10, bs=64, h=256, drop=0.3, moddrop=0.15):
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    model = SIMM(Dtr["A"].shape[2], Dtr["A"].shape[3], Dtr["F"].shape[1], Dtr["T"].shape[1], mods, h, drop, moddrop)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    y = torch.from_numpy(Dtr["y"]); best, bs_, bad = -1, None, 0
    for ep in range(epochs):
        model.train()
        for idx in np.array_split(rng.permutation(len(y)), max(1, len(y) // bs)):
            lg = model(*[torch.from_numpy(Dtr[k][idx]) for k in ("A", "F", "T")])
            loss = -(soft_targets(y[idx]) * torch.log_softmax(lg, -1)).sum(1).mean() + 0.5 * ((expect(lg) - y[idx]) ** 2).mean()
            opt.zero_grad(); loss.backward(); opt.step()
        r = spearmanr(predict(model, Ddv), Ddv["y"]).correlation
        if r > best + 1e-4: best, bad, bs_ = r, 0, {k: v.clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= patience: break
    model.load_state_dict(bs_); return model, float(best)


def main(a):
    global INTENSIVE_ONLY, FEATS
    FEATS = a.feats
    INTENSIVE_ONLY = a.intensive
    mods = a.mods.split(","); os.makedirs("results/own", exist_ok=True)
    tr, dv, ev = load("train"), load("dev"), load("eval")
    mu, sd = tr["F"].mean(0), tr["F"].std(0) + 1e-6
    for D in (tr, dv, ev): D["F"] = ((D["F"] - mu) / sd).clip(-5, 5).astype("float32")
    print(f"train {len(tr['y'])} dev {len(dv['y'])} eval {len(ev['y'])} mods {mods}", flush=True)
    models = []
    for s in range(a.seeds):
        m, b = train(tr, dv, mods, s, lr=a.lr, h=a.hidden, drop=a.dropout, moddrop=a.moddrop); models.append(m)
        print(f"seed {s}: dev {b:.3f}", flush=True)
    ens = lambda D: np.mean([predict(m, D) for m in models], 0)
    for nm, D in (("dev", dv), ("eval", ev)):
        p = ens(D); pd.DataFrame({"id": D["ids"], "score": D["y"], "scale": "si", "pred_si": p}).to_csv(f"results/own/pred_{a.name}_{nm}.csv", index=False)
        print(f"{nm}: n={len(p)} Spearman {spearmanr(D['y'], p).correlation:.3f} RMSE {np.sqrt(np.mean((p - D['y']) ** 2)):.3f}")
    torch.save({"models": [m.state_dict() for m in models], "mu": mu, "sd": sd, "mods": mods}, f"results/own/model_{a.name}.pt")
    if a.predict == "chen":
        if subprocess.run(["git", "ls-files", "--error-unmatch", "PROTOCOL_own_frozen.md"], capture_output=True).returncode != 0:
            sys.exit("refusing to score Chen: PROTOCOL_own_frozen.md is not committed")
        man = pd.read_csv("data/chen_manifest.csv", dtype={"id": str}); ids = man["id"].tolist()
        f = pd.read_csv("data/fluency_chen.csv", dtype={"id": str}).drop_duplicates("id").set_index("id")
        if "text" in mods:
            t = np.load(f"data/textemb_{a.chen_text}.npz", allow_pickle=True); tix = {i: k for k, i in enumerate(t["ids"])}
            Tm = t["x"][[tix[i] for i in ids]]
        else:
            Tm = np.zeros((len(ids), tr["T"].shape[1]), "float32")
        D = dict(ids=ids, A=np.stack([np.load(f"{FEATS}/chen/{i}.npz")["x"] for i in ids]).astype("float32"),
                 F=(((flu_matrix(f.loc[ids].reset_index()) - mu) / sd).clip(-5, 5)).astype("float32"),
                 T=Tm, y=man["score"].to_numpy("float32"))
        p = ens(D); pd.DataFrame({"id": ids, "score": D["y"], "scale": "ielts", "pred_si": p}).to_csv(f"results/own/pred_{a.name}_chen.csv", index=False)
        print("Chen Spearman", spearmanr(D["y"], p).correlation)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--name", required=True); ap.add_argument("--mods", default="audio,flu,text")
    ap.add_argument("--seeds", type=int, default=5); ap.add_argument("--lr", type=float, default=3e-4); ap.add_argument("--hidden", type=int, default=256)
    ap.add_argument("--dropout", type=float, default=0.3); ap.add_argument("--moddrop", type=float, default=0.15)
    ap.add_argument("--intensive", action="store_true"); ap.add_argument("--feats", default=FEATS); ap.add_argument("--predict", choices=["chen"]); ap.add_argument("--chen-text", default="chen")
    main(ap.parse_args())
