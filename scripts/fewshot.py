#!/usr/bin/env python3
"""PROTOCOL_fewshot_frozen.md: few-shot adaptation of the final linear stack (S&I components frozen).
ICNALE (948 learners, speaker means), OpenEnded (1000 responses, grouped by user_id), Chen LOO (descriptive).
-> results/fewshot/fewshot.json, paper/fewshot_curve.pdf"""
import json, os, subprocess, sys
import numpy as np, pandas as pd
from scipy.stats import spearmanr
from sklearn.linear_model import RidgeCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
sys.path.insert(0, os.path.dirname(__file__))
from fusion import FLUENCY_COLS, frame, fit_stack
from pron_fusion import P_COLS
from pron_eval_oe_chen import heads_on
from large_eval_heads import ens

if subprocess.run(["git", "ls-files", "--error-unmatch", "PROTOCOL_fewshot_frozen.md"], capture_output=True).returncode:
    sys.exit("refusing: protocol not committed")
FEAT = ["text", "audio", *FLUENCY_COLS, *P_COLS]
KS, NDRAW, ALPHAS = [10, 25, 50, 100, 200, 400], 200, np.logspace(-3, 3, 13)

dev = frame("results/kaggle/pred_si_dev.csv", "results/audio/pred_audio_large60_dev.csv", "data/fluency_dev.csv")
dev = dev.merge(pd.read_csv("data/pron/pron_si_dev.csv", dtype={"id": str}), on="id")
Zmodel = fit_stack(dev[FEAT].to_numpy(), dev["score"].to_numpy())


def audio(ids, s):
    return ens("large60", np.stack([np.load(f"data/audio_feats/large_cap60/{s}/{i}.npz")["x"] for i in ids]).astype("float32"))


def recs(pred, flu, gop, s):
    r = pd.read_csv(pred, dtype={"id": str})[["id", "pred_si"]].rename(columns={"pred_si": "text"})
    r = r.merge(pd.read_csv(flu, dtype={"id": str})[["id", *FLUENCY_COLS]], on="id")
    r = r.merge(heads_on(os.path.expanduser(gop)), on="id").dropna().reset_index(drop=True)
    r["audio"] = audio(r.id, s)
    return r


# ICNALE: speaker means, labels as in icnale_eval.py
H = os.path.expanduser("~/icnale")
r = recs("results/kaggle/pred_icnale.csv", "data/fluency_icnale.csv", "~/sandi-pron/icnale_gop", "icnale")
r["speaker_id"] = r.id.str.rsplit("_", n=1).str[0]
lab = pd.read_csv(f"{H}/manifest/labels/levels.csv", dtype=str)
ic = r.groupby("speaker_id")[FEAT].mean().reset_index().merge(lab, on="speaker_id")
ic = ic[(ic.is_native == "0") & (ic.level != "CONFLICT")].reset_index(drop=True)
ic["y"], ic["g"] = ic.level_code.astype(float), ic.speaker_id

# OpenEnded
OE = os.path.expanduser("~/openended/openended_data/csv")
h = pd.read_csv(f"{OE}/human_test.csv"); h["id"] = h.wavname.str[:-4]; h["y"] = h[["Accuracy", "Fluency", "Prosody"]].mean(1)
m = pd.read_csv(f"{OE}/meta_data.csv"); m["id"] = m.wavname.str[:-4]
oe = recs("results/kaggle/pred_oe.csv", "data/fluency_oe.csv", "~/sandi-pron/oe_gop", "oe")
oe = oe.merge(h[["id", "y"]], on="id").merge(m[["id", "user_id"]], on="id").reset_index(drop=True)
oe["g"] = oe.user_id.astype(str)


def fitpred(Xtr, ytr, Xte):
    return make_pipeline(StandardScaler(), RidgeCV(alphas=ALPHAS)).fit(Xtr, ytr).predict(Xte)


def curve(df, name):
    X, y, g = df[FEAT].to_numpy(), df.y.to_numpy(), df.g.to_numpy()
    z = Zmodel.predict(X)
    XB = np.column_stack([X, z])
    users = np.unique(g)
    rng = np.random.default_rng(0)
    out = {"n": len(df), "groups": len(users), "zero_shot_full": float(spearmanr(y, z).correlation), "k": {}}
    for k in KS:
        R = {m: [] for m in ("Z", "A", "B", "A-Z", "B-Z")}
        for _ in range(NDRAW):
            tr = np.zeros(len(df), bool)
            for u in rng.permutation(users):
                tr |= g == u
                if tr.sum() >= k:
                    break
            te = ~tr
            if np.unique(y[tr]).size < 2:  # constant labels: ridge cannot learn; count as Z
                a = b = z[te]
            else:
                a, b = fitpred(X[tr], y[tr], X[te]), fitpred(XB[tr], y[tr], XB[te])
            s = {"Z": spearmanr(y[te], z[te]).correlation, "A": spearmanr(y[te], a).correlation,
                 "B": spearmanr(y[te], b).correlation}
            for m_ in ("Z", "A", "B"):
                R[m_].append(s[m_])
            R["A-Z"].append(s["A"] - s["Z"]); R["B-Z"].append(s["B"] - s["Z"])
        pc = lambda v: [float(np.percentile(v, 2.5)), float(np.median(v)), float(np.percentile(v, 97.5))]
        res = {m_: pc(v) for m_, v in R.items()}
        for d in ("A-Z", "B-Z"):
            lo, _, hi = res[d]
            res[d + "_verdict"] = "better" if lo > 0 else "worse" if hi < 0 else "comparable"
        res["share_B_gt_Z"] = float(np.mean(np.array(R["B-Z"]) > 0))
        out["k"][k] = res
        print(f"{name} k={k:3d}  Z {res['Z'][1]:.3f}  A {res['A'][1]:.3f}  B {res['B'][1]:.3f}  "
              f"B-Z {res['B-Z'][1]:+.3f} [{res['B-Z'][0]:+.3f}, {res['B-Z'][2]:+.3f}] {res['B-Z_verdict']}  "
              f"A-Z {res['A-Z'][1]:+.3f} {res['A-Z_verdict']}")
    better = [k for k in KS if out["k"][k]["B-Z_verdict"] == "better"]
    out["k_star_B"] = better[0] if better else None
    return out


res = {"ICNALE": curve(ic, "ICNALE"), "OpenEnded": curve(oe, "OE")}

# Chen: leave-one-out, descriptive
c = pd.read_csv("results/kaggle/pred_chen.csv", dtype={"id": str})[["id", "pred_si"]].rename(columns={"pred_si": "text"})
c = c.merge(pd.read_csv("data/fluency_chen.csv", dtype={"id": str})[["id", *FLUENCY_COLS]], on="id")
c = c.merge(heads_on(os.path.expanduser("~/sandi-pron/chen_gop")), on="id").dropna().reset_index(drop=True)
c["audio"] = audio(c.id, "chen")
c = c.merge(pd.read_csv("data/chen_manifest.csv", dtype={"id": str})[["id", "score"]], on="id")
Xc, yc = c[FEAT].to_numpy(), c.score.to_numpy()
zc = Zmodel.predict(Xc); XBc = np.column_stack([Xc, zc])
loo = np.array([fitpred(np.delete(XBc, i, 0), np.delete(yc, i), XBc[i:i + 1])[0] for i in range(len(c))])
res["Chen_LOO"] = {"n": len(c), "Z": float(spearmanr(yc, zc).correlation), "B_loo": float(spearmanr(yc, loo).correlation)}
print("Chen LOO", res["Chen_LOO"])
os.makedirs("results/fewshot", exist_ok=True)
json.dump(res, open("results/fewshot/fewshot.json", "w"), indent=1)
