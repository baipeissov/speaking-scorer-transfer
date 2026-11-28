#!/usr/bin/env python3
"""PROTOCOL_wavlm_large_frozen.md runs L1-L3, each scored once. -> results/audio/large_runs.json"""
import json, os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(__file__))
from fusion import FLUENCY_COLS, fit_stack, frame
from pron_fusion import P_COLS, cluster_boot_diff
from pron_eval_oe_chen import heads_on, audio_models, boot, OE, stack_pred, show
import torch
from train_audio_head import AudioHead, predict

def ens(name, X):
    ms = []
    for s in range(3):
        sd = torch.load(f"results/audio/head_{name}_s{s}.pt", map_location="cpu")
        m = AudioHead(sd["layer_w"].shape[0], sd["net.1.weight"].shape[1] // 2, hidden=sd["net.1.weight"].shape[0]); m.load_state_dict(sd); ms.append(m)
    return np.mean([predict(m, X) for m in ms], 0)

out = {}
# L1 S&I eval
b = pd.read_csv("results/audio/pred_audio_final_eval.csv", dtype={"id": str})[["id", "score", "pred_si"]].rename(columns={"pred_si": "base"})
l = pd.read_csv("results/audio/pred_audio_large60_eval.csv", dtype={"id": str})[["id", "pred_si"]].rename(columns={"pred_si": "large"})
e = b.merge(l, on="id")
from scipy.stats import spearmanr
ci = cluster_boot_diff(e, e.large.to_numpy(), e.base.to_numpy())
d = spearmanr(e.score, e.large).correlation - spearmanr(e.score, e.base).correlation
out["L1"] = {"n": len(e), "base": spearmanr(e.score, e.base).correlation, "large": spearmanr(e.score, e.large).correlation, "diff": d, "ci95": ci,
             "verdict": "better" if ci[0] > 0 else "worse" if ci[1] < 0 else "comparable"}
print("L1 S&I eval", out["L1"])

def dev_frame(name):
    dv = frame("results/kaggle/pred_si_dev.csv", f"results/audio/pred_audio_{name}_dev.csv", "data/fluency_dev.csv")
    return dv.merge(pd.read_csv("data/pron/pron_si_dev.csv", dtype={"id": str}), on="id")
devB, devL = dev_frame("final"), dev_frame("large60")
# L2 OpenEnded
h = pd.read_csv(f"{OE}/human_test.csv"); h["id"] = h.wavname.str[:-4]; h["score"] = h[["Accuracy", "Fluency", "Prosody"]].mean(1)
m = pd.read_csv(f"{OE}/meta_data.csv"); m["id"] = m.wavname.str[:-4]
oe = h[["id", "score"]].merge(m[["id", "user_id"]], on="id").merge(heads_on(os.path.expanduser("~/sandi-pron/oe_gop")), on="id")
oe = oe.merge(pd.read_csv("data/fluency_oe.csv", dtype={"id": str})[["id", *FLUENCY_COLS]], on="id").dropna()
ld = lambda f: np.stack([np.load(f"data/audio_feats/{f}/oe/{i}.npz")["x"] for i in oe.id]).astype("float32")
oe["audio"] = audio_models()(ld("base-plus_cap60")); oeL = oe.copy(); oeL["audio"] = ens("large60", ld("large_cap60"))
cols = ["audio", *FLUENCY_COLS, *P_COLS]
y, g = oe.score.to_numpy(), oe.user_id.astype(str).to_numpy()
r = boot(y, {"W base": oe.audio.to_numpy(), "W large": oeL.audio.to_numpy()}, g, ref="W base")
r.update(boot(y, {"W+F+P base": stack_pred(devB, oe, cols), "W+F+P large": stack_pred(devL, oeL, cols)}, g, ref="W+F+P base"))
show("L2 OpenEnded", r); out["L2"] = r
# L3 Chen
cB = frame("results/kaggle/pred_chen.csv", "results/audio/pred_audio_final_chen.csv", "data/fluency_chen.csv")
cL = frame("results/kaggle/pred_chen.csv", "results/audio/pred_audio_large60_chen.csv", "data/fluency_chen.csv")
twf = ["text", "audio", *FLUENCY_COLS]
y, g = cB.score.to_numpy(), cB.id.to_numpy()
assert (cB.id.to_numpy() == cL.id.to_numpy()).all()
r = boot(y, {"W base": cB.audio.to_numpy(), "W large": cL.audio.to_numpy()}, g, ref="W base")
r.update(boot(y, {"T+W+F base": stack_pred(devB, cB, twf), "T+W+F large": stack_pred(devL, cL, twf)}, g, ref="T+W+F base"))
show("L3 Chen", r); out["L3"] = r
json.dump(out, open("results/audio/large_runs.json", "w"), indent=1, default=float)
