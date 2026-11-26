#!/usr/bin/env python3
"""Pre-registered OpenEnded (R1, R2) and Chen (R1-R3) pronunciation runs (PROTOCOL_pronunciation_frozen.md sec. 7, 7b). Each scored once.

OpenEnded target = mean of averaged Accuracy, Fluency, Prosody (human_test.csv). Bootstrap resamples speakers (user_id).
Chen: one recording per speaker, so a plain paired bootstrap. Stacks are fitted on S&I dev only (as pron_fusion.py).
Writes results/pron/oe_runs.json, results/pron/chen_runs.json (local only).

    .venv/bin/python scripts/pron_eval_oe_chen.py
"""
import json
import os
import pickle
import subprocess
import sys

import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr

sys.path.insert(0, os.path.dirname(__file__))
from fusion import FLUENCY_COLS, fit_stack, frame  # noqa: E402
from pron_fusion import P_COLS  # noqa: E402
from train_audio_head import AudioHead, predict  # noqa: E402

OE = os.path.expanduser("~/openended/openended_data/csv")
HEADS = os.path.expanduser("~/sandi-pron/heads.pkl")
FEATS = "data/audio_feats/base-plus_cap60"
N_BOOT = 2000


def heads_on(gop_dir):
    X = np.load(f"{gop_dir}/features.npy")
    f = pd.DataFrame(X, columns=json.load(open(f"{gop_dir}/feature_names.json")))
    f["id"] = [l.strip() for l in open(f"{gop_dir}/ids.txt")]
    h = pickle.load(open(HEADS, "rb"))
    f = f[f["n_phones"] > 0].dropna(subset=h["features"])
    for t, (kind, models) in h["heads"].items():
        f[f"P_{t}"] = np.mean([m.predict(f[h["features"]]) for m in models], 0)
    return f[["id", *P_COLS]]


def audio_models():
    ms = []
    for s in range(3):
        sd = torch.load(f"results/audio/head_final_s{s}.pt", map_location="cpu")
        L1, D2, hid = sd["layer_w"].shape[0], sd["net.1.weight"].shape[1], sd["net.1.weight"].shape[0]
        m = AudioHead(L1, D2 // 2, hidden=hid)
        m.load_state_dict(sd)
        ms.append(m)
    return lambda X: np.mean([predict(m, X) for m in ms], 0)


def boot(y, preds, groups, ref=None, seed=0):
    """Spearman CI per prediction and (if ref) paired difference CI vs ref, resampling groups."""
    rng = np.random.default_rng(seed)
    g = {k: np.flatnonzero(groups == k) for k in np.unique(groups)}
    keys = list(g)
    r = {k: [] for k in preds}
    for _ in range(N_BOOT):
        i = np.concatenate([g[k] for k in rng.choice(keys, len(keys))])
        for k, p in preds.items():
            r[k].append(spearmanr(y[i], p[i]).correlation)
    ci = lambda v: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]
    out = {k: {"spearman": float(spearmanr(y, p).correlation), "ci95": ci(v)} for k, (p, v) in
           ((k, (preds[k], r[k])) for k in preds)}
    if ref:
        for k in preds:
            if k != ref:
                d = np.array(r[k]) - np.array(r[ref])
                c = ci(d)
                out[k]["diff_vs_" + ref] = {"diff": out[k]["spearman"] - out[ref]["spearman"], "ci95": c,
                                            "verdict": "better" if c[0] > 0 else "worse" if c[1] < 0 else "comparable"}
    return out


def si_dev():
    dev = frame("results/kaggle/pred_si_dev.csv", "results/audio/pred_audio_final_dev.csv", "data/fluency_dev.csv")
    return dev.merge(pd.read_csv("data/pron/pron_si_dev.csv", dtype={"id": str}), on="id")


def stack_pred(dev, te, cols):
    return fit_stack(dev[cols].to_numpy(), dev["score"].to_numpy()).predict(te[cols].to_numpy())


def show(title, res):
    print(title)
    for k, v in res.items():
        s = f"  {k:28s} {v['spearman']:.3f} [{v['ci95'][0]:.3f}, {v['ci95'][1]:.3f}]"
        for dk, dv in v.items():
            if dk.startswith("diff"):
                s += f"   {dk}: {dv['diff']:+.3f} [{dv['ci95'][0]:+.3f}, {dv['ci95'][1]:+.3f}] -> {dv['verdict']}"
        print(s)


def main():
    if subprocess.run(["git", "ls-files", "--error-unmatch", "PROTOCOL_pronunciation_frozen.md"], capture_output=True).returncode:
        sys.exit("refusing: PROTOCOL_pronunciation_frozen.md not committed")
    ens = audio_models()
    # sanity: reloaded heads reproduce the saved Chen audio predictions (no labels involved)
    man = pd.read_csv("data/chen_manifest.csv", dtype={"id": str})
    Xc = np.stack([np.load(f"{FEATS}/chen/{i}.npz")["x"] for i in man["id"]]).astype("float32")
    saved = pd.read_csv("results/audio/pred_audio_final_chen.csv", dtype={"id": str}).set_index("id").loc[man["id"], "pred_si"]
    assert np.allclose(ens(Xc), saved.to_numpy(), atol=1e-4), "audio heads do not reproduce saved predictions"
    dev = si_dev()
    print(f"S&I dev rows for stacks: {len(dev)}")

    # ---------- OpenEnded ----------
    h = pd.read_csv(f"{OE}/human_test.csv")
    h["id"] = h["wavname"].str.replace(".wav", "", regex=False)
    h["score"] = h[["Accuracy", "Fluency", "Prosody"]].mean(1)
    meta = pd.read_csv(f"{OE}/meta_data.csv")
    meta["id"] = meta["wavname"].str.replace(".wav", "", regex=False)
    oe = h[["id", "score"]].merge(meta[["id", "user_id"]], on="id")
    oe = oe.merge(heads_on(os.path.expanduser("~/sandi-pron/oe_gop")), on="id")
    ids = oe["id"].tolist()
    Xo = np.stack([np.load(f"{FEATS}/oe/{i}.npz")["x"] for i in ids]).astype("float32")
    oe["audio"] = ens(Xo)
    oe = oe.merge(pd.read_csv("data/fluency_oe.csv", dtype={"id": str})[["id", *FLUENCY_COLS]], on="id").dropna()
    print(f"OpenEnded rows with all inputs: {len(oe)}, speakers {oe.user_id.nunique()}")
    y, grp = oe["score"].to_numpy(), oe["user_id"].astype(str).to_numpy()
    r1 = boot(y, {"P alone (mean acc/flu/pros)": oe[["P_accuracy", "P_fluency", "P_prosodic"]].mean(1).to_numpy()}, grp)
    show("oe-R1-pron-alone", r1)
    wf = ["audio", *FLUENCY_COLS]
    r2 = boot(y, {"W+F": stack_pred(dev, oe, wf), "W+F+P": stack_pred(dev, oe, wf + P_COLS),
                  "W alone (raw head)": oe["audio"].to_numpy()}, grp, ref="W+F")
    show("oe-R2-audio", r2)
    os.makedirs("results/pron", exist_ok=True)
    json.dump({"n": len(oe), "speakers": int(oe.user_id.nunique()), "R1": r1, "R2": r2},
              open("results/pron/oe_runs.json", "w"), indent=1)

    # ---------- Chen ----------
    ch = frame("results/kaggle/pred_chen.csv", "results/audio/pred_audio_final_chen.csv", "data/fluency_chen.csv")
    ch = ch.merge(heads_on(os.path.expanduser("~/sandi-pron/chen_gop")), on="id")
    print(f"Chen rows with all inputs: {len(ch)}")
    y, grp = ch["score"].to_numpy(), ch["id"].to_numpy()
    twf = ["text", "audio", *FLUENCY_COLS]
    c1 = boot(y, {"T+W+F": stack_pred(dev, ch, twf), "T+W+F+P": stack_pred(dev, ch, twf + P_COLS)}, grp, ref="T+W+F")
    show("chen-pron-R1-headline", c1)
    c23 = boot(y, {"Qwen": ch["text"].to_numpy(), "P alone": stack_pred(dev, ch, P_COLS),
                   "T+P": stack_pred(dev, ch, ["text", *P_COLS])}, grp, ref="Qwen")
    show("chen-pron-R2-alone / R3-text-pron", c23)
    json.dump({"n": len(ch), "R1": c1, "R2_R3": c23}, open("results/pron/chen_runs.json", "w"), indent=1)


if __name__ == "__main__":
    main()
