"""Open model (PROTOCOL_open_model_frozen.md): shared definitions for training and prediction.

The model object is plain Python + numpy + sklearn (pickled); the W heads are stored as numpy state dicts and rebuilt with
scripts/train_audio_head.py: AudioHead, so the pickle does not depend on torch internals.
"""
import os, sys
import numpy as np
import pandas as pd


def add_repo(repo):
    repo = os.path.abspath(os.path.expanduser(repo))
    for p in (f"{repo}/scripts", f"{repo}/src"):
        if p not in sys.path:
            sys.path.insert(0, p)
    return repo


# fixed by the protocol (copied from scripts/fusion.py FLUENCY_COLS and src/pron/gop.py FEATURE_NAMES minus n_phones, n_frames)
FLU_COLS = ["speech_ratio", "pauses_per_s", "mean_pause", "long_pause_ratio", "speech_rate", "articulation_rate", "filler_rate",
            "repeat_ratio"]
GOP_DROP = {"n_phones", "n_frames"}
TARGETS = ["total", "accuracy", "fluency", "prosodic"]
VARIANTS = {"W": ["W"], "F": ["F"], "P": ["P"], "W+F": ["W", "F"], "W+F+P": ["W", "F", "P"]}
PRIMARY = "W+F+P"


def load_gop(d):
    """features.npy + ids.txt + feature_names.json (src/pron/extract.py output) -> DataFrame indexed by id."""
    import json
    X = np.load(f"{d}/features.npy")
    ids = [l.strip() for l in open(f"{d}/ids.txt") if l.strip()]
    names = json.load(open(f"{d}/feature_names.json"))
    return pd.DataFrame(X, index=ids, columns=names)[[n for n in names if n not in GOP_DROP]]


def w_predict(states, X, repo):
    """Average of the seed heads on W statistics X [n, 2, 25, 1024]."""
    import torch
    add_repo(repo)
    from train_audio_head import AudioHead, predict
    out = []
    for st in states:
        h = AudioHead(X.shape[2], X.shape[3], hidden=st["_hidden"])
        h.load_state_dict({k: torch.from_numpy(v) for k, v in st.items() if not k.startswith("_")})
        out.append(predict(h, X))
    return np.mean(out, 0)


def predict_all(model, Xw, F, P, repo):
    """model: dict from train_open.py. Xw: array aligned with F/P rows (DataFrames with the same index).
    Returns a DataFrame: tower outputs, every stack variant per target, and OM-z."""
    out = pd.DataFrame(index=F.index)
    Fm = F[FLU_COLS].astype(float).fillna(pd.Series(model["medians_F"]))
    Pm = P[model["gop_cols"]].astype(float).fillna(pd.Series(model["medians_P"]))
    for t, m in model["targets"].items():
        tw = {"W": w_predict(m["W"], Xw, repo), "F": m["F"].predict(Fm.to_numpy()), "P": m["P"].predict(Pm.to_numpy())}
        for k, v in tw.items():
            out[f"{t}_tower_{k}"] = v
        for v, cols in VARIANTS.items():
            out[f"{t}_{v}"] = m["stacks"][v].predict(np.column_stack([tw[c] for c in cols]))
    z = [(out[f"{t}_{PRIMARY}"] - model["targets"][t]["zB"][0]) / model["targets"][t]["zB"][1] for t in ("accuracy", "fluency", "prosodic")]
    out["omz"] = np.mean(z, 0)
    out.insert(0, "open_total", out[f"total_{PRIMARY}"])
    return out
