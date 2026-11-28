#!/usr/bin/env python3
"""oe-R3-headline (PROTOCOL_pronunciation_frozen.md sec. 7b): S&I-dev stacks T+W+F vs T+W+F+P on OpenEnded, scored once.
T = Qwen on OE small-ASR (results/kaggle/pred_oe.csv, blind manifest). Descriptive: T alone. -> results/pron/oe_r3.json"""
import json, os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(__file__))
from fusion import FLUENCY_COLS
from pron_fusion import P_COLS
from pron_eval_oe_chen import heads_on, audio_models, boot, OE, FEATS, si_dev, stack_pred, show

h = pd.read_csv(f"{OE}/human_test.csv"); h["id"] = h.wavname.str[:-4]; h["score"] = h[["Accuracy", "Fluency", "Prosody"]].mean(1)
m = pd.read_csv(f"{OE}/meta_data.csv"); m["id"] = m.wavname.str[:-4]
t = pd.read_csv("results/kaggle/pred_oe.csv", dtype={"id": str})[["id", "pred_si"]].rename(columns={"pred_si": "text"})
oe = h[["id", "score"]].merge(m[["id", "user_id"]], on="id").merge(t, on="id").merge(heads_on(os.path.expanduser("~/sandi-pron/oe_gop")), on="id")
oe = oe.merge(pd.read_csv("data/fluency_oe.csv", dtype={"id": str})[["id", *FLUENCY_COLS]], on="id").dropna()
oe["audio"] = audio_models()(np.stack([np.load(f"{FEATS}/oe/{i}.npz")["x"] for i in oe.id]).astype("float32"))
dev = si_dev()
twf = ["text", "audio", *FLUENCY_COLS]
y, g = oe.score.to_numpy(), oe.user_id.astype(str).to_numpy()
print(f"n={len(oe)} speakers={oe.user_id.nunique()}")
r = boot(y, {"T+W+F": stack_pred(dev, oe, twf), "T+W+F+P": stack_pred(dev, oe, twf + P_COLS)}, g, ref="T+W+F")
show("oe-R3-headline", r)
d = boot(y, {"T alone (Qwen raw)": oe.text.to_numpy(), "W+F+P": stack_pred(dev, oe, ["audio", *FLUENCY_COLS, *P_COLS])}, g, ref="W+F+P")
show("descriptive", d)
json.dump({"n": len(oe), "R3": r, "descriptive": d}, open("results/pron/oe_r3.json", "w"), indent=1)
