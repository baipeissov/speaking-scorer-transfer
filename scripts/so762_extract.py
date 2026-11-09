#!/usr/bin/env python3
"""speechocean762 (OpenSLR 101, CC BY 4.0) -> WavLM-base-plus layer statistics + utterance labels (local).

  .venv/bin/python scripts/so762_extract.py
Output: data/audio_feats/base-plus_cap60/so762_{train,test}/<utt>.npz (same format as extract_wavlm.py) and
data/so762_labels.csv (id,split,accuracy,fluency,prosodic,total,completeness).
"""
import json, os, sys, time
import numpy as np, pandas as pd, torch
sys.path.insert(0, os.path.dirname(__file__))
from audio_common import load_audio
from extract_wavlm import extract_response

R = "data/speechocean762/speechocean762"
OUT = "data/audio_feats/base-plus_cap60"
sc = json.load(open(f"{R}/resource/scores.json"))
rows, items = [], []
for split in ["train", "test"]:
    os.makedirs(f"{OUT}/so762_{split}", exist_ok=True)
    for line in open(f"{R}/{split}/wav.scp"):
        u, p = line.split()
        p = p if os.path.isabs(p) else os.path.join(R, p)
        d = sc[u]
        rows.append({"id": u, "split": split, **{k: d[k] for k in ["accuracy", "fluency", "prosodic", "total", "completeness"]}})
        items.append((split, u, p))
pd.DataFrame(rows).to_csv("data/so762_labels.csv", index=False)
from transformers import WavLMModel
dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
model = WavLMModel.from_pretrained("microsoft/wavlm-base-plus").to(dev).eval()
t0 = time.time(); n = 0
for split, u, p in items:
    f = f"{OUT}/so762_{split}/{u}.npz"
    if os.path.exists(f):
        continue
    x = extract_response(model, [load_audio(p)], cap_s=60)
    np.savez(f + ".tmp.npz", x=x); os.replace(f + ".tmp.npz", f); n += 1
    if n % 500 == 0:
        print(n, f"{time.time() - t0:.0f}s", flush=True)
print("done", n)
