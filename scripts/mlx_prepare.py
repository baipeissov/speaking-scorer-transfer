#!/usr/bin/env python3
"""Build mlx-lm LoRA data from the part-level manifest + part-level ASR (S&I only).

  python scripts/mlx_prepare.py --n-train 0          # all train responses
  python scripts/mlx_prepare.py --n-train 5000       # random subset (seed 0)
Writes data/mlx/train.jsonl and valid.jsonl (fixed 300-response dev sample, seed 0).
Contains licensed transcripts: keep local, never share.
"""
import argparse, json, os, random
import pandas as pd
from mlx_common import messages

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
ap = argparse.ArgumentParser()
ap.add_argument("--manifest", default=f"{ROOT}/data/si_manifest.csv")
ap.add_argument("--asr", default=f"{ROOT}/data/asr_si_parts.csv")
ap.add_argument("--out", default=f"{ROOT}/data/mlx")
ap.add_argument("--n-train", type=int, default=0)
ap.add_argument("--n-valid", type=int, default=300)
a = ap.parse_args()

m = pd.read_csv(a.manifest, dtype={"id": str}).merge(pd.read_csv(a.asr, dtype={"id": str})[["id", "transcript_asr"]], on="id")


def rows(df):
    return [{"messages": messages(t) + [{"role": "assistant", "content": json.dumps({"score": float(s)})}]}
            for t, s in zip(df["transcript_asr"], df["score"])]


tr = m[m["split"] == "train"].sample(frac=1, random_state=0)
if a.n_train:
    tr = tr.head(a.n_train)
va = m[m["split"] == "dev"].sample(n=a.n_valid, random_state=0)
os.makedirs(a.out, exist_ok=True)
for name, df in (("train", tr), ("valid", va)):
    with open(f"{a.out}/{name}.jsonl", "w") as f:
        for r in rows(df):
            f.write(json.dumps(r) + "\n")
    print(name, len(df))
va[["id"]].to_csv(f"{a.out}/valid_ids.csv", index=False)
