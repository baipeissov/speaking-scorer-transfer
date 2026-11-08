#!/usr/bin/env python3
"""Zero-shot prompted LLM baseline (local MLX, base Qwen2.5-3B-Instruct, no adapter) on Chen, IELTS bands 4.0-9.0.

  .venv/bin/python scripts/predict_llm_zeroshot.py --asr data/asr_chen_small.csv --manifest data/chen_manifest.csv \
      --out results/audio/pred_llmzs_chen.csv

Band = probability-weighted expectation over the 11 half-band values (first digit + '.' + second digit read off the logits, as in
predict_mlx.py). pred_si holds the IELTS band itself (NOT an S&I score): use Spearman only; do not map it with evaluate.py.
Refused until PROTOCOL_audio_frozen.md is committed (the prompt below is part of the pre-registration).
Caveat for the paper: a 3B local model is a weak stand-in for GPT-class graders (Banno et al. 2024 used GPT-4).
"""
import argparse, os, subprocess, sys
import numpy as np
import pandas as pd
import mlx.core as mx
from mlx_lm import load
from mlx_lm.models.cache import make_prompt_cache, trim_prompt_cache

BASE = "mlx-community/Qwen2.5-3B-Instruct-4bit"
MAX_WORDS = 650
GRID = [x / 2 for x in range(8, 19)]  # 4.0 .. 9.0
SYSTEM = (
    "You are an experienced IELTS Speaking examiner. You read an automatic transcript of a candidate's spoken response "
    "(one part of the IELTS Speaking test) and give one overall Speaking band from 4.0 to 9.0 in half-band steps, judging "
    "fluency and coherence, lexical resource, and grammatical range and accuracy (pronunciation cannot be judged from text). "
    'Reply with JSON only, e.g. {"band": 6.5}.'
)


def messages(t):
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": "Transcript:\n" + " ".join(str(t).split()[:MAX_WORDS])}]


def main(a):
    if subprocess.run(["git", "ls-files", "--error-unmatch", "PROTOCOL_audio_frozen.md"], capture_output=True).returncode != 0:
        sys.exit("refusing: PROTOCOL_audio_frozen.md is not committed")
    m = pd.read_csv(a.manifest, dtype={"id": str}).merge(pd.read_csv(a.asr, dtype={"id": str})[["id", "transcript_asr"]], on="id")
    if a.limit:
        m = m.head(a.limit)
    model, tok = load(BASE)
    one = lambda s: tok.encode(s, add_special_tokens=False)[0]
    D = {c: one(c) for c in "0123456789."}
    first, rows = list("456789"), []
    dot = D["."]
    for r in m.itertuples():
        text = tok.apply_chat_template(messages(r.transcript_asr), tokenize=False, add_generation_prompt=True)
        full = tok.encode(text + '{"band": 4.0}', add_special_tokens=False)
        pos = max(i for i, t in enumerate(full) if t == dot)
        pre = full[: pos - 1]
        cache = make_prompt_cache(model)
        lg = model(mx.array([pre]), cache=cache)[0, -1].astype(mx.float32)
        p1 = mx.softmax(lg[mx.array([D[c] for c in first])]).tolist()
        joint = []
        for c, p in zip(first, p1):
            l2 = model(mx.array([[D[c], dot]]), cache=cache)[0, -1].astype(mx.float32)
            p2 = mx.softmax(l2[mx.array([D["0"], D["5"]])]).tolist()
            joint += [p * p2[0]] if c == "9" else [p * p2[0], p * p2[1]]   # 9.5 does not exist
            trim_prompt_cache(cache, 2)
        pr = np.array(joint) / sum(joint)
        rows.append({"id": r.id, "score": r.score, "scale": "ielts", "pred_si": float((pr * np.array(GRID)).sum())})
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    pd.DataFrame(rows).to_csv(a.out, index=False)
    print(f"wrote {a.out} ({len(rows)} rows)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--asr", required=True); ap.add_argument("--manifest", required=True)
    ap.add_argument("--out", required=True); ap.add_argument("--limit", type=int, default=0)
    main(ap.parse_args())
