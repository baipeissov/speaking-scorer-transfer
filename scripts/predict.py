"""Score a manifest with the trained adapter.

    python scripts/predict.py --manifest data/si_manifest.csv --split eval \
        --asr data/asr_si.csv --adapter runs/qwen3b/adapter --out results/pred_si_eval.csv
    python scripts/predict.py --manifest data/chen_manifest.csv --split test \
        --asr data/asr_chen.csv --adapter runs/qwen3b/adapter --out results/pred_chen.csv
    # same, but on the corpus's manual transcripts (ASR-vs-scoring error check):
    ... --use-manual --out results/pred_chen_manual.csv

Prediction = probability-weighted score over the half-point grid 2.0..5.5
(more stable than parsing one greedy sample); the greedy JSON is kept too.
"""
import argparse
import json
import os
import re

import numpy as np
import pandas as pd
import torch

from train_qwen import build_prompt

GRID = [x / 2 for x in range(4, 12)]  # 2.0 .. 5.5 (S&I part scores)


def main(a):
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    m = pd.read_csv(a.manifest, dtype={"id": str})
    m = m[m["split"] == a.split]
    if a.use_manual:
        m = m[m["transcript_manual"].fillna("").str.strip() != ""].copy()
        m["text"] = m["transcript_manual"]
    else:
        m = m.merge(pd.read_csv(a.asr, dtype={"id": str}), on="id")
        m["text"] = m["transcript_asr"].fillna("")
    print(f"scoring {len(m)} rows")

    cfg = json.load(open(os.path.join(a.adapter, "adapter_config.json")))
    tok = AutoTokenizer.from_pretrained(a.adapter)
    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                             bnb_4bit_compute_dtype=torch.float16)
    base = AutoModelForCausalLM.from_pretrained(cfg["base_model_name_or_path"],
                                                quantization_config=bnb, device_map="auto")
    model = PeftModel.from_pretrained(base, a.adapter).eval()

    cand = [tok(json.dumps({"score": g}), add_special_tokens=False)["input_ids"] for g in GRID]
    rows = []
    for r in m.itertuples():
        t_ids = tok(r.text, add_special_tokens=False)["input_ids"][: a.max_transcript_tokens]
        prompt_ids = tok(build_prompt(tok, tok.decode(t_ids)), add_special_tokens=False)["input_ids"]
        logps = []
        with torch.no_grad():
            for c in cand:  # log p(candidate | prompt)
                ids = torch.tensor([prompt_ids + c], device=model.device)
                lp = torch.log_softmax(model(ids).logits[0, len(prompt_ids) - 1:-1].float(), -1)
                logps.append(lp[torch.arange(len(c)), torch.tensor(c)].sum().item())
        p = np.exp(np.array(logps) - max(logps)); p /= p.sum()
        expected = float((p * np.array(GRID)).sum())
        rows.append({"id": r.id, "score": r.score, "scale": r.scale,
                     "pred_si": expected, "pred_si_argmax": GRID[int(p.argmax())]})
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    out = pd.DataFrame(rows)
    out.to_csv(a.out, index=False)
    print(f"wrote {a.out}")
    if a.overall:  # overall per test = mean of the four part expectations (S&I definition)
        out = out.merge(m[["id", "test_id", "part", "overall"]], on="id")
        g = out.groupby("test_id")
        ov = g.agg(n_parts=("part", "nunique"), pred_si=("pred_si", "mean"), score=("overall", "first")).reset_index()
        ov = ov[ov["n_parts"] == 4].rename(columns={"test_id": "id"})
        ov["scale"] = "si"
        path = a.out.replace(".csv", "_overall.csv")
        ov[["id", "score", "scale", "pred_si"]].to_csv(path, index=False)
        print(f"wrote {path} ({len(ov)} tests with all 4 parts)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--split", required=True)
    ap.add_argument("--asr")
    ap.add_argument("--adapter", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--use-manual", action="store_true")
    ap.add_argument("--overall", action="store_true",
                    help="also write <out>_overall.csv: per-test mean of the 4 part predictions (needs test_id, part, overall columns)")
    ap.add_argument("--max-transcript-tokens", type=int, default=900)
    main(ap.parse_args())
