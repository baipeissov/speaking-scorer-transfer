#!/usr/bin/env python3
"""Run the S&I Challenge BERT SLA graders (one per part) on ASR transcripts. Raw (uncalibrated) outputs.

  .venv/bin/python scripts/predict_bert.py --models ../sandi-models-dl/sla --asr data/asr_si_parts.csv \
      --ref results/kaggle/pred_si_eval.csv --name si_eval --out results/bert
  .venv/bin/python scripts/predict_bert.py --models ../sandi-models-dl/sla --asr data/asr_chen_small.csv \
      --ref results/kaggle/pred_chen.csv --name chen --out results/bert

--ref supplies the ids, human scores and scale (same rows as our Qwen predictions).
S&I ids (SI..-P<k>): the matching bert-P<k>.th scores the response (pred_si).
Chen ids: S&I part models have no IELTS-part counterpart, so all four run on every recording;
pred_si = mean of the four, pred_P1..pred_P5 kept for reference.
Tokenisation as in baseline-pipeline/sla-tools/data_prep_sla.py (bert-base-uncased, truncation at 512);
the transcript is tokenised directly instead of going through a CTM file.
"""
import argparse, os, sys
import pandas as pd
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "baseline-pipeline", "sla-tools"))
from models import BERTGrader  # noqa: E402
from transformers import BertTokenizer  # noqa: E402

PARTS = ["P1", "P3", "P4", "P5"]


def load(path, device):
    m = BERTGrader()
    r = m.load_state_dict(torch.load(path, map_location="cpu"), strict=False)
    if r.missing_keys:
        raise RuntimeError(f"{path}: missing keys {r.missing_keys}")
    if r.unexpected_keys:
        print(f"  note: ignored unexpected keys {r.unexpected_keys}")
    return m.to(device).eval()


@torch.no_grad()
def score(model, tok, texts, device, bs=8):
    out = []
    for i in range(0, len(texts), bs):
        enc = tok(texts[i:i + bs], padding=True, truncation=True, return_tensors="pt")
        out += model(enc["input_ids"].to(device), enc["attention_mask"].to(device)).tolist()
    return out


def main(a):
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print("device", device)
    ref = pd.read_csv(a.ref, usecols=["id", "score", "scale"], dtype={"id": str})
    asr = pd.read_csv(a.asr, usecols=["id", "transcript_asr"], dtype={"id": str}).set_index("id")["transcript_asr"].fillna("")
    texts = [asr[i] for i in ref["id"]]  # KeyError here = id without ASR; should not happen for the ref rows
    tok = BertTokenizer.from_pretrained("bert-base-uncased")
    chen = a.name.startswith("chen")
    preds = {}
    for p in PARTS:
        if not chen:
            idx = [j for j, i in enumerate(ref["id"]) if i.endswith("-" + p)]
            if not idx:
                continue
        else:
            idx = list(range(len(ref)))
        print(f"{p}: {len(idx)} responses", flush=True)
        model = load(os.path.join(a.models, f"bert-{p}.th"), device)
        preds[p] = dict(zip(idx, score(model, tok, [texts[j] for j in idx], device)))
        del model
    out = ref.copy()
    if chen:
        for p in PARTS:
            out[f"pred_{p}"] = [preds[p][j] for j in range(len(ref))]
        out["pred_si"] = out[[f"pred_{p}" for p in PARTS]].mean(axis=1)
    else:
        out["pred_si"] = [preds[i[-2:]][j] for j, i in enumerate(ref["id"])]
    os.makedirs(a.out, exist_ok=True)
    path = os.path.join(a.out, f"pred_bert_{a.name}.csv")
    out.to_csv(path, index=False)
    print("wrote", path, len(out), "rows")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", required=True, help="dir with bert-P1.th, bert-P3.th, bert-P4.th, bert-P5.th")
    ap.add_argument("--asr", required=True)
    ap.add_argument("--ref", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--out", default="results/bert")
    main(ap.parse_args())
