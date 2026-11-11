#!/usr/bin/env python3
"""Frozen MiniLM sentence embeddings of ASR transcripts (mean over 256-token chunks, L2-normalised) -> data/textemb_<name>.npz (local only).

  .venv/bin/python scripts/text_embed.py --kind si          # all S&I responses (train/dev/eval)
  .venv/bin/python scripts/text_embed.py --kind chen        # refused until PROTOCOL_own_frozen.md is committed
  .venv/bin/python scripts/text_embed.py --kind chen --asr data/asr_chen_small_noexam.csv --name chen_noexam
"""
import argparse, os, subprocess, sys
import numpy as np, pandas as pd, torch
from huggingface_hub import snapshot_download


def embed(texts, bs=32, chunk=256):
    from transformers import AutoModel, AutoTokenizer
    p = "data/minilm"  # local copy of sentence-transformers/all-MiniLM-L6-v2
    tok, mod = AutoTokenizer.from_pretrained(p), AutoModel.from_pretrained(p).eval()
    out = []
    for t in texts:
        ids = tok(str(t), add_special_tokens=False)["input_ids"] or [tok.unk_token_id]
        pieces = [ids[i:i + chunk] for i in range(0, len(ids), chunk)][:8]
        vs = []
        for i in range(0, len(pieces), bs):
            b = [[tok.cls_token_id] + x + [tok.sep_token_id] for x in pieces[i:i + bs]]
            L = max(map(len, b))
            ii = torch.tensor([x + [0] * (L - len(x)) for x in b]); am = torch.tensor([[1] * len(x) + [0] * (L - len(x)) for x in b])
            with torch.no_grad():
                h = mod(input_ids=ii, attention_mask=am).last_hidden_state
            vs.append(((h * am[..., None]).sum(1) / am.sum(1, keepdim=True)).numpy())
        v = np.concatenate(vs).mean(0)
        out.append(v / (np.linalg.norm(v) + 1e-9))
    return np.stack(out).astype("float32")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--kind", choices=["si", "chen"], required=True)
    ap.add_argument("--asr"); ap.add_argument("--name")
    a = ap.parse_args()
    if a.kind == "chen":
        if subprocess.run(["git", "ls-files", "--error-unmatch", "PROTOCOL_own_frozen.md"], capture_output=True).returncode != 0:
            sys.exit("refusing to run on Chen: PROTOCOL_own_frozen.md is not committed")
        d = pd.read_csv(a.asr or "data/asr_chen_small.csv", dtype={"id": str})
    else:
        d = pd.read_csv("data/asr_si_parts.csv", usecols=["id", "transcript_asr"], dtype={"id": str})
        m = pd.read_csv("data/si_manifest.csv", dtype={"id": str}); d = d[d["id"].isin(m["id"])]
    d["transcript_asr"] = d["transcript_asr"].fillna("")
    name = a.name or a.kind
    E = embed(d["transcript_asr"].tolist())
    np.savez(f"data/textemb_{name}.npz", ids=d["id"].to_numpy(), x=E)
    print(name, E.shape)
