#!/usr/bin/env python3
"""Per-response WavLM statistics: mean and std of each layer's frame features (resumable, local only).

  .venv/bin/python scripts/extract_wavlm.py --kind si --split dev
  .venv/bin/python scripts/extract_wavlm.py --kind si --split train --limit 4000
  .venv/bin/python scripts/extract_wavlm.py --kind chen          # refused until PROTOCOL_audio_frozen.md is committed

Output: data/audio_feats/<name>/<id>.npz with x = float16 [2, L+1, D] (row 0 = mean, row 1 = std over all frames of the
response, all layers incl. the CNN-projection layer 0). S&I responses = all question files of a part (sorted by file_id) pooled.
Audio is read in CHUNK_S windows (batch 1, no padding); audio beyond CAP_S per response is ignored; a trailing remainder
shorter than 0.25 s is dropped unless it is the only chunk of the file. A response with any missing/unreadable file is
skipped whole (ids in logs/extract_skipped.txt). S&I-derived output: keep local, git-ignored, delete after the study.
"""
import argparse, os, subprocess, sys, time
import numpy as np
import pandas as pd
import torch

sys.path.insert(0, os.path.dirname(__file__))
from audio_common import CAP_S, CHUNK_S, SR, load_audio  # noqa: E402

MIN_SAMPLES = 1600           # pad shorter chunks so the CNN front end has input
MIN_TAIL = SR // 4           # drop a trailing remainder shorter than this


def normalise(x: np.ndarray) -> np.ndarray:
    """Zero-mean unit-variance, as the WavLM feature extractor does."""
    x = x.astype("float32")
    return (x - x.mean()) / np.sqrt(x.var() + 1e-7)


@torch.inference_mode()
def extract_response(model, wavs, chunk_s=CHUNK_S, cap_s=CAP_S) -> np.ndarray:
    dev = next(model.parameters()).device
    budget = int(cap_s * SR)
    n, s, ss = 0, None, None
    for w in wavs:
        w = np.asarray(w, dtype="float32")[:budget]
        budget -= len(w)
        step = int(chunk_s * SR)
        for i in range(0, max(len(w), 1), step):
            c = w[i:i + step]
            if i > 0 and len(c) < MIN_TAIL:
                continue
            if len(c) < MIN_SAMPLES:
                c = np.pad(c, (0, MIN_SAMPLES - len(c)))
            hs = model(torch.from_numpy(normalise(c))[None].to(dev), output_hidden_states=True).hidden_states
            h = torch.stack(hs)[:, 0].float().cpu()          # [L+1, T, D]
            n += h.shape[1]
            s = h.sum(1) if s is None else s + h.sum(1)
            ss = (h ** 2).sum(1) if ss is None else ss + (h ** 2).sum(1)
        if budget <= 0:
            break
    if n == 0:
        L1, D = len(model.encoder.layers) + 1, model.config.hidden_size
        return np.zeros((2, L1, D), dtype="float16")
    mean = s / n
    std = (ss / n - mean ** 2).clamp(min=0).sqrt()
    return torch.stack([mean, std]).numpy().astype("float16")


def si_responses(split: str):
    man = pd.read_csv("data/si_manifest.csv", dtype={"id": str})
    man = man[man["split"] == split]
    files = pd.read_csv("data/si_files.csv")
    files = files[files["split"] == split].copy()
    files["rid"] = files["submission"] + "-" + files["part"]
    by = {k: g.sort_values("file_id") for k, g in files.groupby("rid")}
    out = [(i, [(r.audio, bool(r.audio_exists)) for r in by[i].itertuples()], p) for i, p in zip(man["id"], man["part"]) if i in by]
    # seeded, part-stratified order so any prefix is a representative subset
    rng = np.random.default_rng(0)
    parts = sorted({p for _, _, p in out})
    ranked = []
    for p in parts:
        grp = [o for o in out if o[2] == p]
        for rank, j in enumerate(rng.permutation(len(grp))):
            ranked.append((rank, p, grp[j]))
    ranked.sort(key=lambda t: (t[0], t[1]))
    return [(o[0], o[1]) for _, _, o in ranked]


def chen_responses():
    if subprocess.run(["git", "ls-files", "--error-unmatch", "PROTOCOL_audio_frozen.md"], capture_output=True).returncode != 0:
        sys.exit("refusing to extract Chen: PROTOCOL_audio_frozen.md is not committed (pre-registration first)")
    m = pd.read_csv("data/chen_manifest.csv", dtype={"id": str})
    return [(i, [(p, os.path.exists(p))]) for i, p in zip(m["id"], m["audio_path"])]


def oe_responses():
    if subprocess.run(["git", "ls-files", "--error-unmatch", "PROTOCOL_pronunciation_frozen.md"], capture_output=True).returncode != 0:
        sys.exit("refusing to extract OpenEnded: PROTOCOL_pronunciation_frozen.md is not committed")
    m = pd.read_csv("data/pron/oe_manifest.csv", dtype={"id": str})
    return [(i, [(p, os.path.exists(p))]) for i, p in zip(m["id"], m["audio_path"])]


def icnale_responses():
    if subprocess.run(["git", "ls-files", "--error-unmatch", "PROTOCOL_icnale_frozen.md"], capture_output=True).returncode != 0:
        sys.exit("refusing to extract ICNALE: PROTOCOL_icnale_frozen.md is not committed")
    m = pd.read_csv(os.path.expanduser("~/icnale/manifest/manifest.csv"), dtype=str)  # blind: no level column
    return [(i, [(p, os.path.exists(p))]) for i, p in zip(m["recording_id"], m["audio_path"])]


def main(a):
    name = a.kind if a.kind in ("chen", "oe", "icnale") else a.split
    resp = (chen_responses() if a.kind == "chen" else oe_responses() if a.kind == "oe"
            else icnale_responses() if a.kind == "icnale" else si_responses(a.split))
    if a.limit:
        resp = resp[:a.limit]
    out = os.path.join(a.out, name); os.makedirs(out, exist_ok=True); os.makedirs("logs", exist_ok=True)
    from transformers import WavLMModel
    dev = torch.device("mps" if torch.backends.mps.is_available() and a.device == "auto" else a.device if a.device != "auto" else "cpu")
    model = WavLMModel.from_pretrained(a.model).to(dev).eval()
    done = skipped = 0; t0 = time.time(); audio_s = 0.0
    for k, (rid, files) in enumerate(resp):
        path = os.path.join(out, rid + ".npz")
        if os.path.exists(path):
            continue
        try:
            if not all(ok for _, ok in files):
                raise FileNotFoundError("missing audio file")
            wavs = [load_audio(p) for p, _ in files]
        except Exception as e:  # skip the whole response, never pool part of it
            open("logs/extract_skipped.txt", "a").write(f"{name}\t{rid}\t{type(e).__name__}\n"); skipped += 1; continue
        x = extract_response(model, wavs, cap_s=a.cap)
        np.savez(path + ".tmp.npz", x=x); os.replace(path + ".tmp.npz", path)
        done += 1; audio_s += sum(len(w) for w in wavs) / SR
        if done % 50 == 0:
            el = time.time() - t0
            print(f"{name}: {k + 1}/{len(resp)} done={done} skipped={skipped} RTF={audio_s / el:.1f}x realtime", flush=True)
    print(f"{name}: finished, new={done} skipped={skipped}, total files in dir={len(os.listdir(out))}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--kind", choices=["si", "chen", "oe", "icnale"], required=True)
    ap.add_argument("--split", choices=["train", "dev", "eval"])
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--model", default="microsoft/wavlm-large")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--cap", type=float, default=CAP_S, help="seconds of audio kept per response")
    ap.add_argument("--out", default="data/audio_feats")
    a = ap.parse_args()
    if a.kind == "si" and not a.split:
        ap.error("--split required for --kind si")
    main(a)
