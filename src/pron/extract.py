#!/usr/bin/env python3
"""Audio list + transcripts -> alignment-free GOP features (.npy), stored outside the repo.

  .venv/bin/python src/pron/extract.py --list items.csv --out /path/outside/repo/run1

items.csv columns: id, audio, transcript. Several audio files for one id: separate paths with "|".
Writes features.npy, ids.txt, feature_names.json, run_stats.json. Logs counts only, never transcript text.
"""
import argparse
import json
import os
import resource
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO / "src"), str(REPO / "scripts")]
from audio_common import load_audio  # noqa: E402
from pron.g2p import EN_PHONES, raw_phones, to_inventory  # noqa: E402
from pron.gop import FEATURE_NAMES, utterance_features  # noqa: E402

MODEL = "facebook/wav2vec2-lv-60-espeak-cv-ft"
SR = 16000
WINDOW_S = 30


def posteriors(model, keep, wav, device):
    """Log posteriors over [blank] + inventory, computed in normalised 30 s windows."""
    out = []
    step = WINDOW_S * SR
    for i in range(0, len(wav), step):
        x = wav[i:i + step]
        if len(x) < SR // 4:
            continue
        x = (x - x.mean()) / (x.std() + 1e-7)
        with torch.no_grad():
            logits = model(torch.tensor(x, dtype=torch.float32, device=device)[None]).logits[0]
        out.append(torch.log_softmax(logits[:, keep], -1).cpu().numpy())
    return np.concatenate(out) if out else np.zeros((0, len(keep)))


def main(a):
    out = Path(a.out).resolve()
    if out == REPO or REPO in out.parents:
        sys.exit("--out must be outside the repository")
    from transformers import Wav2Vec2ForCTC
    items = pd.read_csv(a.list, dtype=str, keep_default_na=False)
    device = torch.device("mps" if torch.backends.mps.is_available() and not a.cpu else "cpu")
    t0 = time.time()
    model = Wav2Vec2ForCTC.from_pretrained(MODEL).to(device).eval()
    load_s = time.time() - t0
    from huggingface_hub import hf_hub_download
    vocab = json.load(open(hf_hub_download(MODEL, "vocab.json")))
    vocab = vocab.get("en-us", vocab) if isinstance(next(iter(vocab.values())), dict) else vocab
    inventory = [p for p in EN_PHONES if p in vocab]
    keep = [vocab["<pad>"]] + [vocab[p] for p in inventory]
    index = {p: i + 1 for i, p in enumerate(inventory)}

    X = np.full((len(items), len(FEATURE_NAMES)), np.nan)
    audio_s = dropped = total = 0
    t0 = time.time()
    for n, r in enumerate(items.itertuples()):
        wav = np.concatenate([np.asarray(load_audio(p), dtype=np.float32) for p in r.audio.split("|")])
        audio_s += len(wav) / SR
        logp = posteriors(model, keep, wav, device)
        phones, d = to_inventory(raw_phones(r.transcript), inventory)
        dropped += d
        total += len(phones)
        X[n] = utterance_features(logp, [index[p] for p in phones], phones)
        if (n + 1) % a.log_every == 0:
            print(f"{n + 1}/{len(items)} {time.time() - t0:.0f}s", flush=True)
    wall = time.time() - t0

    out.mkdir(parents=True, exist_ok=True)
    np.save(out / "features.npy", X)
    (out / "ids.txt").write_text("\n".join(items["id"]) + "\n")
    (out / "feature_names.json").write_text(json.dumps(FEATURE_NAMES))
    stats = {"model": MODEL, "device": str(device), "n": len(items), "n_failed": int(np.isnan(X).all(1).sum()),
             "inventory_size": len(inventory), "phones": total, "phone_chars_dropped": dropped,
             "audio_s": audio_s, "wall_s": wall, "model_load_s": load_s,
             "x_realtime": audio_s / wall, "wall_per_audio_s": wall / audio_s,
             "peak_rss_gb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024 ** 3}  # macOS: bytes
    if device.type == "mps":
        stats["mps_driver_gb_at_end"] = torch.mps.driver_allocated_memory() / 1024 ** 3
    (out / "run_stats.json").write_text(json.dumps(stats, indent=2))
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--list", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--cpu", action="store_true")
    ap.add_argument("--log-every", type=int, default=10)
    main(ap.parse_args())
