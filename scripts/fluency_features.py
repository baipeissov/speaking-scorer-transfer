#!/usr/bin/env python3
"""Interpretable fluency features from VAD speech segments (audio) and ASR text.

  .venv/bin/python scripts/fluency_features.py --kind si --split dev      # responses that already have WavLM features
  .venv/bin/python scripts/fluency_features.py --kind chen                # refused until PROTOCOL_audio_frozen.md is committed

Pause = non-speech gap >= MIN_PAUSE s between two speech segments of the same file (leading/trailing silence and gaps between
the separate question files of S&I P1/P5 do not count); long pause >= LONG_PAUSE s. Output: data/fluency_<name>.csv (local only).
"""
import argparse, os, re, subprocess, sys
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
from audio_common import SR, load_audio  # noqa: E402

MIN_PAUSE, LONG_PAUSE = 0.25, 1.0
FILLERS = {"um", "uh", "er", "erm", "hmm", "mm", "ah", "eh"}
_vad = None


def segments_to_features(files):
    """files: list of (segments [(start_s, end_s), ...], duration_s), one entry per audio file of the response."""
    speech = total = 0.0
    gaps = []
    for segs, dur in files:
        total += dur
        speech += sum(e - s for s, e in segs)
        gaps += [b[0] - a[1] for a, b in zip(segs, segs[1:]) if b[0] - a[1] >= MIN_PAUSE]
    n = len(gaps)
    return {"speech_time": speech, "total_time": total, "speech_ratio": speech / total if total > 0 else 0.0,
            "n_pauses": n, "pauses_per_s": n / total if total > 0 else 0.0,
            "mean_pause": float(np.mean(gaps)) if n else 0.0,
            "long_pause_ratio": float(np.mean([g >= LONG_PAUSE for g in gaps])) if n else 0.0}


def fluency_from_text(text, speech_time, total_time):
    w = [re.sub(r"[^a-z']", "", t.lower()) for t in str(text).split()]
    w = [t for t in w if t]
    n = len(w)
    fill = sum(t in FILLERS for t in w)
    rep = sum(a == b for a, b in zip(w, w[1:]))
    return {"n_words": n, "speech_rate": n / total_time if total_time > 0 else 0.0,
            "articulation_rate": n / speech_time if speech_time > 0 else 0.0,
            "n_fillers": fill, "filler_rate": fill / n if n else 0.0, "repeat_ratio": rep / n if n else 0.0}


def fluency_from_audio(wavs):
    """wavs: list of 16 kHz mono arrays (one per file). Silero VAD segments -> segments_to_features."""
    global _vad
    import torch
    from silero_vad import get_speech_timestamps, load_silero_vad
    if _vad is None:
        _vad = load_silero_vad()
    files = []
    for w in wavs:
        ts = get_speech_timestamps(torch.from_numpy(np.asarray(w, dtype="float32")), _vad, sampling_rate=SR, return_seconds=True)
        files.append(([(t["start"], t["end"]) for t in ts], len(w) / SR))
    return segments_to_features(files)


def main(a):
    name = a.kind if a.kind in ("chen", "oe", "icnale") else a.split
    if a.kind == "icnale":
        if subprocess.run(["git", "ls-files", "--error-unmatch", "PROTOCOL_icnale_frozen.md"], capture_output=True).returncode != 0:
            sys.exit("refusing to run on ICNALE: PROTOCOL_icnale_frozen.md is not committed")
        m = pd.read_csv(os.path.expanduser("~/icnale/manifest/manifest.csv"), dtype=str)
        resp = {i: [p] for i, p in zip(m["recording_id"], m["audio_path"])}
        asr = pd.read_csv(os.path.expanduser("~/icnale/asr_icnale_small.csv"), dtype={"id": str}).set_index("id")["transcript_asr"].fillna("")
    elif a.kind == "oe":
        if subprocess.run(["git", "ls-files", "--error-unmatch", "PROTOCOL_pronunciation_frozen.md"], capture_output=True).returncode != 0:
            sys.exit("refusing to run on OpenEnded: PROTOCOL_pronunciation_frozen.md is not committed")
        m = pd.read_csv("data/pron/oe_manifest.csv", dtype={"id": str})
        resp = {i: [p] for i, p in zip(m["id"], m["audio_path"])}
        asr = pd.read_csv(os.path.expanduser("~/openended/asr_oe_small.csv"), dtype={"id": str}).set_index("id")["transcript_asr"].fillna("")
    elif a.kind == "chen":
        if subprocess.run(["git", "ls-files", "--error-unmatch", "PROTOCOL_audio_frozen.md"], capture_output=True).returncode != 0:
            sys.exit("refusing to run on Chen: PROTOCOL_audio_frozen.md is not committed")
        m = pd.read_csv("data/chen_manifest.csv", dtype={"id": str})
        resp = {i: [p] for i, p in zip(m["id"], m["audio_path"])}
        asr = pd.read_csv("data/asr_chen_small.csv", dtype={"id": str}).set_index("id")["transcript_asr"].fillna("")
    else:
        f = pd.read_csv("data/si_files.csv"); f = f[f["split"] == a.split].copy()
        f["rid"] = f["submission"] + "-" + f["part"]
        resp = {k: g.sort_values("file_id")["audio"].tolist() for k, g in f.groupby("rid")}
        asr = pd.read_csv("data/asr_si_parts.csv", usecols=["id", "transcript_asr"], dtype={"id": str}).set_index("id")["transcript_asr"].fillna("")
    fd = os.path.join(a.feats, name)
    have = {x[:-4] for x in os.listdir(fd) if x.endswith(".npz")} if os.path.isdir(fd) else set()
    ids = [i for i in resp if i in have] if a.kind == "si" else list(resp)
    out = f"data/fluency_{name}{os.environ.get('FLU_SUFFIX', '')}.csv"
    done = set(pd.read_csv(out, usecols=["id"], dtype={"id": str})["id"]) if os.path.exists(out) else set()
    rows = []
    for k, i in enumerate(ids):
        if i in done or i not in asr.index:
            continue
        try:
            fa = fluency_from_audio([load_audio(p) for p in resp[i]])
        except Exception:
            continue
        rows.append({"id": i, **fa, **fluency_from_text(asr[i], fa["speech_time"], fa["total_time"])})
        if len(rows) % 200 == 0:
            pd.DataFrame(rows).to_csv(out, mode="a", header=not os.path.exists(out), index=False); rows = []
            print(f"{name}: {k + 1}/{len(ids)}", flush=True)
    if rows:
        pd.DataFrame(rows).to_csv(out, mode="a", header=not os.path.exists(out), index=False)
    print(f"{name}: wrote {out} ({len(pd.read_csv(out))} rows)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--kind", choices=["si", "chen", "oe", "icnale"], required=True)
    ap.add_argument("--split", choices=["train", "dev", "eval"])
    ap.add_argument("--feats", default="data/audio_feats/base-plus_cap60", help="use responses that have features here")
    a = ap.parse_args()
    if a.kind == "si" and not a.split:
        ap.error("--split required for --kind si")
    main(a)
