#!/usr/bin/env python3
"""Resumable local ASR with mlx-whisper (Apple Silicon). Audio never leaves the machine.

Reads data/si_files.csv (one row per audio file), writes CSV: id, transcript_asr, duration_s.
Re-running skips ids already in the output. Transcripts are not printed.

  .venv/bin/python scripts/asr.py --splits dev --limit 10 --out data/asr_speedtest.csv
  .venv/bin/python scripts/asr.py --splits dev eval train --out data/asr_si.csv
  # Chen (transcribe only): Whisper-small for the main run, large-v3-turbo as robustness check
  .venv/bin/python scripts/asr.py --chen data/chen_manifest.csv --model mlx-community/whisper-small-mlx --out data/asr_chen_small.csv
  .venv/bin/python scripts/asr.py --chen data/chen_manifest.csv --out data/asr_chen_turbo.csv
"""
import argparse, csv, os, shutil, subprocess, sys, time
import numpy as np
import soundfile as sf
import mlx_whisper

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
MODEL = "mlx-community/whisper-large-v3-turbo"


def load_audio(path):
    """16 kHz mono float32. flac/wav via soundfile; mp3/m4a/mp4 via ffmpeg (brew install ffmpeg)."""
    try:
        x, sr = sf.read(path, dtype="float32")
        if x.ndim > 1:
            x = x.mean(1)
        if sr != 16000:
            import soxr
            x = soxr.resample(x, sr, 16000)
        return x
    except Exception:
        if not shutil.which("ffmpeg"):
            raise SystemExit(f"cannot read {path} with soundfile and ffmpeg is not installed")
        raw = subprocess.run(["ffmpeg", "-nostdin", "-i", path, "-f", "f32le", "-ac", "1", "-ar", "16000", "-"],
                             capture_output=True, check=True).stdout
        return np.frombuffer(raw, np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--files", default=os.path.join(ROOT, "data/si_files.csv"))
    ap.add_argument("--splits", nargs="+", default=["dev", "eval", "train"])
    ap.add_argument("--chen", default=None, help="Chen manifest (id,audio_path,...): transcribe only, never score")
    ap.add_argument("--out", default=os.path.join(ROOT, "data/asr_si.csv"))
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--limit", type=int, default=0, help="only the first N pending files (speed test)")
    a = ap.parse_args()

    if a.chen:  # normalise Chen manifest columns to the S&I file-list ones
        rows = [{"file_id": r["id"], "audio": r["audio_path"]} for r in csv.DictReader(open(a.chen))]
    else:
        rows = [r for s in a.splits for r in csv.DictReader(open(a.files)) if r["split"] == s]
    done = set()
    if os.path.exists(a.out):
        done = {r["id"] for r in csv.DictReader(open(a.out))}
    todo = [r for r in rows if r["file_id"] not in done]
    if a.limit:
        todo = todo[: a.limit]
    print(f"{len(rows)} files, {len(done)} done, {len(todo)} to do", flush=True)

    new = not os.path.exists(a.out)
    f = open(a.out, "a", newline="")
    w = csv.writer(f)
    if new:
        w.writerow(["id", "transcript_asr", "duration_s"])
    audio_s = wall = 0.0
    t_start = time.time()
    for i, r in enumerate(todo):
        x = load_audio(r["audio"])
        dur = len(x) / 16000
        t0 = time.time()
        out = mlx_whisper.transcribe(x, path_or_hf_repo=a.model, language="en",
                                     condition_on_previous_text=False, verbose=None)
        dt = time.time() - t0
        w.writerow([r["file_id"], out["text"].strip(), f"{dur:.2f}"])
        f.flush()
        if i > 0 or not a.limit:  # first call includes model load / warm-up
            audio_s += dur
            wall += dt
        if (i + 1) % 50 == 0 or i + 1 == len(todo):
            el = time.time() - t_start
            print(f"{i+1}/{len(todo)} elapsed {el/60:.1f} min, RTF x{audio_s/max(wall,1e-9):.1f}", flush=True)
    print(f"done. real-time factor (audio/wall, excl. first file): x{audio_s/max(wall,1e-9):.1f}")


if __name__ == "__main__":
    main()
