#!/usr/bin/env python3
"""Chen main-run ASR: faster-whisper `small`, beam 5, condition_on_previous_text=False, language en (frozen protocol, sec. 3).

Reads data/chen_manifest.csv (id, audio_path, ...), writes CSV: id, transcript_asr, duration_s.
Resumable: ids already in the output are skipped. Runs on CPU; transcripts are not printed.

  .venv/bin/python scripts/asr_chen_small.py --manifest data/chen_manifest.csv --out data/asr_chen_small.csv
"""
import argparse, csv, os, time
from faster_whisper import WhisperModel

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default=os.path.join(ROOT, "data/chen_manifest.csv"))
    ap.add_argument("--out", default=os.path.join(ROOT, "data/asr_chen_small.csv"))
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--model", default="small")
    a = ap.parse_args()

    rows = list(csv.DictReader(open(a.manifest)))
    done = {r["id"] for r in csv.DictReader(open(a.out))} if os.path.exists(a.out) else set()
    todo = [r for r in rows if r["id"] not in done]
    if a.limit:
        todo = todo[: a.limit]
    missing = [r["id"] for r in todo if not os.path.exists(r["audio_path"])]
    if missing:
        raise SystemExit(f"{len(missing)} audio files not found (first: {missing[0]}); fix audio_path in the manifest")
    print(f"{len(rows)} recordings, {len(done)} done, {len(todo)} to do", flush=True)

    model = WhisperModel(a.model, device="cpu", compute_type="int8")
    new = not os.path.exists(a.out)
    f = open(a.out, "a", newline="")
    w = csv.writer(f)
    if new:
        w.writerow(["id", "transcript_asr", "duration_s"])
    t0 = time.time()
    for i, r in enumerate(todo, 1):
        segs, info = model.transcribe(r["audio_path"], language="en", beam_size=5,
                                      condition_on_previous_text=False)
        text = " ".join(s.text.strip() for s in segs).strip()
        w.writerow([r["id"], text, f"{info.duration:.2f}"])
        f.flush()
        print(f"{i}/{len(todo)} {r['id']} {info.duration:.0f}s audio, {time.time()-t0:.0f}s elapsed", flush=True)


if __name__ == "__main__":
    main()
