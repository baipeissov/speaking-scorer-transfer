"""WavLM-large per-layer mean/std statistics for an id,audio_path manifest (open corpora only).

Same extractor as the repo (scripts/extract_wavlm.py: extract_response, 30 s windows, per-window normalisation, cap 60 s),
model microsoft/wavlm-large. Resumable: existing <id>.npz files are skipped. Output x = float16 [2, 25, 1024].

  .venv/bin/python extract_large.py manifests/so762.csv feats/wavlm-large_cap60/so762
"""
import csv, os, re, sys, time
import numpy as np, torch

REPO = os.path.expanduser("~/open-model/lang-research/scripts")
sys.path.insert(0, REPO)
from audio_common import SR, load_audio          # noqa: E402
from extract_wavlm import extract_response       # noqa: E402

# test sets / S&I must never pass through here (regex on the lower-cased path; "speak" alone would hit so762's SPEAKERxxxx dirs)
FORBIDDEN = re.compile(r"icnale|chen|sandi|s&i|speak[\W_]*(and|&)?[\W_]*improve|openended")


def main(manifest, out, cap=60):
    rows = list(csv.DictReader(open(manifest)))
    bad = [r["audio_path"] for r in rows if FORBIDDEN.search(r["audio_path"].lower())]
    if bad:
        raise SystemExit(f"refusing: manifest points at a test set or S&I ({bad[0]})")
    os.makedirs(out, exist_ok=True)
    from transformers import WavLMModel
    dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    model = WavLMModel.from_pretrained("microsoft/wavlm-large").to(dev).eval()
    t0, done, audio_s, skipped = time.time(), 0, 0.0, 0
    for k, r in enumerate(rows, 1):
        path = os.path.join(out, r["id"] + ".npz")
        if os.path.exists(path):
            continue
        try:
            w = load_audio(r["audio_path"])
        except Exception as e:
            skipped += 1
            with open(os.path.join(out, "_skipped.txt"), "a") as fh:
                fh.write(f"{r['id']}\t{type(e).__name__}\n")
            continue
        x = extract_response(model, [w], cap_s=cap)
        np.savez(path + ".tmp.npz", x=x); os.replace(path + ".tmp.npz", path)
        done += 1; audio_s += len(w) / SR
        if done % 200 == 0:
            el = time.time() - t0
            print(f"{k}/{len(rows)} new={done} skipped={skipped} {audio_s / el:.1f}x realtime, {el / 60:.0f} min", flush=True)
    print(f"finished {manifest}: new={done} skipped={skipped}, files={len(os.listdir(out))}", flush=True)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
