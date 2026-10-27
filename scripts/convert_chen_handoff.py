"""Convert the Chen handoff (data/chen/manifest.csv + transcripts_asr/*.json) to our formats.

    .venv/bin/python -I scripts/convert_chen_handoff.py

Writes data/chen_manifest.csv (MANIFEST_COLS + speaker_id, ielts_part; split=test, scale=ielts),
data/asr_chen_turbo.csv (id, transcript_asr, duration_s; handoff ASR = whisper-large-v3-turbo),
data/chen_manifest_excluded.csv (rows kept out and why).

Learner vs IELTS-video split is an INFERENCE until confirmed on the corpus site: the corpus has
78 sets (48 learner + 30 official IELTS videos) and the handoff's missing.csv says ids 75/76/78
are video-only, so sets 49-78 are treated as videos and excluded (--max-learner-id).
Chen only: S&I data is not touched here.
"""
import argparse
import json
import os
import re

import pandas as pd

COLS = ["id", "corpus", "split", "audio_path", "score", "scale", "transcript_manual"]


def main(a):
    m = pd.read_csv(os.path.join(a.root, "manifest.csv"), dtype={"rec_id": str})
    m["set_id"] = m["rec_id"].str.extract(r"^(\d+)_p\d$")[0].astype(int)
    m["learner"] = m["set_id"] <= a.max_learner_id

    texts = {}
    for rid in m["rec_id"]:
        texts[rid] = json.load(open(os.path.join(a.root, "transcripts_asr", rid + ".json")))["text"].strip()

    keep = m[m["learner"]].sort_values("set_id")
    out = pd.DataFrame({
        "id": "chen_" + keep["rec_id"], "corpus": "chen", "split": "test",
        "audio_path": keep["audio_path"], "score": keep["ielts_band"].astype(float), "scale": "ielts",
        "transcript_manual": "", "speaker_id": keep["speaker_id"], "ielts_part": keep["ielts_part"],
    })
    out.to_csv(a.out_manifest, index=False)

    asr = pd.DataFrame({"id": "chen_" + keep["rec_id"], "transcript_asr": [texts[r] for r in keep["rec_id"]],
                        "duration_s": keep["duration_s"]})
    asr.to_csv(a.out_asr, index=False)

    ex = m[~m["learner"]][["rec_id", "ielts_band", "ielts_part", "duration_s"]].copy()
    ex["reason"] = f"set id > {a.max_learner_id}: presumed official IELTS video (UNCONFIRMED)"
    ex.to_csv(a.out_excluded, index=False)

    words = asr["transcript_asr"].str.split().str.len()
    print(f"handoff rows: {len(m)}  kept (set id <= {a.max_learner_id}): {len(keep)}  excluded: {len(ex)}")
    present = set(m["set_id"]); print("learner set ids absent from handoff:", sorted(set(range(1, a.max_learner_id + 1)) - present))
    print("\nband counts (kept):\n" + out["score"].value_counts().sort_index().to_string())
    print("\nband x ielts_part (kept):\n" + pd.crosstab(out["score"], out["ielts_part"]).to_string())
    print("\nband counts (excluded):\n" + ex["ielts_band"].value_counts().sort_index().to_string())
    print(f"\nduration_s (kept): min {asr.duration_s.min():.0f}  median {asr.duration_s.median():.0f}  max {asr.duration_s.max():.0f}  total {asr.duration_s.sum()/3600:.2f} h")
    print(f"words (kept):      min {words.min()}  median {words.median():.0f}  max {words.max()}")
    print(f"words > 650 (approx. 900-token truncation in predict.py): {(words > 650).sum()} of {len(words)}")
    print("\nper band (kept): n, median duration_s, median words")
    g = pd.DataFrame({"band": out["score"].values, "dur": asr.duration_s.values, "words": words.values}).groupby("band")
    print(g.agg(n=("dur", "size"), dur=("dur", "median"), words=("words", "median")).round(0).to_string())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="data/chen")
    ap.add_argument("--max-learner-id", type=int, default=48)
    ap.add_argument("--out-manifest", default="data/chen_manifest.csv")
    ap.add_argument("--out-asr", default="data/asr_chen_turbo.csv")
    ap.add_argument("--out-excluded", default="data/chen_manifest_excluded.csv")
    main(ap.parse_args())
