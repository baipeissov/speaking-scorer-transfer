"""Build the Chen (2022) EdUHK corpus manifest (out-of-domain test set).

The corpus website has no bulk download, so:
 1. Download each learner recording (and its transcript, if offered) into
    one folder, e.g. data/chen/audio/ and data/chen/transcripts/.
 2. Fill data/chen/metadata.csv by hand from the Browse page, one row per
    recording:
        file,ielts_speaking,source
        spk01.mp3,6.5,learner
        vid03.mp4,8.0,ielts_video
    source = learner | ielts_video. Videos are dropped (we only use the
    learner recordings; the official IELTS videos are excluded).
 3. python scripts/prepare_chen.py --root data/chen --out data/chen_manifest.csv
"""
import argparse
import os

import pandas as pd

from common import MANIFEST_COLS


def main(a):
    meta = pd.read_csv(os.path.join(a.root, "metadata.csv"), dtype={"file": str})
    meta["source"] = meta["source"].str.strip().str.lower()
    dropped = (meta["source"] != "learner").sum()
    meta = meta[meta["source"] == "learner"]

    rows, missing = [], []
    for _, r in meta.iterrows():
        stem = os.path.splitext(r["file"])[0]
        audio = os.path.join(a.root, "audio", r["file"])
        if not os.path.exists(audio):
            missing.append(r["file"])
        tpath = os.path.join(a.root, "transcripts", stem + ".txt")
        transcript = open(tpath, errors="replace").read().strip() if os.path.exists(tpath) else ""
        rows.append({
            "id": f"chen_{stem}", "corpus": "chen", "split": "test",
            "audio_path": audio, "score": float(r["ielts_speaking"]),
            "scale": "ielts", "transcript_manual": transcript,
        })
    out = pd.DataFrame(rows, columns=MANIFEST_COLS)
    print(f"learner recordings: {len(out)} (dropped {dropped} non-learner rows)")
    print("band counts:\n" + out["score"].value_counts().sort_index().to_string())
    print(f"with manual transcript: {(out['transcript_manual'] != '').sum()}")
    if missing:
        print(f"WARNING missing audio files: {missing}")
    out.to_csv(a.out, index=False)
    print(f"wrote {a.out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="data/chen")
    ap.add_argument("--out", default="data/chen_manifest.csv")
    main(ap.parse_args())
