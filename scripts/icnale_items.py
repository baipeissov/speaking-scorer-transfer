#!/usr/bin/env python3
"""ICNALE helper lists (blind, outside the repo): asr  -> ~/icnale/asr_manifest.csv (id, audio_path)
                                                  items -> ~/icnale/gop_items.csv (id, audio, transcript) from the ASR."""
import os, sys
import pandas as pd
H = os.path.expanduser("~/icnale")
m = pd.read_csv(f"{H}/manifest/manifest.csv", dtype=str).rename(columns={"recording_id": "id"})
if sys.argv[1] == "asr":
    m[["id", "audio_path"]].to_csv(f"{H}/asr_manifest.csv", index=False)
else:
    a = pd.read_csv(f"{H}/asr_icnale_small.csv", dtype={"id": str})
    m.merge(a, on="id").rename(columns={"audio_path": "audio", "transcript_asr": "transcript"})[["id", "audio", "transcript"]].fillna("").to_csv(f"{H}/gop_items.csv", index=False)
print("ok")
