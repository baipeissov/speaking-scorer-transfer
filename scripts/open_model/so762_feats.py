"""Fluency (F) and GOP-list inputs for speechocean762 (open data only). Resumable.

  .venv/bin/python open_model/so762_feats.py
Writes feats/fluency_so762.csv (Silero VAD + faster-whisper small transcript, scripts/fluency_features.py functions)
and feats/gop_lists/so762_{asr,prompt}.csv (id,audio,transcript) for src/pron/extract.py.
"""
import csv, os, sys
import pandas as pd

HOME = os.path.expanduser("~/open-model")
sys.path[:0] = [f"{HOME}/lang-research/scripts"]
from audio_common import load_audio                              # noqa: E402
from fluency_features import fluency_from_audio, fluency_from_text  # noqa: E402

man = pd.read_csv(f"{HOME}/manifests/so762.csv", dtype=str)
asr = pd.read_csv(f"{HOME}/asr/asr_so762_small.csv", dtype={"id": str}).set_index("id")["transcript_asr"].fillna("")
prompt = {}
for split in ("train", "test"):
    for line in open(f"{HOME}/raw/speechocean762/{split}/text"):
        u, t = line.rstrip("\n").split("\t", 1) if "\t" in line else line.rstrip("\n").split(" ", 1)
        prompt[f"so762_{split}_{u}"] = t.strip().lower()

os.makedirs(f"{HOME}/feats/gop_lists", exist_ok=True)
for kind, src in (("asr", asr), ("prompt", prompt)):
    pd.DataFrame({"id": man.id, "audio": man.audio_path, "transcript": [src[i] for i in man.id]}).to_csv(
        f"{HOME}/feats/gop_lists/so762_{kind}.csv", index=False)

out = f"{HOME}/feats/fluency_so762.csv"
done = set(pd.read_csv(out, dtype={"id": str}).id) if os.path.exists(out) else set()
rows = []
for k, r in enumerate(man.itertuples(), 1):
    if r.id in done:
        continue
    fa = fluency_from_audio([load_audio(r.audio_path)])
    rows.append({"id": r.id, **fa, **fluency_from_text(asr[r.id], fa["speech_time"], fa["total_time"])})
    if len(rows) == 500 or k == len(man):
        pd.DataFrame(rows).to_csv(out, mode="a", header=not os.path.exists(out), index=False); rows = []
        print(f"fluency {k}/{len(man)}", flush=True)
print("fluency rows", len(pd.read_csv(out)))
