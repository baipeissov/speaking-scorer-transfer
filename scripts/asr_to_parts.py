#!/usr/bin/env python3
"""Join file-level ASR into part-level transcripts matching si_manifest.csv ids.

  python scripts/asr_to_parts.py --asr data/si_asr.jsonl --files data/si_files.csv --out data/asr_si_parts.csv
--asr is the shipped Whisper-small transcripts (.jsonl: file_id,text) or asr.py output (.csv: id,transcript_asr).
Question files are concatenated in file_id order. Output: id, transcript_asr, duration_s, n_files.
A part response with any file lacking ASR is dropped whole (a partial transcript would not match its score);
counts of dropped files and responses are printed and appended to --log.
"""
import argparse, csv, json
from collections import defaultdict, Counter

ap = argparse.ArgumentParser()
ap.add_argument("--asr", required=True); ap.add_argument("--files", required=True); ap.add_argument("--out", required=True)
ap.add_argument("--log", default=None)
a = ap.parse_args()
if a.asr.endswith(".jsonl"):
    asr = {d["file_id"]: d["text"] for d in map(json.loads, open(a.asr))}
else:
    asr = {r["id"]: r["transcript_asr"] for r in csv.DictReader(open(a.asr))}
parts, split = defaultdict(list), {}
for r in csv.DictReader(open(a.files)):
    k = f"{r['submission']}-{r['part']}"
    parts[k].append(r["file_id"]); split[k] = r["split"]
dropped_resp, dropped_files, kept = Counter(), Counter(), Counter()
with open(a.out, "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["id", "transcript_asr", "duration_s", "n_files"])
    for pid, fids in sorted(parts.items()):
        fids.sort()
        miss = [x for x in fids if not asr.get(x, "").strip()]
        if miss:
            dropped_resp[(split[pid], pid[-2:])] += 1
            dropped_files[(split[pid], pid[-2:])] += len(miss)
            continue
        w.writerow([pid, " ".join(asr[x].strip() for x in fids), "", len(fids)])
        kept[split[pid]] += 1
msg = (f"asr_to_parts: kept {dict(kept)}; dropped responses {dict(dropped_resp)} "
       f"(files without ASR {dict(dropped_files)})")
print(msg)
if a.log:
    open(a.log, "a").write(msg + "\n")
