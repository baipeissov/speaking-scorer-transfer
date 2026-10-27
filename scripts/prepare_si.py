#!/usr/bin/env python3
"""Build the S&I manifest from the corpus metadata.

--inspect  prints structure only (file names, column counts, score ranges); no content lines.
default    writes data/si_manifest.csv (one row per part response) and data/si_files.csv (one row per audio file) and
           data/si_asr.jsonl (shipped Whisper-small transcript per file; local only, never share).
"""
import argparse, csv, json, os, sys
from collections import defaultdict, Counter

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
REF = os.path.join(ROOT, "reference-materials")
SPLITS = ["train", "dev", "eval"]
PARTS = ["P1", "P3", "P4", "P5"]


def sub_part(file_id):
    """SI114J-00011-P10003 -> ('SI114J-00011', 'P1')"""
    a, b, c = file_id.split("-")
    return f"{a}-{b}", c[:2]


def read_tsv(path):
    with open(path) as f:
        return [l.rstrip("\n").split("\t") for l in f if l.strip()]


def read_marks(path):
    return {k: float(v) for k, v in read_tsv(path)}


def read_ctm(path, texts, only=None):
    """Append words per file id, in time order. Content is never printed."""
    words = defaultdict(list)
    with open(path) as f:
        for l in f:
            p = l.split()
            if len(p) < 6 or (only is not None and p[0] not in only):
                continue
            words[p[0]].append((float(p[2]), p[4]))
    for k, w in words.items():
        if k not in texts:
            texts[k] = " ".join(x for _, x in sorted(w))


def inspect():
    for d in ["data/flac", "reference-materials"]:
        p = os.path.join(ROOT, d)
        print(f"\n{d}/")
        for r, ds, fs in sorted(os.walk(p)):
            ds.sort()
            n = len([f for f in fs if not f.startswith(".")])
            if n:
                print(f"  {os.path.relpath(r, ROOT)}: {n} files")
    print("\nsla-marks (columns, rows, score range, distinct values)")
    d = os.path.join(REF, "sla-marks")
    for f in sorted(os.listdir(d)):
        if f.endswith(".tsv"):
            rows = read_tsv(os.path.join(d, f))
            sc = [float(r[1]) for r in rows]
            print(f"  {f}: cols={len(rows[0])} rows={len(rows)} min={min(sc)} max={max(sc)} distinct={len(set(sc))}")
    print("\nflists.flac (columns, rows)")
    d = os.path.join(REF, "flists.flac")
    for f in sorted(os.listdir(d)):
        if f.endswith(".tsv"):
            rows = read_tsv(os.path.join(d, f))
            print(f"  {f}: cols={len(rows[0])} rows={len(rows)}")
    print("\npre-norm CTMs (columns, distinct file ids)")
    d = os.path.join(REF, "pre-norm")
    for f in sorted(os.listdir(d)):
        if f.endswith(".ctm"):
            ids, ncol = set(), 0
            with open(os.path.join(d, f)) as fh:
                for l in fh:
                    p = l.split()
                    ncol = len(p)
                    ids.add(p[0])
            print(f"  {f}: cols={ncol} files={len(ids)}")


def build(out_dir):
    os.makedirs(out_dir, exist_ok=True)
    pn = os.path.join(REF, "pre-norm")
    mrows, texts_all = [], {}
    for s in SPLITS:
        # union of overall + per-part lists: train has part-scored submissions with no overall mark
        flist = {}
        for n in ["overall"] + PARTS:
            for fid, path in read_tsv(os.path.join(REF, "flists.flac", f"{s}-sla-{n}.tsv")):
                flist[fid] = path
        flist = list(flist.items())
        overall = read_marks(os.path.join(REF, "sla-marks", f"{s}-sla-overall.tsv"))
        part_marks = {p: read_marks(os.path.join(REF, "sla-marks", f"{s}-sla-{p}.tsv")) for p in PARTS}
        ids = {fid for fid, _ in flist}
        texts = {}
        for p in PARTS:  # part-level CTMs first, then the generic ASR CTM as fallback
            c = os.path.join(pn, f"{s}-sla-{p}.ctm")
            if os.path.exists(c):
                read_ctm(c, texts, ids)
        for c in (f"{s}-sla-overall.ctm", f"{s}-asr.ctm", f"{s}-sla-tmp.ctm"):
            if os.path.exists(os.path.join(pn, c)):
                read_ctm(os.path.join(pn, c), texts, ids)
        for fid, path in flist:
            sub, part = sub_part(fid)
            mrows.append(dict(
                split=s, submission=sub, file_id=fid, part=part,
                audio=os.path.join(ROOT, path),
                audio_exists=int(os.path.exists(os.path.join(ROOT, path))),
                overall=overall.get(sub, ""), part_score=part_marks.get(part, {}).get(sub, ""),
                has_asr=int(fid in texts)))
        texts_all.update(texts)
    cols = list(mrows[0])
    with open(os.path.join(out_dir, "si_files.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, cols)
        w.writeheader()
        w.writerows(mrows)
    # part-level manifest: one row per (submission, part) response; audio_path joins the question files with '|'
    resp = defaultdict(list)
    for r in mrows:
        resp[(r["split"], r["submission"], r["part"])].append(r)
    prow = []
    for (s_, sub, part), rs in sorted(resp.items()):
        rs.sort(key=lambda r: r["file_id"])
        prow.append(dict(id=f"{sub}-{part}", corpus="si", split=s_, audio_path="|".join(r["audio"] for r in rs),
                         score=rs[0]["part_score"], scale="si", transcript_manual="", test_id=sub, part=part,
                         n_files=len(rs), overall=rs[0]["overall"]))
    with open(os.path.join(out_dir, "si_manifest.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, list(prow[0]))
        w.writeheader()
        w.writerows(prow)
    with open(os.path.join(out_dir, "si_asr.jsonl"), "w") as f:
        for k, v in texts_all.items():
            f.write(json.dumps({"file_id": k, "text": v}) + "\n")
    print(f"wrote {len(mrows)} file rows to {out_dir}/si_files.csv; {len(prow)} part responses to {out_dir}/si_manifest.csv")
    for s in SPLITS:
        r = [x for x in mrows if x["split"] == s]
        subs = {x["submission"] for x in r}
        sc = {x["submission"] for x in r if x["overall"] != ""}
        print(f"{s}: files={len(r)} submissions={len(subs)} with_overall={len(sc)} "
              f"audio_missing={sum(1 - x['audio_exists'] for x in r)} no_asr={sum(1 - x['has_asr'] for x in r)} "
              f"parts={dict(Counter(x['part'] for x in r))}")
    for s_ in SPLITS:
        r = [x for x in prow if x["split"] == s_]
        print(f"{s_} responses={len(r)} per part={dict(sorted(Counter(x['part'] for x in r).items()))} "
              f"scored={sum(x['score'] != '' for x in r)}")
        print("  score dist:", dict(sorted(Counter(x["score"] for x in r if x["score"] != "").items())))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--inspect", action="store_true")
    ap.add_argument("--out_dir", default=os.path.join(ROOT, "data"))
    a = ap.parse_args()
    inspect() if a.inspect else build(a.out_dir)
