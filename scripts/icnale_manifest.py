"""Build the blinded ICNALE Spoken Monologue manifest (see the ICNALE protocol draft).

Reads an ICNALE-SM audio folder and writes, OUTSIDE the repository:
  <out>/manifest.csv          recording_id, speaker_id, country, topic, attempt, audio_path, duration_s, usable
  <out>/audio/<recording_id>.<ext>   symlinks (or copies) with neutral names, so audio_path does not reveal the level
  <out>/summary.txt           counts without labels (recordings, speakers, usable per speaker, durations)
  <out>/labels/levels.csv     speaker_id, level, level_code, is_native   (kept apart: blind scoring)
  <out>/labels/key.csv        original file name <-> recording_id        (the file names contain the level)
  <out>/labels/summary_levels.txt   level x country counts

Nothing here runs a model, ASR or feature extractor; it only reads file headers for duration.
ICNALE data stay out of git and are not shared (ICNALE terms).

The file-name pattern is a guess and MUST be checked against the real files: any file that does not match is listed in
<out>/unmatched.txt and the script stops (unless --allow-unmatched). Override with --pattern; the regex needs the named groups
country, topic, attempt, num, level (speaker = country + num).

Usage:
  python scripts/icnale_manifest.py --root ~/icnale/SM --out ~/icnale/manifest --min-dur 10
"""
import argparse, csv, hashlib, os, re, shutil, subprocess, sys
from collections import Counter, defaultdict

DEFAULT_PATTERN = r"^SM_(?P<country>[A-Z]{3})_(?P<topic>[A-Z]{3})(?P<attempt>\d)_(?P<num>\d{3})_(?P<level>[A-Z0-9]{2}_\d)$"
AUDIO_EXT = {".wav", ".mp3", ".flac", ".m4a", ".ogg"}
LEVEL_CODE = {"A2_0": 1, "B1_1": 2, "B1_2": 3, "B2_0": 4}   # ordinal codes from the protocol; anything else = not a learner level
SALT = "icnale-blind-v1"                                     # fixed, so ids are reproducible


def repo_root():
    return os.path.realpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))


def inside(path, root):
    path, root = os.path.realpath(path), os.path.realpath(root)
    return os.path.commonpath([path, root]) == root


def neutral_id(key, prefix):
    return prefix + hashlib.sha256(f"{SALT}:{key}".encode()).hexdigest()[:10]


def duration_s(path):
    """Duration in seconds from the file header, or None if unreadable."""
    try:
        import soundfile as sf
        info = sf.info(path)
        if info.frames > 0 and info.samplerate > 0:
            return info.frames / info.samplerate
    except Exception:
        pass
    if shutil.which("ffprobe"):
        try:
            r = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", path],
                               capture_output=True, text=True, timeout=30)
            return float(r.stdout.strip())
        except Exception:
            return None
    return None


def scan(root, pattern):
    rx = re.compile(pattern)
    matched, unmatched = [], []
    for dirpath, _, files in os.walk(root):
        for f in sorted(files):
            stem, ext = os.path.splitext(f)
            if ext.lower() not in AUDIO_EXT:
                continue
            m = rx.match(stem)
            full = os.path.join(dirpath, f)
            if m is None:
                unmatched.append(full)
            else:
                matched.append((full, stem, ext.lower(), m.groupdict()))
    return matched, unmatched


def build(root, out, pattern=DEFAULT_PATTERN, min_dur=10.0, copy=False, allow_unmatched=False, expected_per_speaker=4,
          level_conflict="stop"):
    if inside(out, repo_root()):
        raise SystemExit(f"--out {out} is inside the repository; ICNALE outputs must stay outside git.")
    matched, unmatched = scan(root, pattern)
    os.makedirs(os.path.join(out, "labels"), exist_ok=True)
    os.makedirs(os.path.join(out, "audio"), exist_ok=True)
    with open(os.path.join(out, "unmatched.txt"), "w") as fh:
        fh.writelines(p + "\n" for p in unmatched)
    if not matched:
        raise SystemExit(f"No file in {root} matches the pattern; see {out}/unmatched.txt and pass --pattern.")
    if unmatched and not allow_unmatched:
        raise SystemExit(f"{len(unmatched)} audio files do not match the pattern (listed in {out}/unmatched.txt). "
                         "Fix --pattern or pass --allow-unmatched.")

    rows, key_rows, spk_level, spk_country = [], [], {}, {}
    seen, conflicts = set(), set()
    for full, stem, ext, g in matched:
        spk_key = f"{g['country']}_{g['num']}"
        sid = neutral_id(spk_key, "S")
        rid = f"{sid}_{g['topic']}{g['attempt']}"
        if rid in seen:
            raise SystemExit(f"Duplicate recording {rid} ({stem}); check the pattern.")
        seen.add(rid)
        if sid in spk_level and spk_level[sid] not in (g["level"], "CONFLICT"):
            if level_conflict == "stop":
                raise SystemExit(f"Speaker {spk_key} has two levels in its file names; check the pattern, "
                                 "or pass --level-conflict flag to mark such speakers CONFLICT in labels/levels.csv.")
            conflicts.add(sid)
        spk_level[sid] = "CONFLICT" if sid in conflicts else g["level"]
        spk_country[sid] = g["country"]

        dst = os.path.join(out, "audio", rid + ext)
        if os.path.lexists(dst):
            os.remove(dst)
        if copy:
            shutil.copy2(full, dst)
        else:
            os.symlink(os.path.realpath(full), dst)
        d = duration_s(full)
        usable = int(d is not None and d >= min_dur)
        rows.append({"recording_id": rid, "speaker_id": sid, "country": g["country"], "topic": g["topic"],
                     "attempt": g["attempt"], "audio_path": os.path.abspath(dst),
                     "duration_s": "" if d is None else f"{d:.2f}", "usable": usable})
        key_rows.append({"original_file": stem + ext, "recording_id": rid})

    rows.sort(key=lambda r: r["recording_id"])
    write_csv(os.path.join(out, "manifest.csv"), rows)
    write_csv(os.path.join(out, "labels", "key.csv"), sorted(key_rows, key=lambda r: r["recording_id"]))
    levels = [{"speaker_id": s, "level": lv, "level_code": LEVEL_CODE.get(lv, ""),
               "is_native": int(lv != "CONFLICT" and lv not in LEVEL_CODE)} for s, lv in sorted(spk_level.items())]
    write_csv(os.path.join(out, "labels", "levels.csv"), levels)

    summary = summarise(rows, min_dur, expected_per_speaker)
    if conflicts:
        summary += f"speakers whose file names carry two different levels (level=CONFLICT in labels/levels.csv): {len(conflicts)}\n"
    with open(os.path.join(out, "summary.txt"), "w") as fh:
        fh.write(summary)
    with open(os.path.join(out, "labels", "summary_levels.txt"), "w") as fh:
        fh.write(level_table(spk_level, spk_country))
    return rows, levels, summary


def write_csv(path, rows):
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def summarise(rows, min_dur, expected):
    """Label-free counts for the data card and the protocol."""
    per_spk = defaultdict(lambda: [0, 0])
    for r in rows:
        per_spk[r["speaker_id"]][0] += 1
        per_spk[r["speaker_id"]][1] += r["usable"]
    durs = sorted(float(r["duration_s"]) for r in rows if r["duration_s"])
    n_bad = sum(1 for r in rows if not r["duration_s"])
    usable_hist = Counter(u for _, u in per_spk.values())
    lines = [
        f"recordings: {len(rows)}  usable (readable, >= {min_dur:g} s): {sum(r['usable'] for r in rows)}  unreadable: {n_bad}",
        f"speakers: {len(per_spk)}",
        f"speakers with fewer than {expected} usable recordings: {sum(1 for _, u in per_spk.values() if u < expected)}",
        f"speakers with 0 usable recordings: {usable_hist.get(0, 0)}",
        "usable recordings per speaker: " + ", ".join(f"{k}: {v}" for k, v in sorted(usable_hist.items())),
        "recordings per country: " + ", ".join(f"{k}: {v}" for k, v in sorted(Counter(r['country'] for r in rows).items())),
        "recordings per topic/attempt: " + ", ".join(
            f"{k}: {v}" for k, v in sorted(Counter(r['topic'] + r['attempt'] for r in rows).items())),
    ]
    if durs:
        q = lambda p: durs[min(len(durs) - 1, int(p * (len(durs) - 1) + 0.5))]
        lines.append(f"duration s: min {durs[0]:.1f}, median {q(0.5):.1f}, max {durs[-1]:.1f}, total {sum(durs)/3600:.2f} h")
    return "\n".join(lines) + "\n"


def level_table(spk_level, spk_country):
    countries = sorted(set(spk_country.values()))
    levels = sorted(set(spk_level.values()), key=lambda l: (LEVEL_CODE.get(l, 99), l))
    cnt = Counter((spk_country[s], spk_level[s]) for s in spk_level)
    out = ["speakers by level x country", "level\t" + "\t".join(countries) + "\ttotal"]
    for lv in levels:
        row = [cnt[(c, lv)] for c in countries]
        out.append(lv + "\t" + "\t".join(map(str, row)) + f"\t{sum(row)}")
    return "\n".join(out) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", required=True, help="ICNALE Spoken Monologue audio folder")
    ap.add_argument("--out", required=True, help="output folder, outside the repository")
    ap.add_argument("--pattern", default=DEFAULT_PATTERN, help="regex for the file stem (named groups country, topic, attempt, num, level)")
    ap.add_argument("--min-dur", type=float, default=10.0, help="minimum duration in s for usable=1 (must match the protocol)")
    ap.add_argument("--expected", type=int, default=4, help="expected recordings per speaker")
    ap.add_argument("--copy", action="store_true", help="copy audio instead of symlinking")
    ap.add_argument("--allow-unmatched", action="store_true")
    ap.add_argument("--level-conflict", choices=["stop", "flag"], default="stop",
                    help="speaker with two levels across files: stop (default) or mark level=CONFLICT and go on")
    a = ap.parse_args(argv)
    _, _, summary = build(os.path.expanduser(a.root), os.path.expanduser(a.out), a.pattern, a.min_dur, a.copy,
                          a.allow_unmatched, a.expected, a.level_conflict)
    sys.stdout.write(summary)
    print(f"labels written to {os.path.join(a.out, 'labels')} (do not open before all predictions exist, except summary_levels.txt)")


if __name__ == "__main__":
    main()
