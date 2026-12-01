"""Build id,audio_path manifests for the open corpora (no labels needed for extraction or ASR).

  .venv/bin/python make_manifests.py so762      -> manifests/so762.csv   (train + test, from wav.scp)
  .venv/bin/python make_manifests.py l2arctic   -> manifests/l2arctic.csv (all speakers, all wav/*.wav)
"""
import csv, glob, os, sys

HOME = os.path.expanduser("~/open-model")


def so762():
    root = glob.glob(f"{HOME}/raw/**/resource/scores.json", recursive=True)
    if not root:
        raise SystemExit("speechocean762 not unpacked yet (no resource/scores.json under ~/open-model/raw)")
    root = os.path.dirname(os.path.dirname(root[0]))
    rows = []
    for split in ("train", "test"):
        for line in open(f"{root}/{split}/wav.scp"):
            u, p = line.split()
            rows.append({"id": f"so762_{split}_{u}", "audio_path": p if os.path.isabs(p) else os.path.join(root, p), "split": split})
    return rows


def l2arctic():
    base = os.path.expanduser(os.environ.get("L2ARCTIC", "~/l2arctic/data"))
    wavs = sorted(glob.glob(f"{base}/*/wav/*.wav"))
    if not wavs:
        raise SystemExit(f"no L2-ARCTIC wavs under {base}/<SPK>/wav/ (set L2ARCTIC=... if elsewhere)")
    return [{"id": f"l2a_{p.split('/')[-3]}_{os.path.basename(p)[:-4]}", "audio_path": p, "split": p.split("/")[-3]} for p in wavs]


if __name__ == "__main__":
    kind = sys.argv[1]
    rows = {"so762": so762, "l2arctic": l2arctic}[kind]()
    missing = [r for r in rows if not os.path.exists(r["audio_path"])]
    if missing:
        raise SystemExit(f"{len(missing)} audio files missing, first {missing[0]['audio_path']}")
    os.makedirs(f"{HOME}/manifests", exist_ok=True)
    with open(f"{HOME}/manifests/{kind}.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["id", "audio_path", "split"]); w.writeheader(); w.writerows(rows)
    print(kind, len(rows), "files")
