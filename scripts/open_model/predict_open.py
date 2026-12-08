"""Open model (PROTOCOL_open_model_frozen.md): audio + transcripts -> predictions. For Alem's runs O1-O4.

  python predict_open.py --repo ~/lang-research --model open_model_v1.pkl \
      --manifest manifest.csv --asr asr_small.csv --work /outside/repo/work_<set> --out /outside/repo/pred_open_<set>.csv \
      [--wavlm-dir existing/wavlm-large_cap60/<set>]

manifest: id (or recording_id), audio_path. asr: id, transcript_asr (faster-whisper small, frozen settings; for each test set the
transcripts its protocol fixed). --wavlm-dir: reuse existing WavLM-large 60 s-cap .npz files (<id>.npz, x [2, 25, 1024]); missing ones
are extracted. Resumable: W, F and P inputs are cached in --work.
Output columns: id, open_total (PRIMARY = total W+F+P stack), omz (sensitivity), every <target>_<variant> and tower output.
"""
import argparse, os, subprocess, sys, pickle
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from core import FLU_COLS, add_repo, load_gop, predict_all  # noqa: E402


def inside(path, repo):
    p, r = os.path.realpath(path), os.path.realpath(repo)
    return p == r or p.startswith(r + os.sep)


def main(a):
    repo = add_repo(a.repo)
    for p in (a.work, a.out):
        if inside(p, repo):
            sys.exit(f"refusing: {p} is inside the repository")
    model = pickle.load(open(a.model, "rb"))
    man = pd.read_csv(a.manifest, dtype=str)
    if "id" not in man.columns:
        man = man.rename(columns={"recording_id": "id"})
    asr = pd.read_csv(a.asr, dtype={"id": str}).drop_duplicates("id").set_index("id")["transcript_asr"].fillna("")
    miss = sorted(set(man.id) - set(asr.index))
    if miss:
        sys.exit(f"{len(miss)} ids have no transcript (first {miss[0]})")
    os.makedirs(f"{a.work}/wavlm", exist_ok=True)
    from audio_common import load_audio

    # W
    todo = [r for r in man.itertuples() if not os.path.exists(f"{a.wavlm_dir}/{r.id}.npz" if a.wavlm_dir else "")
            and not os.path.exists(f"{a.work}/wavlm/{r.id}.npz")]
    if todo:
        import torch
        from transformers import WavLMModel
        from extract_wavlm import extract_response
        dev = torch.device("mps" if torch.backends.mps.is_available() and not a.cpu else "cpu")
        enc = WavLMModel.from_pretrained("microsoft/wavlm-large").to(dev).eval()
        for k, r in enumerate(todo, 1):
            x = extract_response(enc, [load_audio(r.audio_path)], cap_s=60)
            f = f"{a.work}/wavlm/{r.id}.npz"; np.savez(f + ".tmp.npz", x=x); os.replace(f + ".tmp.npz", f)
            if k % 200 == 0:
                print(f"W {k}/{len(todo)}", flush=True)
        del enc
    wpath = lambda i: f"{a.wavlm_dir}/{i}.npz" if a.wavlm_dir and os.path.exists(f"{a.wavlm_dir}/{i}.npz") else f"{a.work}/wavlm/{i}.npz"
    Xw = np.stack([np.load(wpath(i))["x"] for i in man.id]).astype("float32")

    # F
    from fluency_features import fluency_from_audio, fluency_from_text
    fcsv = f"{a.work}/fluency.csv"
    done = set(pd.read_csv(fcsv, dtype={"id": str}).id) if os.path.exists(fcsv) else set()
    rows = []
    for k, r in enumerate(man.itertuples(), 1):
        if r.id not in done:
            fa = fluency_from_audio([load_audio(r.audio_path)])
            rows.append({"id": r.id, **fa, **fluency_from_text(asr[r.id], fa["speech_time"], fa["total_time"])})
        if len(rows) >= 200 or (k == len(man) and rows):
            pd.DataFrame(rows).to_csv(fcsv, mode="a", header=not os.path.exists(fcsv), index=False); rows = []
            print(f"F {k}/{len(man)}", flush=True)
    F = pd.read_csv(fcsv, dtype={"id": str}).drop_duplicates("id").set_index("id").reindex(man.id)

    # P (ASR transcript as canonical phones, as in training)
    gdir = f"{a.work}/gop"
    if not (os.path.exists(f"{gdir}/ids.txt") and [l.strip() for l in open(f"{gdir}/ids.txt") if l.strip()] == list(man.id)):
        lst = f"{a.work}/gop_list.csv"
        pd.DataFrame({"id": man.id, "audio": man.audio_path, "transcript": [asr[i] for i in man.id]}).to_csv(lst, index=False)
        cmd = [sys.executable, "-I", f"{repo}/src/pron/extract.py", "--list", lst, "--out", gdir, "--log-every", "200"]
        subprocess.run(cmd + (["--cpu"] if a.cpu else []), check=True)
    P = load_gop(gdir).reindex(man.id)

    print(f"n={len(man)}  F rows missing {F[FLU_COLS].isna().all(1).sum()}  P rows all-NaN {P.isna().all(1).sum()} (median-imputed)")
    out = predict_all(model, Xw, F, P, repo)
    out.index.name = "id"
    out.to_csv(a.out)
    print(f"wrote {a.out} ({len(out)} rows)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True); ap.add_argument("--model", required=True)
    ap.add_argument("--manifest", required=True); ap.add_argument("--asr", required=True)
    ap.add_argument("--work", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--wavlm-dir"); ap.add_argument("--cpu", action="store_true")
    main(ap.parse_args())
