"""Recording-channel check for ICNALE-SM, from the label-free manifest only (see the ICNALE protocol).

Per recording: MP3 header metadata (sample rate, channels, bitrate, LAME encoder and its lowpass) and the spectrum
(Welch PSD above 80 Hz): share of energy above 3.4 kHz and 4 kHz, and the frequencies below which 99% / 99.9% of the
energy lies. Reads only manifest.csv and the audio it points to; never labels/. No model, ASR or listening.

Writes <out> (CSV, keep it outside the repository) and prints quantiles per group: the speakers given by --group
(e.g. PAK:90-100, ids re-derived with icnale_manifest.neutral_id) against all others, then per country.

Usage:
  python scripts/icnale_channel.py --manifest ~/icnale/manifest/manifest.csv --out ~/icnale/spectrum/channel.csv --group PAK:90-100
"""
import argparse, csv, os, sys
from collections import Counter, defaultdict
from multiprocessing import Pool
import numpy as np, soundfile as sf
from scipy.signal import welch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import icnale_manifest as im


def mp3_meta(path):
    """Header fields only (mutagen); empty values for non-MP3 files or if mutagen is missing."""
    try:
        import mutagen.mp3 as m
        i = m.MP3(path).info
    except Exception:
        info = sf.info(path)
        return {"sample_rate": info.samplerate, "channels": info.channels, "kbps": "", "encoder": "", "encoder_lowpass_hz": ""}
    with open(path, "rb") as fh:
        head = fh.read(8192)
    k = head.find(b"LAME")
    return {"sample_rate": i.sample_rate, "channels": i.channels, "kbps": round(i.bitrate / 1000),
            "encoder": f"{i.encoder_info or ''} {i.encoder_settings or ''}".strip(),
            "encoder_lowpass_hz": head[k + 10] * 100 if 0 <= k < len(head) - 10 else ""}   # LAME tag byte: lowpass / 100 Hz


def band_energy(x, sr):
    f, p = welch(x, fs=sr, nperseg=min(4096, len(x)))
    band = f >= 80
    tot = p[band].sum()
    cum = np.cumsum(p[band]) / tot
    roll = lambda q: float(f[band][min(np.searchsorted(cum, q), band.sum() - 1)])
    return {"frac_above_3400": float(p[f >= 3400].sum() / tot), "frac_above_4000": float(p[f >= 4000].sum() / tot),
            "rolloff99_hz": roll(0.99), "rolloff999_hz": roll(0.999)}


def one(row):
    x, sr = sf.read(row["audio_path"], dtype="float32", always_2d=True)
    return {"recording_id": row["recording_id"], **mp3_meta(row["audio_path"]), **band_energy(x.mean(axis=1), sr)}


def group_ids(spec):
    """'PAK:90-100' -> neutral speaker ids of PAK_090 ... PAK_100."""
    country, rng = spec.split(":")
    a, b = map(int, rng.split("-"))
    return {im.neutral_id(f"{country}_{n:03d}", "S") for n in range(a, b + 1)}


def describe(name, rs):
    lines = [f"== {name} (n={len(rs)})"]
    for k in ("sample_rate", "channels", "kbps", "encoder_lowpass_hz"):
        lines.append(f"  {k}: {dict(Counter(r[k] for r in rs).most_common(8))}")
    for k in ("frac_above_3400", "frac_above_4000", "rolloff99_hz", "rolloff999_hz"):
        q = np.quantile([r[k] for r in rs], [0, .05, .25, .5, .75, .95, 1])
        lines.append(f"  {k:16s} " + " ".join(f"{v:.3g}" for v in q) + "  (min p5 p25 median p75 p95 max)")
    v = np.array([r["frac_above_4000"] for r in rs])
    lines.append(f"  share with frac_above_4000 < 0.001: {(v < 1e-3).mean():.2f}; < 0.01: {(v < 1e-2).mean():.2f}")
    return "\n".join(lines)


def run(manifest, out, group=None, workers=None):
    if im.inside(out, im.repo_root()):
        raise SystemExit("--out is inside the repository; keep per-recording outputs outside git.")
    with open(manifest) as fh:
        rows = list(csv.DictReader(fh))
    with Pool(workers) as pool:
        res = pool.map(one, rows, chunksize=20)
    gid = group_ids(group) if group else set()
    spk = {r["recording_id"]: r for r in rows}
    for r in res:
        r["group"] = group if spk[r["recording_id"]]["speaker_id"] in gid else "other"
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    im.write_csv(out, res)
    parts = [describe(g, [r for r in res if r["group"] == g]) for g in ([group] if group else []) + ["other"]]
    by_c = defaultdict(list)
    for r in res:
        by_c[spk[r["recording_id"]]["country"]].append(r)
    for c in sorted(by_c):
        v = np.array([r["frac_above_4000"] for r in by_c[c]])
        parts.append(f"{c}: n={len(v)} median frac_above_4000 {np.median(v):.2e}, share < 0.001 {(v < 1e-3).mean():.2f}, "
                     f"median rolloff99.9 {np.median([r['rolloff999_hz'] for r in by_c[c]]):.0f} Hz")
    return res, "\n".join(parts) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--group", help="speakers to report separately, e.g. PAK:90-100")
    ap.add_argument("--workers", type=int)
    a = ap.parse_args(argv)
    _, summary = run(os.path.expanduser(a.manifest), os.path.expanduser(a.out), a.group, a.workers)
    sys.stdout.write(summary)


if __name__ == "__main__":
    main()
