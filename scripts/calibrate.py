#!/usr/bin/env python3
"""Linear calibration of SLA predictions, as in the S&I baseline (sla-tools/calibrate.py).

Per-part predictions are calibrated with y = m*x + b fitted on a calibration set
(least squares, pred -> reference). Calibrated part predictions are averaged to an overall
prediction, which is then calibrated again with its own (m, b), as in run-sla.sh.

The baseline fits on the set it scores. Here coefficients are fitted ONCE on S&I dev and
frozen; apply them unchanged to S&I eval and to Chen. Never fit on Chen.

Prediction CSV: submission,part,pred   (part in P1,P3,P4,P5; one row per submission-part)

  calibrate.py fit   --preds dev_preds.csv --manifest data/si_manifest.csv --split dev --out calib.json
  calibrate.py apply --preds eval_preds.csv --calib calib.json --out eval_preds_cal.csv
"""
import argparse, csv, json
from collections import defaultdict
import numpy as np

PARTS = ["P1", "P3", "P4", "P5"]


def read_preds(path):
    with open(path, newline="") as f:
        return [(r["submission"], r["part"], float(r["pred"])) for r in csv.DictReader(f)]


def fit_line(x, y):
    m, b = np.polyfit(np.asarray(x, float), np.asarray(y, float), 1)
    return float(m), float(b)


def overall_from_parts(rows):
    """Mean over the parts present for each submission -> {submission: (value, n_parts)}."""
    d = defaultdict(list)
    for sub, part, p in rows:
        d[sub].append(p)
    return {s: (float(np.mean(v)), len(v)) for s, v in d.items()}


def read_refs(manifest, split):
    """{(test_id, part): score} and {test_id: overall} from the part-level manifest (si_manifest.csv)."""
    parts, overall = {}, {}
    with open(manifest, newline="") as f:
        for r in csv.DictReader(f):
            if r["split"] != split:
                continue
            if r["score"] != "":
                parts[(r["test_id"], r["part"])] = float(r["score"])
            if r["overall"] != "":
                overall[r["test_id"]] = float(r["overall"])
    return parts, overall


def fit(preds, manifest, split, out):
    rows = read_preds(preds)
    ref_part, ref_overall = read_refs(manifest, split)
    coeffs = {}
    for p in PARTS:
        pr = [(s, v) for s, q, v in rows if q == p and (s, p) in ref_part]
        coeffs[p] = fit_line([v for _, v in pr], [ref_part[(s, p)] for s, _ in pr])
        print(f"{p}: n={len(pr)} m={coeffs[p][0]:.4f} b={coeffs[p][1]:.4f}")
    cal = [(s, q, coeffs[q][0] * v + coeffs[q][1]) for s, q, v in rows if q in coeffs]
    ov = {s: v for s, (v, n) in overall_from_parts(cal).items() if n == len(PARTS) and s in ref_overall}
    coeffs["overall"] = fit_line(list(ov.values()), [ref_overall[s] for s in ov])
    print(f"overall: n={len(ov)} m={coeffs['overall'][0]:.4f} b={coeffs['overall'][1]:.4f}")
    json.dump({k: list(v) for k, v in coeffs.items()}, open(out, "w"), indent=1)
    print(f"saved {out}")


def apply(preds, calib, out, lo=None, hi=None):
    c = json.load(open(calib))
    clip = (lambda x: min(max(x, lo), hi)) if lo is not None else (lambda x: x)
    rows = read_preds(preds)
    cal = [(s, q, clip(c[q][0] * v + c[q][1])) for s, q, v in rows if q in PARTS]
    ov = overall_from_parts(cal)
    with open(out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["submission", "part", "pred", "pred_cal"])
        raw = {(s, q): v for s, q, v in rows}
        for s, q, v in cal:
            w.writerow([s, q, raw[(s, q)], v])
        raw_ov = overall_from_parts(rows)
        for s, (v, n) in ov.items():  # overall only for submissions with all four parts
            if n == len(PARTS):
                w.writerow([s, "overall", raw_ov[s][0], clip(c["overall"][0] * v + c["overall"][1])])
    print(f"wrote {out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    a = sp.add_parser("fit")
    a.add_argument("--preds", required=True); a.add_argument("--manifest", required=True)
    a.add_argument("--split", default="dev"); a.add_argument("--out", required=True)
    b = sp.add_parser("apply")
    b.add_argument("--preds", required=True); b.add_argument("--calib", required=True)
    b.add_argument("--out", required=True)
    b.add_argument("--clip", nargs=2, type=float, metavar=("LO", "HI"), help="optional output range")
    args = ap.parse_args()
    if args.cmd == "fit":
        fit(args.preds, args.manifest, args.split, args.out)
    else:
        apply(args.preds, args.calib, args.out, *(args.clip or (None, None)))
