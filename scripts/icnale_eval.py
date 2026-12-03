#!/usr/bin/env python3
"""ICNALE-SM scoring (PROTOCOL_icnale_frozen.md), run once. Speaker = mean of recording-level predictions; level code 1-4;
948 learners (TWN_080/090 CONFLICT excluded); ENS descriptive only. Stacks fitted on S&I dev (W = large60), no refitting.
Paired speaker bootstrap (2000). -> results/icnale/icnale_runs.json (local only)."""
import json, os, pickle, re, subprocess, sys
import numpy as np, pandas as pd
from scipy.stats import spearmanr, kendalltau
sys.path.insert(0, os.path.dirname(__file__))
from fusion import FLUENCY_COLS, frame, fit_stack
from pron_fusion import P_COLS
from pron_eval_oe_chen import heads_on, boot
from large_eval_heads import ens

if subprocess.run(["git", "ls-files", "--error-unmatch", "PROTOCOL_icnale_frozen.md"], capture_output=True).returncode:
    sys.exit("refusing: protocol not committed")
H = os.path.expanduser("~/icnale")
dev = frame("results/kaggle/pred_si_dev.csv", "results/audio/pred_audio_large60_dev.csv", "data/fluency_dev.csv")
dev = dev.merge(pd.read_csv("data/pron/pron_si_dev.csv", dtype={"id": str}), on="id")

# recording-level inputs (blind)
r = pd.read_csv("results/kaggle/pred_icnale.csv", dtype={"id": str})[["id", "pred_si"]].rename(columns={"pred_si": "text"})
r = r.merge(pd.read_csv("data/fluency_icnale.csv", dtype={"id": str})[["id", *FLUENCY_COLS]], on="id")
r = r.merge(heads_on(os.path.expanduser("~/sandi-pron/icnale_gop")), on="id", how="left")
r["audio"] = ens("large60", np.stack([np.load(f"data/audio_feats/large_cap60/icnale/{i}.npz")["x"] for i in r.id]).astype("float32"))
n_missing = int(r[P_COLS + FLUENCY_COLS].isna().any(axis=1).sum())
r = r.dropna()
SETS = {"T": ["text"], "W": ["audio"], "P": P_COLS, "W+F+P": ["audio", *FLUENCY_COLS, *P_COLS],
        "T+W+F": ["text", "audio", *FLUENCY_COLS], "T+W+F+P": ["text", "audio", *FLUENCY_COLS, *P_COLS]}
for k, c in SETS.items():
    r[k] = r[c[0]] if k in ("T", "W") else fit_stack(dev[c].to_numpy(), dev["score"].to_numpy()).predict(r[c].to_numpy())
r["speaker_id"] = r.id.str.rsplit("_", n=1).str[0]
r["task"] = r.id.str.rsplit("_", n=1).str[1]

# speaker level + labels (joined only now)
lab = pd.read_csv(f"{H}/manifest/labels/levels.csv", dtype=str)
key = pd.read_csv(f"{H}/manifest/labels/key.csv", dtype=str)
key["speaker_id"] = key.recording_id.str.rsplit("_", n=1).str[0]
key["country"] = key.original_file.str.split("_").str[1]
key["num"] = key.original_file.str.split("_").str[3].astype(int)
spk = key.drop_duplicates("speaker_id")[["speaker_id", "country", "num"]]
s = r.groupby("speaker_id")[list(SETS)].mean().reset_index().merge(lab, on="speaker_id").merge(spk, on="speaker_id")
learn = s[(s.is_native == "0") & (s.level != "CONFLICT")].copy()
learn["y"] = learn.level_code.astype(float)
y, g = learn.y.to_numpy(), learn.speaker_id.to_numpy()
out = {"n_recordings_dropped_missing_features": n_missing, "n_learners": len(learn)}

def run(df, name):
    yy, gg = df.y.to_numpy(), df.speaker_id.to_numpy()
    res = boot(yy, {k: df[k].to_numpy() for k in SETS}, gg, ref="T")
    for k in SETS:
        res[k]["kendall_tau_b"] = float(kendalltau(yy, df[k]).correlation)
    print(f"\n{name} (n={len(df)})")
    for k, v in res.items():
        d = v.get("diff_vs_T")
        print(f"  {k:8s} rho {v['spearman']:.3f} [{v['ci95'][0]:.3f}, {v['ci95'][1]:.3f}] tau {v['kendall_tau_b']:.3f}"
              + (f"  vs T {d['diff']:+.3f} [{d['ci95'][0]:+.3f}, {d['ci95'][1]:+.3f}] {d['verdict']}" if d else ""))
    return res

out["main"] = run(learn, "MAIN: 948 learners")
out["sens_no_PAK090_100"] = run(learn[~((learn.country == "PAK") & learn.num.between(90, 100))], "SENS: without PAK_090-100")
out["mean_by_level"] = learn.groupby("level")[list(SETS)].mean().round(3).to_dict()
print("\nmean prediction by level:\n", learn.groupby("level")[["T", "W", "T+W+F+P"]].mean().round(2))
ens_ = s[s.is_native == "1"]
out["ENS_mean"] = ens_[list(SETS)].mean().round(3).to_dict()
print("ENS mean:", {k: round(v, 2) for k, v in out["ENS_mean"].items()})
# descriptive: one recording vs mean of 4; attempt/topic differences (headline)
one = r[r.task == "PTJ1"].set_index("speaker_id")["T+W+F+P"]
out["one_recording_PTJ1_rho"] = float(spearmanr(learn.y, learn.speaker_id.map(one)).correlation)
piv = r.pivot(index="speaker_id", columns="task", values="T+W+F+P").loc[learn.speaker_id]
out["attempt2_minus_1"] = float(((piv.PTJ2 + piv.SMK2) - (piv.PTJ1 + piv.SMK1)).mean() / 2)
out["topic_SMK_minus_PTJ"] = float(((piv.SMK1 + piv.SMK2) - (piv.PTJ1 + piv.PTJ2)).mean() / 2)
out["per_country_rho_headline"] = {c: float(spearmanr(d.y, d["T+W+F+P"]).correlation) for c, d in learn.groupby("country") if len(d) > 20}
print("one recording rho", round(out["one_recording_PTJ1_rho"], 3), "| attempt2-1", round(out["attempt2_minus_1"], 3),
      "| SMK-PTJ", round(out["topic_SMK_minus_PTJ"], 3))
print("per country:", {k: round(v, 2) for k, v in out["per_country_rho_headline"].items()})
os.makedirs("results/icnale", exist_ok=True)
json.dump(out, open("results/icnale/icnale_runs.json", "w"), indent=1, default=float)
