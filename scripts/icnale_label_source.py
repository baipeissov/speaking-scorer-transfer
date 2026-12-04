#!/usr/bin/env python3
"""ICNALE secondary analysis pre-specified in PROTOCOL_icnale_frozen.md (Label source): Spearman with the level for the 380
learners with an external test vs the 568 without (sensitivity: CHN_068/084/099, score but no test name, counted as tested);
Spearman with the (L&R) TOEIC score among the 237. Same speaker predictions as icnale_eval.py. Descriptive; unpaired bootstrap
of the group difference (2000, speakers). -> results/icnale/label_source.json (local only)."""
import json, os, sys
import numpy as np, pandas as pd
from scipy.stats import spearmanr
sys.path.insert(0, os.path.dirname(__file__))
from fusion import FLUENCY_COLS, frame, fit_stack
from pron_fusion import P_COLS
from pron_eval_oe_chen import heads_on
from large_eval_heads import ens

H = os.path.expanduser("~/icnale")
dev = frame("results/kaggle/pred_si_dev.csv", "results/audio/pred_audio_large60_dev.csv", "data/fluency_dev.csv")
dev = dev.merge(pd.read_csv("data/pron/pron_si_dev.csv", dtype={"id": str}), on="id")
r = pd.read_csv("results/kaggle/pred_icnale.csv", dtype={"id": str})[["id", "pred_si"]].rename(columns={"pred_si": "text"})
r = r.merge(pd.read_csv("data/fluency_icnale.csv", dtype={"id": str})[["id", *FLUENCY_COLS]], on="id")
r = r.merge(heads_on(os.path.expanduser("~/sandi-pron/icnale_gop")), on="id", how="left")
r["audio"] = ens("large60", np.stack([np.load(f"data/audio_feats/large_cap60/icnale/{i}.npz")["x"] for i in r.id]).astype("float32"))
r = r.dropna()
SETS = {"T": ["text"], "W": ["audio"], "T+W+F+P": ["text", "audio", *FLUENCY_COLS, *P_COLS]}
for k, c in SETS.items():
    r[k] = r[c[0]] if k in ("T", "W") else fit_stack(dev[c].to_numpy(), dev["score"].to_numpy()).predict(r[c].to_numpy())
r["speaker_id"] = r.id.str.rsplit("_", n=1).str[0]
lab = pd.read_csv(f"{H}/manifest/labels/levels.csv", dtype=str)
key = pd.read_csv(f"{H}/manifest/labels/key.csv", dtype=str)
key["speaker_id"] = key.recording_id.str.rsplit("_", n=1).str[0]
key["country"] = key.original_file.str.split("_").str[1]
key["num"] = key.original_file.str.split("_").str[3].astype(int)
spk = key.drop_duplicates("speaker_id")[["speaker_id", "country", "num"]]
s = r.groupby("speaker_id")[list(SETS)].mean().reset_index().merge(lab, on="speaker_id").merge(spk, on="speaker_id")
L = s[(s.is_native == "0") & (s.level != "CONFLICT")].copy()
L["y"] = L.level_code.astype(float)
t = pd.read_csv(f"{H}/icnale_sm_external_tests_948.csv")
L = L.merge(t, on=["country", "num"], how="left", validate="1:1")
assert len(L) == 948 and L.has_external_test.notna().all(), "survey join failed"
L["tested_sens"] = L.has_external_test.astype(bool) | ((L.country == "CHN") & L.num.isin([68, 84, 99]))

rng = np.random.default_rng(0)
def rho(d, k): return float(spearmanr(d.y, d[k]).correlation)
def split(col):
    a, b = L[L[col]], L[~L[col]]
    o = {"n_tested": len(a), "n_untested": len(b)}
    for k in SETS:
        bs = [rho(a.sample(len(a), replace=True, random_state=rng.integers(1e9)), k)
              - rho(b.sample(len(b), replace=True, random_state=rng.integers(1e9)), k) for _ in range(2000)]
        o[k] = {"tested": rho(a, k), "untested": rho(b, k), "diff": rho(a, k) - rho(b, k),
                "ci95": [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]}
    return o
L["tested_main"] = L.has_external_test.astype(bool)
out = {"main": split("tested_main"), "sens_CHN068_084_099_tested": split("tested_sens")}
T = L[L.test_name == "TOEIC"]
out["toeic"] = {"n": len(T), "rho_level_vs_toeic": float(spearmanr(T.y, T.toeic_score).correlation),
                **{f"rho_{k}_vs_toeic": float(spearmanr(T[k], T.toeic_score).correlation) for k in SETS},
                **{f"rho_{k}_vs_level": rho(T, k) for k in SETS}}
out["tested_share_by_country"] = L.groupby("country").tested_main.mean().round(2).to_dict()
# within mixed countries only (both groups >= 15), to separate label source from country
mix = [c for c, d in L.groupby("country") if d.tested_main.sum() >= 15 and (~d.tested_main).sum() >= 15]
out["within_mixed_countries"] = {c: {g: {"n": int(len(d)), "rho_T+W+F+P": rho(d, "T+W+F+P")} for g, d in
                                     (("tested", L[(L.country == c) & L.tested_main]), ("untested", L[(L.country == c) & ~L.tested_main]))}
                                 for c in mix}
os.makedirs("results/icnale", exist_ok=True)
json.dump(out, open("results/icnale/label_source.json", "w"), indent=1)
print(json.dumps(out, indent=1))
