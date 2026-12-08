#!/usr/bin/env python3
"""PROTOCOL_open_model_frozen.md runs O1-O4 (Alem), each scored once with Daniyal's package open_model_v1 (SHA-256 in the protocol).
Inputs are the cached outputs of the same extractors the package calls (sec. 3): WavLM-large cap-60 .npz, fluency CSVs, GOP from
src/pron/extract.py with the set's frozen ASR transcript (S&I eval: part-level, files joined in file_id order, as the package would).
Comparator: S&I-trained T+W+F (large60 W, stack on S&I dev). Paired bootstrap, claim rule sec. 6.
-> results/open_model/open_runs.json (local only). Only summary numbers go to Daniyal."""
import json, os, pickle, subprocess, sys
import numpy as np, pandas as pd
from scipy.stats import spearmanr, kendalltau
sys.path.insert(0, os.path.dirname(__file__))
PKG = os.path.expanduser("~/open_model_v1/open_model_v1")
sys.path.insert(0, PKG)
from core import FLU_COLS, load_gop, predict_all
from fusion import FLUENCY_COLS, frame
from pron_eval_oe_chen import boot, stack_pred, OE
from large_eval_heads import ens

REF = "origin/open-model-protocol"
if subprocess.run(["git", "cat-file", "-e", f"{REF}:PROTOCOL_open_model_frozen.md"]).returncode and \
        subprocess.run(["git", "ls-files", "--error-unmatch", "PROTOCOL_open_model_frozen.md"], capture_output=True).returncode:
    sys.exit("refusing: open-model protocol not found")
REPO = os.getcwd()
model = pickle.load(open(f"{PKG}/open_model_v1.pkl", "rb"))
TWF = ["text", "audio", *FLUENCY_COLS]
dev = frame("results/kaggle/pred_si_dev.csv", "results/audio/pred_audio_large60_dev.csv", "data/fluency_dev.csv")


def open_pred(ids, wset, flu_csv, gop_dir):
    Xw = np.stack([np.load(f"data/audio_feats/large_cap60/{wset}/{i}.npz")["x"] for i in ids]).astype("float32")
    F = pd.read_csv(flu_csv, dtype={"id": str}).drop_duplicates("id").set_index("id").reindex(ids)
    P = load_gop(os.path.expanduser(gop_dir)).reindex(ids)
    n_missing = {"F": int(F[FLU_COLS].isna().all(1).sum()), "P": int(P.isna().all(1).sum())}
    o = predict_all(model, Xw, F, P, REPO)
    o.index = list(ids)
    return o, n_missing


PAIRS = [("open", "T+W+F"), ("abl_W", "W_SI"), ("open", "W+F_SI")]  # sec. 6 primary; addendum A (a), (b)


def refs(te):
    return {"T+W+F": stack_pred(dev, te, TWF), "W_SI": te.audio.to_numpy(), "W+F_SI": stack_pred(dev, te, ["audio", *FLUENCY_COLS])}


def verdict(ci): return "better" if ci[0] > 0 else "worse" if ci[1] < 0 else "comparable"


def compare(y, o, rf, groups=None, df=None):
    preds = {"open": o.open_total.to_numpy(), "omz": o.omz.to_numpy(),
             **{f"abl_{v}": o[f"total_{v}"].to_numpy() for v in ("W", "F", "P", "W+F")}, **rf}
    if groups is None:  # S&I: test-taker cluster bootstrap
        sub = df["id"].str.rsplit("-", n=1).str[0].to_numpy()
    else:
        sub = groups
    res = boot(y, {k: preds[k] for k in ("open", "abl_W", "T+W+F", "W_SI", "W+F_SI")}, sub)
    for k in ("omz", "abl_F", "abl_P", "abl_W+F"):
        res[k] = {"spearman": float(spearmanr(y, preds[k]).correlation)}
    for a, b in PAIRS:
        rb = boot(y, {a: preds[a], b: preds[b]}, sub, ref=b)
        d = rb[a]["diff_vs_" + b]; d["verdict"] = verdict(d["ci95"])
        res[f"{a}_vs_{b}"] = d
    res["open_ci_above_0"] = bool(res["open"]["ci95"][0] > 0)
    return res


out = {}
# O1 S&I eval (n=1200), test-taker cluster bootstrap
e = frame("results/kaggle/pred_si_eval.csv", "results/audio/pred_audio_large60_eval.csv", "data/fluency_eval.csv")
o, out["O1_missing"] = open_pred(e.id.tolist(), "eval", "data/fluency_eval.csv", "~/sandi-pron/si_eval_part_gop")
out["O1"] = compare(e.score.to_numpy(), o, refs(e), df=e); out["O1"]["n"] = len(e)
# O2 Chen (n=45), recording bootstrap
c = frame("results/kaggle/pred_chen.csv", "results/audio/pred_audio_large60_chen.csv", "data/fluency_chen.csv")
o, out["O2_missing"] = open_pred(c.id.tolist(), "chen", "data/fluency_chen.csv", "~/sandi-pron/chen_gop")
out["O2"] = compare(c.score.to_numpy(), o, refs(c), groups=c.id.to_numpy()); out["O2"]["n"] = len(c)
# O4 OpenEnded human test (n=1000), speaker bootstrap; label = mean of Accuracy, Fluency, Prosody (as in its protocol)
h = pd.read_csv(f"{OE}/human_test.csv"); h["id"] = h.wavname.str[:-4]; h["y"] = h[["Accuracy", "Fluency", "Prosody"]].mean(1)
m = pd.read_csv(f"{OE}/meta_data.csv"); m["id"] = m.wavname.str[:-4]
t = pd.read_csv("results/kaggle/pred_oe.csv", dtype={"id": str})[["id", "pred_si"]].rename(columns={"pred_si": "text"})
oe = h[["id", "y"]].merge(m[["id", "user_id"]], on="id").merge(t, on="id")
oe = oe.merge(pd.read_csv("data/fluency_oe.csv", dtype={"id": str})[["id", *FLUENCY_COLS]], on="id").dropna().reset_index(drop=True)
oe["audio"] = ens("large60", np.stack([np.load(f"data/audio_feats/large_cap60/oe/{i}.npz")["x"] for i in oe.id]).astype("float32"))
o, out["O4_missing"] = open_pred(oe.id.tolist(), "oe", "data/fluency_oe.csv", "~/sandi-pron/oe_gop")
out["O4"] = compare(oe.y.to_numpy(), o, refs(oe), groups=oe.user_id.astype(str).to_numpy()); out["O4"]["n"] = len(oe)
# O3 ICNALE: speaker mean of recording predictions; 948 learners; ICNALE frozen rules
H = os.path.expanduser("~/icnale")
r = pd.read_csv("results/kaggle/pred_icnale.csv", dtype={"id": str})[["id", "pred_si"]].rename(columns={"pred_si": "text"})
r = r.merge(pd.read_csv("data/fluency_icnale.csv", dtype={"id": str})[["id", *FLUENCY_COLS]], on="id").dropna().reset_index(drop=True)
r["audio"] = ens("large60", np.stack([np.load(f"data/audio_feats/large_cap60/icnale/{i}.npz")["x"] for i in r.id]).astype("float32"))
for k, v in refs(r).items(): r[k] = v
o, out["O3_missing"] = open_pred(r.id.tolist(), "icnale", "data/fluency_icnale.csv", "~/sandi-pron/icnale_gop")
cols = ["open_total", "omz", *[f"total_{v}" for v in ("W", "F", "P", "W+F")]]
r[cols] = o[cols].to_numpy()
r["speaker_id"] = r.id.str.rsplit("_", n=1).str[0]
lab = pd.read_csv(f"{H}/manifest/labels/levels.csv", dtype=str)
key = pd.read_csv(f"{H}/manifest/labels/key.csv", dtype=str)
key["speaker_id"] = key.recording_id.str.rsplit("_", n=1).str[0]
key["country"] = key.original_file.str.split("_").str[1]; key["num"] = key.original_file.str.split("_").str[3].astype(int)
s = r.groupby("speaker_id")[["T+W+F", "W_SI", "W+F_SI", *cols]].mean().reset_index().merge(lab, on="speaker_id") \
     .merge(key.drop_duplicates("speaker_id")[["speaker_id", "country", "num"]], on="speaker_id")
L = s[(s.is_native == "0") & (s.level != "CONFLICT")].copy(); L["y"] = L.level_code.astype(float)
L = L.rename(columns={c: c.replace("total_", "abl_") for c in cols if c.startswith("total_")})
L["open_total"] = L.open_total
def icn(d):
    o = pd.DataFrame({"open_total": d.open_total.to_numpy(), "omz": d.omz.to_numpy(),
                      **{f"total_{v}": d[f"abl_{v}"].to_numpy() for v in ("W", "F", "P", "W+F")}})
    res = compare(d.y.to_numpy(), o, {k: d[k].to_numpy() for k in ("T+W+F", "W_SI", "W+F_SI")}, groups=d.speaker_id.to_numpy())
    res["kendall_tau_b"] = {k: float(kendalltau(d.y, d[c]).correlation) for k, c in (("open", "open_total"), ("T+W+F", "T+W+F"))}
    res["n"] = len(d)
    return res
out["O3"] = icn(L)
out["O3_sens_no_PAK090_100"] = icn(L[~((L.country == "PAK") & L.num.between(90, 100))])
out["O3_open_mean_by_level"] = L.groupby("level").open_total.mean().round(3).to_dict()

os.makedirs("results/open_model", exist_ok=True)
json.dump(out, open("results/open_model/open_runs.json", "w"), indent=1, default=float)
for k in ("O1", "O2", "O3", "O4"):
    v = out[k]
    print(f"{k} n={v['n']}: " + "  ".join(f"{m} {v[m]['spearman']:.3f}" for m in ("open", "T+W+F", "W_SI", "W+F_SI", "abl_W", "abl_F", "abl_P", "abl_W+F", "omz"))
          + f"  open CI {v['open']['ci95'][0]:.3f}-{v['open']['ci95'][1]:.3f}")
    for a, b in PAIRS:
        d = v[f"{a}_vs_{b}"]; print(f"   {a} vs {b}: {d['diff']:+.3f} [{d['ci95'][0]:+.3f}, {d['ci95'][1]:+.3f}] {d['verdict']}")
print("missing:", {k: out[k] for k in out if k.endswith("_missing")})
