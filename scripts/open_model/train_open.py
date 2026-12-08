"""Train the open model on speechocean762 TRAIN and run the in-domain sanity check O0 on its TEST split.

PROTOCOL_open_model_frozen.md secs. 2-5. Refuses to run unless that protocol is committed in the repo clone.

  .venv/bin/python open_model/train_open.py
Writes package/open_model_v1.pkl and results/o0.json (in-domain numbers only).
"""
import json, os, pickle, subprocess, sys
import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

HOME = os.path.expanduser("~/open-model"); REPO = f"{HOME}/lang-research"
sys.path.insert(0, os.path.dirname(__file__))
from core import FLU_COLS, PRIMARY, TARGETS, VARIANTS, add_repo, load_gop, predict_all  # noqa: E402
add_repo(REPO)
from train_audio_head import train_head  # noqa: E402

if subprocess.run(["git", "-C", REPO, "ls-files", "--error-unmatch", "PROTOCOL_open_model_frozen.md"], capture_output=True).returncode:
    sys.exit("refusing: PROTOCOL_open_model_frozen.md is not committed")
SEEDS, HID = [0, 1, 2], 256


def boot_ci(y, p, spk, n=2000, seed=0):
    rng = np.random.default_rng(seed); u = np.unique(spk); idx = {s: np.where(spk == s)[0] for s in u}
    rs = []
    for _ in range(n):
        i = np.concatenate([idx[s] for s in rng.choice(u, len(u))])
        rs.append(spearmanr(y[i], p[i]).correlation)
    return [float(np.percentile(rs, 2.5)), float(np.percentile(rs, 97.5))]


def ridge(alphas):
    return make_pipeline(StandardScaler(), RidgeCV(alphas=alphas))


# ---- data
sc = json.load(open(f"{HOME}/raw/speechocean762/resource/scores.json"))
man = pd.read_csv(f"{HOME}/manifests/so762.csv", dtype=str)
lab = pd.DataFrame([{"id": i, "split": s, "spk": i.split("_")[-1][:5], **{t: float(sc[i.split("_")[-1]][t]) for t in TARGETS}}
                    for i, s in zip(man.id, man.split)]).set_index("id")
F = pd.read_csv(f"{HOME}/feats/fluency_so762.csv", dtype={"id": str}).drop_duplicates("id").set_index("id").reindex(lab.index)
P = load_gop(f"{HOME}/feats/gop/so762_asr").reindex(lab.index)
Ppr = load_gop(f"{HOME}/feats/gop/so762_prompt").reindex(lab.index)
Xw = np.stack([np.load(f"{HOME}/feats/wavlm-large_cap60/so762/{i}.npz")["x"] for i in lab.index]).astype("float32")
gop_cols = list(P.columns)
print(f"n={len(lab)}  missing F rows {F[FLU_COLS].isna().all(1).sum()}  P rows all-NaN {P.isna().all(1).sum()}", flush=True)

tr = np.where(lab.split == "train")[0]; te = np.where(lab.split == "test")[0]
a_i, b_i = next(GroupShuffleSplit(1, test_size=0.2, random_state=0).split(tr, groups=lab.spk.iloc[tr]))
A, B = tr[a_i], tr[b_i]
f_i, e_i = next(GroupShuffleSplit(1, test_size=0.125, random_state=0).split(A, groups=lab.spk.iloc[A]))
A_fit, A_es = A[f_i], A[e_i]
nspk = lambda ix: lab.spk.iloc[ix].nunique()
print(f"A_fit {len(A_fit)} ({nspk(A_fit)} spk)  A_es {len(A_es)} ({nspk(A_es)})  B {len(B)} ({nspk(B)})  test {len(te)} ({nspk(te)})")
assert not (set(lab.spk.iloc[A]) & set(lab.spk.iloc[B])) and not (set(lab.spk.iloc[A_fit]) & set(lab.spk.iloc[A_es]))

med_F = F[FLU_COLS].iloc[A].median(); med_P = P.iloc[A].median(); med_Ppr = Ppr.iloc[A].median()
Fm = F[FLU_COLS].fillna(med_F).to_numpy(); Pm = P.fillna(med_P).to_numpy(); Pprm = Ppr.fillna(med_Ppr).to_numpy()

model = {"version": "open_model_v1", "protocol": "PROTOCOL_open_model_frozen.md", "gop_cols": gop_cols, "flu_cols": FLU_COLS,
         "medians_F": med_F.to_dict(), "medians_P": med_P.to_dict(), "targets": {}}
res = {"split": {"A_fit": len(A_fit), "A_es": len(A_es), "B": len(B), "test": len(te)}, "O0": {}, "descriptive": {}}
for t in TARGETS:
    y = lab[t].to_numpy("float32")
    states = []
    for s in SEEDS:
        h, best = train_head(Xw[A_fit], y[A_fit], Xw[A_es], y[A_es], seed=s, hidden=HID)
        st = {k: v.detach().numpy().copy() for k, v in h.state_dict().items()}; st["_hidden"] = HID
        states.append(st); print(f"{t} W seed {s}: A_es Spearman {best:.3f}", flush=True)
    fF = ridge(np.logspace(-3, 3, 13)).fit(Fm[A], y[A]); fP = ridge(np.logspace(-3, 3, 13)).fit(Pm[A], y[A])
    m = {"W": states, "F": fF, "P": fP, "stacks": {}}
    from core import w_predict
    wB = w_predict(states, Xw[B], REPO); tB = {"W": wB, "F": fF.predict(Fm[B]), "P": fP.predict(Pm[B])}
    for v, cols in VARIANTS.items():
        m["stacks"][v] = make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-2, 3, 20), cv=5)).fit(
            np.column_stack([tB[c] for c in cols]), y[B])
    pB = m["stacks"][PRIMARY].predict(np.column_stack([tB[c] for c in VARIANTS[PRIMARY]]))
    m["zB"] = (float(pB.mean()), float(pB.std()))
    m["stack_coef"] = {v: m["stacks"][v][-1].coef_.round(4).tolist() for v in VARIANTS}
    model["targets"][t] = m
    print(f"{t} stack coef (W,F,P): {m['stack_coef'][PRIMARY]}", flush=True)

# ---- O0: in-domain test, scored once with the saved model through the same prediction path as the package
idx = lab.index[te]
pred = predict_all(model, Xw[te], F.loc[idx], P.loc[idx], REPO)
spk = lab.spk.iloc[te].to_numpy()
for t in TARGETS:
    y = lab[t].iloc[te].to_numpy()
    res["O0"][t] = {}
    for v in list(VARIANTS) + [f"tower_{c}" for c in "WFP"]:
        p = pred[f"{t}_{v}"].to_numpy()
        res["O0"][t][v] = {"spearman": float(spearmanr(y, p).correlation), "pearson": float(pearsonr(y, p)[0])}
    res["O0"][t][PRIMARY]["spearman_ci95"] = boot_ci(y, pred[f"{t}_{PRIMARY}"].to_numpy(), spk)
yt = lab["total"].iloc[te].to_numpy()
res["descriptive"]["omz_vs_total"] = {"spearman": float(spearmanr(yt, pred["omz"]).correlation), "ci95": boot_ci(yt, pred["omz"].to_numpy(), spk)}
pr = ridge(np.logspace(-3, 3, 13)).fit(Pprm[A], lab["total"].to_numpy()[A]).predict(Pprm[te])
res["descriptive"]["P_tower_prompt_vs_asr_total"] = {"prompt": float(spearmanr(yt, pr).correlation),
                                                     "asr": res["O0"]["total"]["tower_P"]["spearman"]}
res["stack_coef_total"] = model["targets"]["total"]["stack_coef"]

os.makedirs(f"{HOME}/package", exist_ok=True); os.makedirs(f"{HOME}/results", exist_ok=True)
pickle.dump(model, open(f"{HOME}/package/open_model_v1.pkl", "wb"))
pred.assign(y_total=yt).to_csv(f"{HOME}/results/o0_pred_so762_test.csv")
json.dump(res, open(f"{HOME}/results/o0.json", "w"), indent=1)
o = res["O0"]["total"]
print("O0 total:", {v: round(o[v]["spearman"], 3) for v in o}, "CI", np.round(o[PRIMARY]["spearman_ci95"], 3))
print("O0 primary per target:", {t: round(res["O0"][t][PRIMARY]["spearman"], 3) for t in TARGETS})
print("descriptive:", json.dumps(res["descriptive"]))
