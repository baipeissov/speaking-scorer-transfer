#!/usr/bin/env python3
"""L2-ARCTIC GOP validation (PROTOCOL_l2arctic_frozen.md).
    .venv/bin/python scripts/l2arctic_check.py items   # builds data/pron/l2a_items.csv + data/pron/l2a_per.csv
    .venv/bin/python src/pron/extract.py --list data/pron/l2a_items.csv --out ~/sandi-pron/l2a_gop
    .venv/bin/python scripts/l2arctic_check.py score   # -> results/pron/l2arctic.json
"""
import glob, json, os, re, subprocess, sys
import numpy as np, pandas as pd
from scipy.stats import spearmanr

ROOT = os.path.expanduser("~/l2arctic/data")
GOP = os.path.expanduser("~/sandi-pron/l2a_gop")
L1 = {"ABA": "Arabic", "SKA": "Arabic", "YBAA": "Arabic", "ZHAA": "Arabic", "BWC": "Mandarin", "LXC": "Mandarin", "NCC": "Mandarin",
      "TXHC": "Mandarin", "ASI": "Hindi", "RRBI": "Hindi", "SVBI": "Hindi", "TNI": "Hindi", "HJK": "Korean", "HKK": "Korean",
      "YDCK": "Korean", "YKWK": "Korean", "EBVS": "Spanish", "ERMS": "Spanish", "MBMPS": "Spanish", "NJS": "Spanish",
      "HQTV": "Vietnamese", "PNV": "Vietnamese", "THV": "Vietnamese", "TLV": "Vietnamese"}
SIL = {"", "sil", "sp", "spn"}


def per(tg):
    s = open(tg, encoding="utf-8", errors="replace").read()
    m = re.search(r'name = "phones"(.*?)(?:item \[\d+\]:|\Z)', s, re.S)
    labs = re.findall(r'text = "([^"]*)"', m.group(1)) if m else []
    labs = [l.strip() for l in labs if l.strip().lower() not in SIL]
    err = sum("," in l for l in labs)
    canon = sum(not (l.count(",") == 2 and l.split(",")[2].strip() == "a") for l in labs)  # additions have no canonical phone
    return err, canon


def items():
    rows = []
    for tg in sorted(glob.glob(f"{ROOT}/*/annotation/*.TextGrid")):
        spk, utt = tg.split("/")[-3], os.path.basename(tg)[:-9]
        wav, txt = f"{ROOT}/{spk}/wav/{utt}.wav", f"{ROOT}/{spk}/transcript/{utt}.txt"
        if not (os.path.exists(wav) and os.path.exists(txt)):
            continue
        e, c = per(tg)
        if c >= 5:
            rows.append({"id": f"{spk}_{utt}", "audio": wav, "transcript": open(txt).read().strip(), "spk": spk, "err": e, "canon": c})
    d = pd.DataFrame(rows)
    os.makedirs("data/pron", exist_ok=True)
    d[["id", "audio", "transcript"]].to_csv("data/pron/l2a_items.csv", index=False)
    d["per"] = d.err / d.canon
    d[["id", "spk", "err", "canon", "per"]].to_csv("data/pron/l2a_per.csv", index=False)
    print(f"{len(d)} utterances, {d.spk.nunique()} speakers, mean PER {d.per.mean():.3f}")


def score():
    if subprocess.run(["git", "ls-files", "--error-unmatch", "PROTOCOL_l2arctic_frozen.md"], capture_output=True).returncode:
        sys.exit("refusing: protocol not committed")
    sys.path.insert(0, os.path.dirname(__file__))
    from pron_eval_oe_chen import heads_on
    f = pd.DataFrame(np.load(f"{GOP}/features.npy"), columns=json.load(open(f"{GOP}/feature_names.json")))
    f["id"] = [l.strip() for l in open(f"{GOP}/ids.txt")]
    d = pd.read_csv("data/pron/l2a_per.csv").merge(f[["id", "gop_mean"]], on="id").merge(heads_on(GOP), on="id").dropna()
    rng = np.random.default_rng(0)
    g = {k: np.flatnonzero(d.spk.to_numpy() == k) for k in d.spk.unique()}
    def ci(col):
        v = []
        for _ in range(2000):
            i = np.concatenate([g[k] for k in rng.choice(list(g), len(g))])
            v.append(spearmanr(d[col].to_numpy()[i], d.per.to_numpy()[i]).correlation)
        return [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]
    out = {"n": len(d), "speakers": len(g)}
    for col in ["gop_mean", "P_accuracy"]:
        out[col] = {"spearman": float(spearmanr(d[col], d.per).correlation), "ci95": ci(col)}
    s = d.groupby("spk")[["gop_mean", "per"]].mean()
    out["speaker_level"] = float(spearmanr(s.gop_mean, s.per).correlation)
    d["L1"] = d.spk.map(L1)
    out["by_L1"] = d.groupby("L1")[["per", "gop_mean"]].mean().round(3).to_dict("index")
    print(json.dumps(out, indent=1))
    json.dump(out, open("results/pron/l2arctic.json", "w"), indent=1)


if __name__ == "__main__":
    {"items": items, "score": score}[sys.argv[1]]()
