#!/usr/bin/env python3
"""Score responses locally with the MLX LoRA adapter (Apple Silicon).

Grid probabilities come from ONE prefill pass over prompt + '{"score": ' (digit tokens read off the
last position), plus four 2-token continuations on the cached prompt to read the half-point digit.
The prompt is never re-processed. P(grid value) is renormalised over GRID 2.0..5.5.

  python scripts/predict_mlx.py --manifest data/si_manifest.csv --asr data/asr_si_parts.csv \
      --split dev --adapter runs/mlx_qwen3b --out results/pred_si_dev.csv --overall

Chen (split "test") is refused unless --frozen is passed: score it once, after everything is frozen.
"""
import argparse, os
import numpy as np
import pandas as pd
import mlx.core as mx
from mlx_lm import load
from mlx_lm.models.cache import make_prompt_cache, trim_prompt_cache
from mlx_common import BASE, GRID, messages


def digit_ids(tok):
    ids = {}
    for ch in "012345.":
        t = tok.encode(ch, add_special_tokens=False)
        assert len(t) == 1, f"{ch!r} is not a single token"
        ids[ch] = t[0]
    return ids


def prefix_ids(tok, text):
    """Token ids of chat prompt + '{"score": ', cut right before the first score digit."""
    full = tok.encode(text + '{"score": 2.0}', add_special_tokens=False)
    dot = tok.encode(".", add_special_tokens=False)[0]
    pos = max(i for i, t in enumerate(full) if t == dot)  # the '.' inside the score
    assert tok.decode([full[pos - 1]]) == "2", "unexpected score tokenisation"
    return full[: pos - 1]


def main(a):
    if a.split == "test" and not a.frozen:
        raise SystemExit("Refusing to score Chen (split 'test') without --frozen.")
    m = pd.read_csv(a.manifest, dtype={"id": str})
    m = m[m["split"] == a.split].merge(pd.read_csv(a.asr, dtype={"id": str})[["id", "transcript_asr"]], on="id")
    if a.ids:
        m = m[m["id"].isin(pd.read_csv(a.ids, dtype=str)["id"])]
    if a.limit:
        m = m.head(a.limit)
    print(f"scoring {len(m)} responses", flush=True)

    model, tok = load(a.base, adapter_path=a.adapter)
    D = digit_ids(tok)
    first = [D[c] for c in "2345"]
    second = [D["0"], D["5"]]
    part_path = a.out + ".partial"
    rows = pd.read_csv(part_path, dtype={"id": str}).to_dict("records") if os.path.exists(part_path) else []
    done = {r["id"] for r in rows}
    if done:
        print(f"resuming: {len(done)} already scored", flush=True)
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    for i, r in enumerate(m.itertuples()):
        if r.id in done:
            continue
        text = tok.apply_chat_template(messages(r.transcript_asr), tokenize=False, add_generation_prompt=True)
        pre = prefix_ids(tok, text)
        cache = make_prompt_cache(model)
        lg = model(mx.array([pre]), cache=cache)[0, -1].astype(mx.float32)
        p1 = mx.softmax(lg[mx.array(first)]).tolist()  # restricted to the four score digits
        joint = []
        for d, pd_ in zip(first, p1):
            l2 = model(mx.array([[d, D["."]]]), cache=cache)[0, -1].astype(mx.float32)
            p2 = mx.softmax(l2[mx.array(second)]).tolist()
            joint += [pd_ * p2[0], pd_ * p2[1]]
            trim_prompt_cache(cache, 2)
        p = np.array(joint) / sum(joint)  # order: 2.0,2.5,3.0,...,5.5 == GRID
        rows.append({"id": r.id, "score": r.score, "scale": r.scale, "test_id": r.test_id, "part": r.part,
                     "overall": r.overall, "pred_si": float((p * np.array(GRID)).sum()),
                     "pred_si_argmax": GRID[int(p.argmax())]})
        if (i + 1) % 100 == 0:
            pd.DataFrame(rows).to_csv(part_path, index=False)
            print(f"{i+1}/{len(m)}", flush=True)
    out = pd.DataFrame(rows)
    out.to_csv(a.out, index=False)
    if os.path.exists(part_path):
        os.remove(part_path)
    print(f"wrote {a.out}")
    if a.overall:
        g = out.groupby("test_id")
        ov = g.agg(n_parts=("part", "nunique"), pred_si=("pred_si", "mean"), score=("overall", "first")).reset_index()
        ov = ov[ov["n_parts"] == 4].rename(columns={"test_id": "id"})
        ov["scale"] = "si"
        path = a.out.replace(".csv", "_overall.csv")
        ov[["id", "score", "scale", "pred_si"]].to_csv(path, index=False)
        print(f"wrote {path} ({len(ov)} tests with all 4 parts)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True); ap.add_argument("--asr", required=True)
    ap.add_argument("--split", required=True); ap.add_argument("--adapter", default=None)
    ap.add_argument("--out", required=True); ap.add_argument("--base", default=BASE)
    ap.add_argument("--ids", help="CSV with an id column to restrict to"); ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--overall", action="store_true"); ap.add_argument("--frozen", action="store_true")
    main(ap.parse_args())
