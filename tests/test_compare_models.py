import numpy as np
import compare_models as cm


def test_clearly_better_and_comparable():
    rng = np.random.default_rng(0)
    y = rng.standard_normal(300)
    good, noise = y + 0.1 * rng.standard_normal(300), rng.standard_normal(300)
    r = cm.paired_bootstrap(y, good, noise, n=500)
    assert r["diff"] > 0.5 and r["ci95"][0] > 0 and cm.claim(r["ci95"]) == "better"
    r2 = cm.paired_bootstrap(y, good, good, n=500)
    assert r2["diff"] == 0 and cm.claim(r2["ci95"]) == "comparable"
    assert cm.claim(cm.paired_bootstrap(y, noise, good, n=500)["ci95"]) == "worse"


def test_align_uses_common_ids(tmp_path):
    import pandas as pd
    for n, ids in (("a", ["1", "2", "3"]), ("b", ["2", "3", "4"])):
        pd.DataFrame({"id": ids, "score": [1, 2, 3], "scale": "si", "pred_si": [1.0, 2, 3]}).to_csv(tmp_path / f"{n}.csv", index=False)
    df = cm.align({"a": str(tmp_path / "a.csv"), "b": str(tmp_path / "b.csv")})
    assert sorted(df["id"]) == ["2", "3"] and {"pred_a", "pred_b"} <= set(df.columns)
