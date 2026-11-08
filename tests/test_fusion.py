import numpy as np
from scipy.stats import spearmanr
import fusion as fu


def data(n, seed):
    rng = np.random.default_rng(seed)
    a, b = rng.standard_normal(n), rng.standard_normal(n)
    y = 0.5 * a + 0.5 * b + 0.05 * rng.standard_normal(n)
    return np.stack([a, b], 1), y


def test_stack_beats_single_inputs_and_weights_balanced():
    Xd, yd = data(400, 0); Xt, yt = data(400, 1)
    both = fu.fit_stack(Xd, yd)
    r_both = spearmanr(both.predict(Xt), yt).correlation
    r_a = spearmanr(fu.fit_stack(Xd[:, :1], yd).predict(Xt[:, :1]), yt).correlation
    r_b = spearmanr(fu.fit_stack(Xd[:, 1:], yd).predict(Xt[:, 1:]), yt).correlation
    assert r_both > max(r_a, r_b) + 0.1
    w = both[-1].coef_
    assert 0.7 < w[0] / w[1] < 1.4


def test_variant_columns():
    assert fu.variant_cols("text") == ["text"]
    assert fu.variant_cols("audio") == ["audio"]
    assert set(fu.variant_cols("all")) == {"text", "audio", *fu.FLUENCY_COLS}
    assert fu.variant_cols("text+audio") == ["text", "audio"]
