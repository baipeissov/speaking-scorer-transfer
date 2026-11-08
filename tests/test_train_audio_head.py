import numpy as np, torch
from scipy.stats import spearmanr
import train_audio_head as th


def synth(n, seed):
    rng = np.random.default_rng(seed)
    x = rng.standard_normal((n, 2, 6, 16)).astype("float32")
    y = 3.75 + 0.8 * np.tanh(x[:, 0, 3, :4].sum(1) / 2)       # signal lives in layer 3 only
    return x, y.astype("float32")


def test_head_learns_layer3_signal():
    xtr, ytr = synth(1500, 0); xdv, ydv = synth(300, 1); xte, yte = synth(300, 2)
    model, best = th.train_head(xtr, ytr, xdv, ydv, seed=0, epochs=150, hidden=64, lr=3e-3, patience=15)
    assert best > 0.85
    assert spearmanr(th.predict(model, xte), yte).correlation > 0.85
    assert int(torch.softmax(model.layer_w, 0).argmax()) == 3


def test_predict_shape_and_finite():
    x, y = synth(10, 3)
    model, _ = th.train_head(x, y, x, y, seed=1, epochs=2, hidden=8)
    p = th.predict(model, x)
    assert p.shape == (10,) and np.isfinite(p).all()
