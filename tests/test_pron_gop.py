import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from pron.g2p import to_inventory  # noqa: E402
from pron.gop import FEATURE_NAMES, forward_backward, phone_scores, utterance_features  # noqa: E402


def random_logp(T=30, V=6, seed=0):
    x = torch.tensor(np.random.default_rng(seed).normal(size=(T, V)))
    return torch.log_softmax(x, -1).numpy()


@pytest.mark.parametrize("seq", [[1, 2, 3], [1, 1, 2], [4], [2, 2, 2, 5, 5]])
def test_likelihood_matches_torch_ctc(seq):
    logp = random_logp()
    ll, _ = forward_backward(logp, np.array(seq))
    ref = -torch.nn.functional.ctc_loss(torch.tensor(logp)[:, None], torch.tensor([seq]),
                                        torch.tensor([len(logp)]), torch.tensor([len(seq)]),
                                        blank=0, reduction="sum")
    assert ll == pytest.approx(ref.item(), abs=1e-6)


def test_state_posteriors_sum_to_one_each_frame():
    _, gamma = forward_backward(random_logp(), np.array([1, 2, 2, 3]))
    assert np.allclose(np.exp(gamma).sum(1), 1.0)


def test_gop_is_higher_for_the_spoken_phone():
    logp = np.full((12, 4), -8.0)
    logp[:6, 1] = logp[6:, 2] = -0.01
    _, right, _ = phone_scores(logp, np.array([1, 2]))
    _, wrong, _ = phone_scores(logp, np.array([1, 3]))
    assert right[1] > wrong[1] and right[1] <= 0


def test_too_short_audio_gives_nan_vector():
    x = utterance_features(random_logp(T=2), [1, 2, 3], ["p", "t", "k"])
    assert len(x) == len(FEATURE_NAMES) and np.isnan(x).all()


def test_inventory_splits_compounds_and_counts_unknown():
    assert to_inventory(["ɔːɹ", "tʃ", "§"], ["ɔː", "ɹ", "t", "tʃ"]) == (["ɔː", "ɹ", "tʃ"], 1)
