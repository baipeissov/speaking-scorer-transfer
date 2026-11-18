"""Alignment-free goodness-of-pronunciation (GOP) features from CTC phone posteriors.

No hard alignment: a CTC forward-backward pass over the canonical phone sequence gives each
canonical phone a soft occupancy per frame. A phone's GOP is its occupancy-weighted mean of
log p(canonical phone) - max log p(any phone), so 0 means it is the best phone in its frames.
"""
import numpy as np
from scipy.special import logsumexp

FEATURE_NAMES = [
    "ctc_logp_per_phone", "ctc_logp_per_frame",
    "gop_mean", "gop_std", "gop_min", "gop_p10", "gop_p25", "gop_p50",
    "gop_frac_below_1", "gop_frac_below_3",
    "gop_vowel_mean", "gop_consonant_mean",
    "occupancy_mean", "occupancy_frac_low", "blank_posterior_mean",
    "n_phones", "n_frames", "phones_per_frame",
]
VOWEL_CHARS = set("aeiouæɑɐɒɔəɚɛɜɝɪʊʌᵻ")
MIN_OCCUPANCY = 1e-3
LOW_OCCUPANCY = 0.5


def _edges(states):
    """For each state s, the allowed predecessors other than s itself (state 2i+1 = phone i)."""
    n = len(states)
    prev = [[] for _ in range(n)]
    for s in range(1, n):
        prev[s].append(s - 1)
        if s % 2 == 1 and s >= 3 and states[s] != states[s - 2]:
            prev[s].append(s - 2)  # phone -> different phone, skipping the blank
    return prev


def forward_backward(logp, phone_ids, blank=0):
    """Return (log-likelihood, gamma), gamma[t, s] = log P(state s at t | canonical sequence)."""
    T = len(logp)
    states = np.full(2 * len(phone_ids) + 1, blank)
    states[1::2] = phone_ids
    S = len(states)
    prev = _edges(states)
    em = logp[:, states]
    a = np.full((T, S), -np.inf)
    b = np.full((T, S), -np.inf)
    a[0, 0] = em[0, 0]
    a[0, 1] = em[0, 1]
    # single-step predecessor arrays, padded with -1 (treated as impossible)
    p1 = np.array([(p + [-1, -1])[0] for p in prev])
    p2 = np.array([(p + [-1, -1])[1] for p in prev])

    def at(v, idx):
        return np.where(idx >= 0, v[np.maximum(idx, 0)], -np.inf)

    for t in range(1, T):
        v = a[t - 1]
        a[t] = em[t] + np.logaddexp(np.logaddexp(v, at(v, p1)), at(v, p2))
    final = np.array([S - 1, S - 2])
    b[T - 1, final] = 0.0
    for t in range(T - 2, -1, -1):
        w = em[t + 1] + b[t + 1]
        r = w.copy()  # stay
        np.logaddexp.at(r, p1[p1 >= 0], w[p1 >= 0])
        np.logaddexp.at(r, p2[p2 >= 0], w[p2 >= 0])
        b[t] = r
    ll = logsumexp(a[T - 1, final])
    return float(ll), a + b - ll


def phone_scores(logp, phone_ids, blank=0):
    """Return (log-likelihood, per-phone GOP, per-phone occupancy in frames)."""
    ll, gamma = forward_backward(logp, phone_ids, blank)
    weights = np.exp(gamma[:, 1::2])
    occ = weights.sum(0)
    competitor = np.delete(logp, blank, axis=1).max(1, keepdims=True)
    margin = logp[:, phone_ids] - competitor
    gop = (weights * margin).sum(0) / np.maximum(occ, MIN_OCCUPANCY)
    return ll, gop, occ


def utterance_features(logp, phone_ids, phones, blank=0):
    """Fixed-length vector in FEATURE_NAMES order; all NaN if the sequence cannot fit the frames."""
    T, N = len(logp), len(phone_ids)
    repeats = sum(a == b for a, b in zip(phone_ids, phone_ids[1:]))
    if N == 0 or T < N + repeats:
        return np.full(len(FEATURE_NAMES), np.nan)
    ll, g, occ = phone_scores(logp, np.asarray(phone_ids), blank)
    vowel = np.array([any(c in VOWEL_CHARS for c in p) for p in phones])
    mean_or_nan = lambda x: float(x.mean()) if len(x) else np.nan
    return np.array([
        ll / N, ll / T,
        g.mean(), g.std(), g.min(), *np.percentile(g, [10, 25, 50]),
        np.mean(g < -1), np.mean(g < -3),
        mean_or_nan(g[vowel]), mean_or_nan(g[~vowel]),
        occ.mean(), np.mean(occ < LOW_OCCUPANCY), float(np.exp(logp[:, blank]).mean()),
        N, T, N / T,
    ], dtype=float)
