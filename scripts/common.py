"""Shared helpers: manifest format and the FROZEN S&I -> IELTS mapping.

Every dataset is turned into one manifest CSV with these columns:
    id, corpus, split, audio_path, score, scale, transcript_manual
- score: the human label on the corpus's own scale
- scale: "si" (Speak & Improve numeric CEFR scale) or "ielts" (bands)
- transcript_manual: manual transcript if the corpus has one, else empty
ASR output is stored separately (asr.py) and joined on id.
"""
import numpy as np
import pandas as pd

MANIFEST_COLS = ["id", "corpus", "split", "audio_path", "score", "scale", "transcript_manual"]

# ---------------------------------------------------------------------------
# S&I score -> IELTS band mapping. FROZEN 2026-10-28 before any Chen audio was scored
# (see PROTOCOL_chen_frozen.md). Do not change after seeing Chen results.
#
# S&I scale (reference-materials/sla-marks/README.txt; S&I Challenge paper): part scores 2.0-5.5
# in 0.5 steps = CEFR-like grades A2, A2+, B1, B1+, B2, B2+, C1, C1+ (integer = plain level, +0.5 = "+").
# The papers do not say whether an integer score is the start or the middle of the CEFR band.
# Choice (C, main): each half-grade owns a 10-point interval of the Cambridge English Scale (CES,
# 20 points per CEFR level) and is mapped to its midpoint: CES = 20*s + 85
# (B1=145, B2=165, B2+=175, C1=185). Sensitivity: A = level start (+80), B = level middle (+90).
#
# CES -> IELTS: Cambridge Assessment English, "Comparing scores to IELTS: B2 First and C1 Advanced"
# (PDF created Oct 2019): IELTS 5.0=154, 5.5=162, 6.0=169, 6.5=176, 7.0=185, 7.5=191. The table has
# no rows below 5.0 or above 7.5, so outside it we extrapolate linearly with the end-segment slope
# (affects only S&I predictions below 3.45 or above 5.3 under C). CEFR lower bounds on the CES:
# B2=160 and C1=180 are stated in that document (B1=140, C2=200 are not).
# Cambridge caveat: only broad comparability, not exact equivalence; the table is for overall
# B2 First / C1 Advanced scores, not for speaking alone.
# ---------------------------------------------------------------------------
IELTS_BANDS = np.array([5.0, 5.5, 6.0, 6.5, 7.0, 7.5])
CES_ANCHORS = np.array([154.0, 162.0, 169.0, 176.0, 185.0, 191.0])
CES_PER_LEVEL = 20.0
CES_OFFSET_MAIN = 85.0
SENSITIVITY_OFFSETS = {"A_level_start": 80.0, "C_main": 85.0, "B_level_middle": 90.0}


def si_to_ces(x, offset=CES_OFFSET_MAIN):
    return CES_PER_LEVEL * np.asarray(x, dtype=float) + offset


def ces_to_ielts(c):
    """Piecewise linear through the Cambridge anchors; linear extrapolation with end-segment slopes."""
    c = np.asarray(c, dtype=float)
    y = np.interp(c, CES_ANCHORS, IELTS_BANDS)
    lo = (IELTS_BANDS[1] - IELTS_BANDS[0]) / (CES_ANCHORS[1] - CES_ANCHORS[0])
    hi = (IELTS_BANDS[-1] - IELTS_BANDS[-2]) / (CES_ANCHORS[-1] - CES_ANCHORS[-2])
    y = np.where(c < CES_ANCHORS[0], IELTS_BANDS[0] + (c - CES_ANCHORS[0]) * lo, y)
    return np.where(c > CES_ANCHORS[-1], IELTS_BANDS[-1] + (c - CES_ANCHORS[-1]) * hi, y)


def si_to_ielts(x, offset=CES_OFFSET_MAIN):
    """Map S&I scores to IELTS bands (frozen mapping C by default)."""
    return ces_to_ielts(si_to_ces(x, offset))


def round_to_half(x):
    return np.round(np.asarray(x, dtype=float) * 2) / 2


def load_manifest(path):
    df = pd.read_csv(path, dtype={"id": str})
    missing = [c for c in MANIFEST_COLS if c not in df.columns]
    if missing:
        raise ValueError(f"{path} is missing columns: {missing}")
    df["transcript_manual"] = df["transcript_manual"].fillna("")
    return df
