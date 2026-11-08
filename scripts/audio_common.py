"""Audio loading and fixed constants for the audio/fluency pipeline (docs/superpowers/specs/2026-11-09-audio-fusion-scorer-design.md)."""
import numpy as np
import soundfile as sf
from scipy.signal import resample_poly
from math import gcd

SR = 16000
CHUNK_S = 30   # encoder window length
CAP_S = 480    # audio beyond this is ignored (Chen recordings are <= 440 s)


def load_audio(path: str) -> np.ndarray:
    """Read any audio file as float32 mono at 16 kHz."""
    x, sr = sf.read(path, dtype="float32", always_2d=True)
    x = x.mean(axis=1)
    if sr != SR:
        g = gcd(sr, SR)
        x = resample_poly(x, SR // g, sr // g).astype("float32")
    return x
