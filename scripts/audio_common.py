"""Audio loading and fixed constants for the audio/fluency pipeline (docs/superpowers/specs/2026-11-09-audio-fusion-scorer-design.md)."""
import os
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
    if os.environ.get("SIM_TELEPHONE") == "1":
        x = telephone(x)
    return x


def telephone(x: np.ndarray) -> np.ndarray:
    """Simulated telephone channel (ICNALE channel check): 300-3400 Hz band, through 8 kHz, back to 16 kHz."""
    from scipy.signal import butter, sosfiltfilt
    y = resample_poly(x, 1, 2)
    y = sosfiltfilt(butter(6, [300, 3400], btype="band", fs=8000, output="sos"), y)
    return resample_poly(y, 2, 1).astype("float32")
