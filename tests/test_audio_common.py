import numpy as np, soundfile as sf
from audio_common import SR, load_audio


def test_stereo_44k_becomes_mono_16k(tmp_path):
    t = np.linspace(0, 1, 44100, endpoint=False)
    x = np.stack([np.sin(2 * np.pi * 440 * t), np.sin(2 * np.pi * 880 * t)], axis=1).astype("float32")
    p = tmp_path / "a.wav"; sf.write(p, x, 44100)
    y = load_audio(str(p))
    assert y.ndim == 1 and y.dtype == np.float32 and abs(len(y) - SR) <= 1


def test_16k_mono_unchanged_length(tmp_path):
    p = tmp_path / "b.wav"; sf.write(p, np.zeros(8000, dtype="float32"), SR)
    assert len(load_audio(str(p))) == 8000
