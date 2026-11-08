import numpy as np
import fluency_features as ff


def test_single_pause():
    f = ff.segments_to_features([([(0.0, 1.0), (2.0, 3.0)], 3.0)])
    assert f["n_pauses"] == 1 and abs(f["mean_pause"] - 1.0) < 1e-9 and f["long_pause_ratio"] == 1.0
    assert abs(f["speech_time"] - 2.0) < 1e-9 and abs(f["speech_ratio"] - 2 / 3) < 1e-9


def test_short_gap_is_not_a_pause_and_edges_are_not_pauses():
    f = ff.segments_to_features([([(0.5, 1.0), (1.1, 2.0)], 5.0)])
    assert f["n_pauses"] == 0 and f["mean_pause"] == 0.0


def test_no_pause_across_files():
    f = ff.segments_to_features([([(0.0, 1.0)], 2.0), ([(0.0, 1.0)], 2.0)])
    assert f["n_pauses"] == 0 and f["total_time"] == 4.0


def test_no_speech_is_finite():
    f = ff.segments_to_features([([], 2.0)])
    assert all(np.isfinite(v) for v in f.values()) and f["speech_time"] == 0.0
    g = ff.fluency_from_text("", 0.0, 0.0)
    assert all(np.isfinite(v) for v in g.values())


def test_text_features():
    g = ff.fluency_from_text("Um I I think uh it is", speech_time=2.0, total_time=4.0)
    assert g["n_fillers"] == 2 and g["repeat_ratio"] > 0
    assert abs(g["speech_rate"] - 7 / 4.0) < 1e-9 and abs(g["articulation_rate"] - 7 / 2.0) < 1e-9


def test_vad_wrapper_on_silence_is_finite():
    f = ff.fluency_from_audio([np.zeros(16000, dtype="float32")])
    assert f["speech_time"] == 0.0 and np.isfinite(f["total_time"])
