import numpy as np, pytest, torch
from transformers import WavLMConfig, WavLMModel
import extract_wavlm as ew
from audio_common import SR


@pytest.fixture(scope="module")
def tiny():
    torch.manual_seed(0)
    cfg = WavLMConfig(hidden_size=32, num_hidden_layers=2, num_attention_heads=2, intermediate_size=64,
                      conv_dim=(16,) * 7, conv_stride=(5, 2, 2, 2, 2, 2, 2), conv_kernel=(10, 3, 3, 3, 3, 2, 2),
                      num_conv_pos_embeddings=16, num_conv_pos_embedding_groups=2, num_buckets=16, max_bucket_distance=32,
                      feat_extract_norm="layer", do_stable_layer_norm=False)
    return WavLMModel(cfg).eval()


def test_shape_dtype_and_manual_pooling(tiny):
    rng = np.random.default_rng(0)
    a, b = (rng.standard_normal(SR * 2).astype("float32") for _ in range(2))
    out = ew.extract_response(tiny, [a, b], chunk_s=30, cap_s=480)
    assert out.shape == (2, 3, 32) and out.dtype == np.float16
    hs = [torch.stack(tiny(torch.from_numpy(ew.normalise(x))[None], output_hidden_states=True).hidden_states)[:, 0] for x in (a, b)]
    allf = torch.cat(hs, dim=1)                       # [L+1, T, D]
    assert np.allclose(out[0].astype("float32"), allf.mean(1).detach().numpy(), atol=2e-3)
    assert np.allclose(out[1].astype("float32"), allf.std(1, unbiased=False).detach().numpy(), atol=2e-3)


def test_short_and_silent_audio_are_finite(tiny):
    for x in (np.zeros(SR // 5, dtype="float32"), np.zeros(SR * 2, dtype="float32"), np.zeros(10, dtype="float32")):
        assert np.isfinite(ew.extract_response(tiny, [x])).all()


def test_audio_beyond_cap_is_ignored(tiny):
    rng = np.random.default_rng(1)
    x = rng.standard_normal(SR * 6).astype("float32")
    capped = ew.extract_response(tiny, [x], chunk_s=2, cap_s=4)
    ref = ew.extract_response(tiny, [x[: SR * 4]], chunk_s=2, cap_s=4)
    assert np.array_equal(capped, ref)
