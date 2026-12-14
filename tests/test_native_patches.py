import numpy as np
import pytest

from channel_interpretation.native_patches import BalancedNativeSampler, pad_native, predict_native, window_starts


def sample(split='train'):
    target = np.full((19, 63), 255, np.int64)
    for code in range(6):
        target[2 + code, 3 + code * 9] = code
    return dict(split=split, inline=101, image=np.zeros((5, 19, 63), np.float32), target=target)


def test_native_padding_preserves_every_annotation_and_ignores_padding():
    original = sample()
    image, target = pad_native(original['image'], original['target'])
    assert image.shape == (5, 32, 63)
    np.testing.assert_array_equal(target[:19], original['target'])
    assert (target[19:] == 255).all()
    assert sum((target == k).sum() for k in range(6)) == 6


def test_sampler_never_uses_validation_or_converts_unknown_to_a_class():
    with pytest.raises(ValueError, match='Only training'):
        BalancedNativeSampler([sample('validation')], 16, 12)
    source = sample()
    original = source['target'].copy()
    sampler = BalancedNativeSampler([source], 16, 12)
    for code in range(6):
        for _ in range(10):
            image, target, inline = sampler.draw(code, augment=True)
            assert (target == code).any()
            assert set(np.unique(target)) <= {0, 1, 2, 3, 4, 5, 255}
            assert inline == 101 and np.isfinite(image).all()
    np.testing.assert_array_equal(source['target'], original)


def test_overlap_inference_preserves_probability_and_covers_end_samples():
    import torch

    class Model(torch.nn.Module):
        def forward(self, x):
            out = torch.zeros((len(x), 6, *x.shape[-2:]))
            out[:, 2] = 2
            return dict(unit_logits=out)

    result = predict_native(Model(), np.zeros((5, 19, 63), np.float32), 16, 8, 3)
    assert result.shape == (6, 19, 63)
    np.testing.assert_allclose(result.sum(0), 1, atol=1e-6)
    assert (result.argmax(0) == 2).all()
    np.testing.assert_allclose(result[:, 0, 0], result[:, -1, -1], atol=1e-6)
    starts = window_starts(63, 16, 8)
    assert starts[0] == 0 and starts[-1] == 47
