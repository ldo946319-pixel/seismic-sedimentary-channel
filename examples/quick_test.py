"""CPU-only quick check using synthetic arrays; no data files or weights required.

Run from the repository root: python examples/quick_test.py
This checks implementation behavior, not manuscript accuracy or reproducibility.
"""
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
sys.path.insert(0, str(ROOT / 'scripts'))

import numpy as np
import torch
from channel_interpretation.model import build_model
from channel_interpretation.native_patches import pad_native
from channel_interpretation.corrected_training import logarithmic_support_pool
from build_voxel_channel_bodies_20261103 import extract


def main():
    started = time.perf_counter()
    torch.set_num_threads(2)
    torch.manual_seed(42)
    rng = np.random.default_rng(42)

    # Five synthetic adjacent sections retain the manuscript time sampling.
    image = rng.uniform(-1, 1, (5, 136, 256)).astype(np.float32)
    padded = pad_native(image)
    assert padded.shape == (5, 144, 256)
    model = build_model({'model': {
        'in_channels': 5, 'num_unit_classes': 6, 'num_boundary_classes': 3,
        'base_channels': 8, 'dropout': 0.2, 'normalization': 'batch',
    }})
    model.eval()
    with torch.inference_mode():
        logits = model(torch.from_numpy((padded + 1) * .5)[None])['unit_logits']
        probability = torch.softmax(logits, dim=1)[0, :, :136].numpy()
    assert probability.shape == (6, 136, 256)
    assert np.isfinite(probability).all()
    np.testing.assert_allclose(probability.sum(axis=0), 1, atol=1e-6)
    print('[PASS] Five-section input, reflection padding, six-class forward prediction')

    prior = rng.uniform(.1, 1, probability.shape).astype(np.float32)
    prior /= prior.sum(axis=0, keepdims=True)
    valid = np.ones(probability.shape[1:], dtype=bool)
    valid[:, :8] = False
    weight = np.full(valid.shape, .25, dtype=np.float32)
    fused = logarithmic_support_pool(probability, prior, weight, valid)
    np.testing.assert_allclose(fused[:, valid].sum(axis=0), 1, atol=1e-6)
    assert np.all(fused[:, ~valid] == 0)
    zero_weight = logarithmic_support_pool(probability, prior, np.zeros_like(weight), valid)
    np.testing.assert_allclose(zero_weight[:, valid], probability[:, valid], atol=1e-6)
    expected = probability ** .75 * prior ** .25
    expected /= expected.sum(axis=0, keepdims=True)
    np.testing.assert_allclose(fused[:, valid], expected[:, valid], atol=1e-6)
    print('[PASS] Log-domain fusion, normalization, zero-weight fallback, outer mask')

    # Exactly 80 voxels across four layers, with one strong seed, must survive.
    scores = np.zeros((16, 8, 16), dtype=np.float32)
    scores[1:5, 1:5, 1:6] = .65
    scores[2, 2, 2] = .9
    scores[12, 6, 12] = .95  # Isolated strong voxel is too small.
    mask = np.ones((16, 16), dtype=bool)
    body, _, components = extract(scores, mask, .6, .8)
    assert body.sum() == 80 and len(components) == 1
    assert components[0]['layer_count'] == 4
    assert not body[12, 6, 12]
    scores[2, 2, 2] = .65  # Weak region without a seed must be rejected.
    assert not extract(scores, mask, .6, .8)[0].any()
    print('[PASS] 3-D connectivity, strong seed, minimum 80 voxels and four layers')
    print(f'ALL QUICK CHECKS PASSED ({time.perf_counter() - started:.2f} s, CPU)')
    print('Synthetic demonstration only; no paper metrics are reproduced.')


if __name__ == '__main__':
    main()
