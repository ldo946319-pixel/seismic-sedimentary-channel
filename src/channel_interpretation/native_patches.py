# Extracted computational definitions for the final manuscript.
from __future__ import annotations
import numpy as np

def window_starts(length: int, width: int, stride: int) -> list[int]:
    if not 0 < stride <= width or length < width:
        raise ValueError('Require length >= width and 0 < stride <= width')
    starts = list(range(0, length - width + 1, stride))
    if starts[-1] != length - width:
        starts.append(length - width)
    return starts

def pad_native(image, target=None, multiple=16):
    """Pad amplitudes by reflection and supervision by ignore, preserving pixels."""
    image = np.asarray(image, np.float32)
    if image.ndim != 3 or min(image.shape[-2:]) < 2:
        raise ValueError('Expected C,H,W with H,W >= 2')
    extra = -image.shape[-2] % multiple
    result = np.pad(image, ((0, 0), (0, extra), (0, 0)), mode='reflect')
    if target is None:
        return result
    target = np.asarray(target)
    if target.shape != image.shape[-2:]:
        raise ValueError('Input and supervision have different physical grids')
    return (result, np.pad(target, ((0, extra), (0, 0)), constant_values=255))

class BalancedNativeSampler:
    """Uniform class, then uniform training section, then uniform anchor pixel."""

    def __init__(self, samples, width, seed):
        if not samples or any((s['split'] != 'train' for s in samples)):
            raise ValueError('Only training sections may enter the sampler')
        self.samples, self.width = (samples, int(width))
        self.rng = np.random.default_rng(seed)
        self.locations = [[] for _ in range(6)]
        for index, sample in enumerate(samples):
            if sample['image'].shape[-1] < width:
                raise ValueError('Native image is narrower than the requested crop')
            for code in range(6):
                positions = np.argwhere(sample['target'] == code)
                if len(positions):
                    self.locations[code].append((index, positions))
        if any((not values for values in self.locations)):
            raise ValueError('Training supervision must cover all six classes')

    def draw(self, code, augment=False):
        choices = self.locations[code]
        index, positions = choices[int(self.rng.integers(len(choices)))]
        sample = self.samples[index]
        _, x = positions[int(self.rng.integers(len(positions)))]
        lower, upper = (max(0, x - self.width + 1), min(x, sample['target'].shape[1] - self.width))
        start = int(self.rng.integers(lower, upper + 1))
        image = sample['image'][:, :, start:start + self.width].copy()
        target = sample['target'][:, start:start + self.width].copy()
        if self.rng.random() < 0.5:
            image, target = (image[..., ::-1].copy(), target[..., ::-1].copy())
        if augment:
            image *= self.rng.uniform(0.9, 1.1)
            if self.rng.random() < 0.5:
                image += self.rng.normal(0, 0.012, image.shape).astype(np.float32)
            image = np.clip(image, -1, 1)
        image, target = pad_native(image, target)
        return ((image + 1) * 0.5, target, sample['inline'])

def predict_native(model, signed_image, width=256, stride=128, batch_size=4):
    """Blend all six softmax channels, keeping the original time/Crossline grid."""
    import torch
    height, length = signed_image.shape[-2:]
    image = (pad_native(signed_image) + 1) * 0.5
    starts = window_starts(length, width, stride)
    taper = np.maximum(np.hanning(width), 0.05).astype(np.float32)
    sums = np.zeros((6, height, length), np.float32)
    weights = np.zeros(length, np.float32)
    model.eval()
    with torch.inference_mode():
        for first in range(0, len(starts), batch_size):
            local = starts[first:first + batch_size]
            batch = np.stack([image[:, :, x:x + width] for x in local])
            probability = torch.softmax(model(torch.from_numpy(batch))['unit_logits'], 1).numpy()
            for x, values in zip(local, probability):
                sums[:, :, x:x + width] += values[:, :height] * taper
                weights[x:x + width] += taper
    if (weights <= 0).any():
        raise AssertionError('Tiled prediction left uncovered physical samples')
    return sums / weights[None, None]
