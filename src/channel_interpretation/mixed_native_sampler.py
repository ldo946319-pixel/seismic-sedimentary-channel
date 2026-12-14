# Extracted computational definitions for the final manuscript.
import numpy as np
from .native_patches import BalancedNativeSampler, pad_native, window_starts

class MixedNativeSampler(BalancedNativeSampler):
    """Half class-balanced, half section-uniform then eligible-window-uniform.

    Spatial windows use a fixed half-width lattice; empty unlabelled windows
    cannot supply a supervised loss and are excluded. No new labels are created.
    """

    def __init__(self, samples, width, seed):
        super().__init__(samples, width, seed)
        self.spatial_windows = []
        self.draw_counts = {'balanced': 0, 'spatial': 0}
        for index, sample in enumerate(samples):
            valid = sample['target'] != 255
            starts = [x for x in window_starts(valid.shape[1], width, max(1, width // 2)) if valid[:, x:x + width].any()]
            if starts:
                self.spatial_windows.append((index, starts))
        if not self.spatial_windows:
            raise ValueError('No spatial window has supervised labels')

    def draw(self, code, augment=False):
        if self.rng.random() < 0.5:
            self.draw_counts['balanced'] += 1
            return super().draw(code, augment)
        self.draw_counts['spatial'] += 1
        index, starts = self.spatial_windows[int(self.rng.integers(len(self.spatial_windows)))]
        sample = self.samples[index]
        start = starts[int(self.rng.integers(len(starts)))]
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
