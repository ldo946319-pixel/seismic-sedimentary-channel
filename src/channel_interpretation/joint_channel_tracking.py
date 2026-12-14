# Extracted computational definitions for the final manuscript.
from __future__ import annotations
import numpy as np
from scipy import ndimage

def normalize_layers(volume: np.ndarray, lateral_mask: np.ndarray, low: float=5, high: float=95) -> np.ndarray:
    """Robustly normalise an (inline, layer, crossline) volume per layer."""
    volume = np.asarray(volume, dtype=np.float32)
    lateral_mask = np.asarray(lateral_mask, bool)
    result = np.zeros_like(volume, dtype=np.float32)
    for layer in range(volume.shape[1]):
        values = volume[:, layer, :]
        valid = lateral_mask & np.isfinite(values)
        if valid.sum() < 2:
            continue
        lo, hi = np.percentile(values[valid], (low, high))
        if hi <= lo:
            continue
        result[:, layer, :] = np.clip((values - lo) / (hi - lo), 0, 1)
        result[:, layer, :][~valid] = 0
    return result

def masked_joint_gaussian(volume: np.ndarray, lateral_mask: np.ndarray, sigma: tuple[float, float, float]=(1.2, 0.9, 1.2)) -> np.ndarray:
    """Smooth jointly across space and adjacent layers without mask leakage."""
    mask3d = np.broadcast_to(np.asarray(lateral_mask, bool)[:, None, :], volume.shape)
    numerator = ndimage.gaussian_filter(np.where(mask3d, volume, 0).astype(np.float32), sigma=sigma)
    denominator = ndimage.gaussian_filter(mask3d.astype(np.float32), sigma=sigma)
    result = np.divide(numerator, denominator, out=np.zeros_like(numerator), where=denominator > 1e-06)
    result[~mask3d] = 0
    return result
