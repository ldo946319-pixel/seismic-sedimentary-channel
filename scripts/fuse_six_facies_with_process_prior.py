from __future__ import annotations
import cv2
import numpy as np

def robust01(values: np.ndarray, mask: np.ndarray) -> np.ndarray:
    finite = values[mask & np.isfinite(values)]
    if finite.size == 0:
        return np.zeros_like(values, dtype=np.float32)
    lo, hi = np.percentile(finite, [5, 95])
    if hi <= lo:
        return np.zeros_like(values, dtype=np.float32)
    return np.clip((values - lo) / (hi - lo), 0, 1).astype(np.float32)

def class_process_prior(layer_fraction: float, eta_abs: np.ndarray, mask: np.ndarray, activity: np.ndarray, flow: np.ndarray, deposition: np.ndarray, erosion: np.ndarray, preservation: np.ndarray) -> np.ndarray:
    axis = np.exp(-(eta_abs / 0.36) ** 2)
    axial_margin = np.exp(-((eta_abs - 0.52) / 0.22) ** 2)
    outer_margin = np.exp(-((eta_abs - 0.84) / 0.17) ** 2)
    bottom_band = np.exp(-((layer_fraction - 0.9) / 0.16) ** 2)
    middle_band = np.exp(-((layer_fraction - 0.55) / 0.34) ** 2)
    upper_band = np.exp(-((layer_fraction - 0.16) / 0.28) ** 2)
    low_energy = 1.0 - flow
    combined_change = deposition + erosion
    gx = cv2.Sobel(combined_change, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(combined_change, cv2.CV_32F, 0, 1, ksize=3)
    process_gradient = robust01(np.hypot(gx, gy), mask)
    scores = np.empty((6, *mask.shape), dtype=np.float32)
    scores[0] = 0.035 + 1.75 * bottom_band * (0.28 + 0.32 * erosion + 0.25 * flow + 0.15 * axis)
    scores[1] = 0.05 + 1.35 * axis * (0.35 + 0.65 * middle_band) * (0.2 + 0.34 * activity + 0.3 * deposition + 0.16 * preservation)
    scores[2] = 0.05 + 1.18 * axial_margin * (0.35 + 0.65 * middle_band) * (0.24 + 0.29 * activity + 0.3 * deposition + 0.17 * flow)
    scores[3] = 0.03 + 0.78 * (0.45 * axial_margin + 0.55 * outer_margin) * (0.2 + 0.24 * deposition + 0.24 * erosion + 0.32 * process_gradient) * (0.45 + 0.55 * middle_band)
    scores[4] = 0.045 + 1.05 * outer_margin * (0.4 + 0.6 * upper_band) * (0.24 + 0.38 * deposition + 0.24 * low_energy + 0.14 * preservation)
    scores[5] = 0.045 + 0.92 * (0.56 * axis + 0.28 * axial_margin + 0.16) * (0.24 + 0.36 * low_energy + 0.22 * (1.0 - activity) + 0.18 * preservation) * (0.38 + 0.62 * upper_band)
    scores[:, ~mask] = 0.0
    denominator = scores.sum(axis=0, keepdims=True)
    return np.divide(scores, denominator, out=np.zeros_like(scores), where=denominator > 0)
