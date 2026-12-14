# Extracted computational definitions for the final manuscript.
from __future__ import annotations
import numpy as np
from scipy import ndimage
EIGHT = np.ones((3, 3), dtype=bool)

def morphological_skeleton(binary: np.ndarray) -> np.ndarray:
    """Return a one-pixel skeleton using iterative cross-element morphology."""
    import cv2
    image = np.asarray(binary, np.uint8) * 255
    element = cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))
    skeleton = np.zeros_like(image)
    while np.any(image):
        eroded = cv2.erode(image, element)
        opened = cv2.dilate(eroded, element)
        skeleton = cv2.bitwise_or(skeleton, cv2.subtract(image, opened))
        image = eroded
    return skeleton.astype(bool)

def _degree(skeleton: np.ndarray) -> np.ndarray:
    return ndimage.convolve(skeleton.astype(np.uint8), EIGHT.astype(np.uint8), mode='constant') - skeleton

def prune_short_terminal_branches(skeleton: np.ndarray, minimum_length_cells: int=12) -> np.ndarray:
    """Remove only short endpoint-to-junction twigs, retaining long strands."""
    result = np.asarray(skeleton, bool).copy()
    changed = True
    while changed:
        changed = False
        degree = _degree(result)
        endpoints = np.argwhere(result & (degree == 1))
        remove: list[tuple[int, int]] = []
        for start in endpoints:
            previous = None
            current = tuple(map(int, start))
            path = [current]
            while True:
                r, c = current
                neighbours = []
                for dr in (-1, 0, 1):
                    for dc in (-1, 0, 1):
                        if dr == 0 and dc == 0:
                            continue
                        candidate = (r + dr, c + dc)
                        if 0 <= candidate[0] < result.shape[0] and 0 <= candidate[1] < result.shape[1] and result[candidate] and (candidate != previous):
                            neighbours.append(candidate)
                if len(neighbours) != 1:
                    break
                previous, current = (current, neighbours[0])
                path.append(current)
                if len(path) > minimum_length_cells:
                    break
            if len(path) <= minimum_length_cells and _degree(result)[current] >= 3:
                remove.extend(path[:-1])
        if remove:
            for pixel in remove:
                result[pixel] = False
            changed = True
    return result
