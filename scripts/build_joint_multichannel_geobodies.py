from __future__ import annotations
from pathlib import Path
import numpy as np

def load(path: Path) -> dict[str, np.ndarray]:
    with np.load(path) as source:
        return {key: source[key] for key in source.files}

def display_coordinates(model: dict) -> tuple[np.ndarray, np.ndarray]:
    x = (model['inlines'] - model['inlines'][0]) * 0.0125
    y = (model['crosslines'].max() - model['crosslines']) * 0.0125
    return (x.astype(float), y.astype(float))
