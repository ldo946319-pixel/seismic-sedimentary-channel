from __future__ import annotations
import numpy as np

def load_npz(path):
    with np.load(path) as source:
        return {key: source[key] for key in source.files}
