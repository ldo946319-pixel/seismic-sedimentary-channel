from pathlib import Path
from functools import lru_cache
import json, time, hashlib
ROOT = Path(__file__).resolve().parents[1]
import numpy as np
import torch
import cv2
import run_native_patch_recovery as native
from channel_interpretation.native_patches import predict_native
from channel_interpretation.segy import RegularSegyVolume
import revise_channel_paper_figures as rev
TRAIN = ROOT / 'outputs/retrain_labeme3_u5_20261019'
OUT = ROOT / 'outputs/paper_main_labeme3_20261020'
PRODUCT = OUT / 'full_volume'
GEOMETRY = ROOT / 'outputs/corrected_retraining_v1/new_full_volume/corrected_network_full_softmax_volume.npz'

def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding='utf-8')

def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda: f.read(1024 * 1024), b''):
            h.update(b)
    return h.hexdigest()

def geometry():
    with np.load(GEOMETRY) as g:
        return {key: g[key] for key in ('top_ms', 'base_ms', 'inlines', 'crosslines', 'fractions', 'lateral_mask', 'center_crossline')}

def predict(g, members, hashes, resume=True):
    destination = PRODUCT / 'network_full_softmax_volume.npz'
    signature = hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest()
    if destination.exists():
        result = rev.load_npz(destination)
        assert str(result['ensemble_signature']) == signature
        return result
    shape = (len(g['inlines']), 6, len(g['fractions']), len(g['crosslines']))
    mempath = PRODUCT / 'network_support_in_progress.npy'
    progpath = PRODUCT / 'inference_progress.json'
    first = 0
    if resume and mempath.exists() and progpath.exists():
        progress = json.loads(progpath.read_text(encoding='utf-8'))
        assert progress['signature'] == signature
        probability = np.lib.format.open_memmap(mempath, mode='r+')
        assert probability.shape == shape
        first = progress['completed_rows']
    else:
        probability = np.lib.format.open_memmap(mempath, mode='w+', dtype=np.float16, shape=shape)
    models = [native.load_model(p).eval() for p in members]
    volume = RegularSegyVolume('E:/model/data/seismic')
    clip = json.loads((ROOT / 'outputs/corrected_retraining_v1/calibration.json').read_text())['amplitude_clip']
    config = json.loads((ROOT / 'configs/retrain_labeme3_u5_20261019.json').read_text())

    @lru_cache(maxsize=12)
    def image(inline):
        return np.clip(volume.read_inline(int(inline)).amplitudes.T / clip, -1, 1).astype(np.float32)
    col = (g['crosslines'] - 9001).astype(np.float32)
    started = time.perf_counter()
    for row in range(first, len(g['inlines'])):
        center = int(g['inlines'][row])
        inputs = np.stack([image(center + offset) for offset in [-2, -1, 0, 1, 2]])
        with torch.inference_mode():
            p = sum((predict_native(model, inputs, 256, 128, 4) for model in models)) / len(models)
        cached = TRAIN / 'selected_predictions' / f'Inline_{center}.npz'
        if row == first and cached.exists():
            with np.load(cached) as z:
                np.testing.assert_allclose(p, z['probabilities'].astype(np.float32), atol=0.0005, rtol=0)
        times = g['top_ms'][row][None, :] + g['fractions'][:, None] * (g['base_ms'][row] - g['top_ms'][row])[None, :]
        valid = g['lateral_mask'][row] & np.isfinite(g['top_ms'][row]) & np.isfinite(g['base_ms'][row])
        assert np.all((times[:, valid] >= 350) & (times[:, valid] <= 620))
        mapx = np.broadcast_to(col, times.shape).astype(np.float32)
        mapy = np.nan_to_num((times - 350) / 2, nan=0).astype(np.float32)
        sampled = np.stack([cv2.remap(q, mapx, mapy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE) for q in p])
        sampled /= np.maximum(sampled.sum(axis=0, keepdims=True), 1e-08)
        sampled[:, :, ~valid] = 0
        probability[row] = sampled.astype(np.float16)
        probability.flush()
        write(progpath, dict(signature=signature, completed_rows=row + 1, total_rows=len(g['inlines']), elapsed_seconds=time.perf_counter() - started))
        if row % 10 == 0 or row + 1 == len(g['inlines']):
            print(f"NATIVE ENSEMBLE {row + 1}/{len(g['inlines'])} Inline {center}, elapsed {time.perf_counter() - started:.1f}s", flush=True)
    probability = np.asarray(probability)
    labels = probability.argmax(axis=1).astype(np.uint8) + 1
    valid = np.broadcast_to(g['lateral_mask'][:, None], labels.shape)
    labels[~valid] = 255
    ordered = np.sort(probability, axis=1)
    result = dict(**g, probabilities=probability, labels=labels, confidence=probability.max(axis=1), top1_top2_margin=ordered[:, -1] - ordered[:, -2], class_codes=np.arange(1, 7, dtype=np.uint8), ensemble_signature=np.array(signature), ensemble_member_sha256=np.array(list(hashes.values())), checkpoint_sha256=np.array(signature), score_definition=np.array('Frozen native-grid ensemble softmax, coordinate-sampled and renormalized'))
    np.savez_compressed(destination, **result)
    return result
