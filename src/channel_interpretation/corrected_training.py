# Extracted computational definitions for the final manuscript.
from __future__ import annotations
import numpy as np

def network_target(canonical):
    """External codes remain 1..6/255; internal six-logit indices are 0..5."""
    values = np.asarray(canonical)
    if not np.isin(values, [0, 1, 2, 3, 4, 5, 6, 255]).all():
        raise ValueError('Invalid canonical facies code')
    result = np.full(values.shape, 255, dtype=np.int64)
    valid = (values >= 1) & (values <= 6)
    result[valid] = values[valid] - 1
    return result

def audit_unique_splits(rows, offsets=(-2, -1, 0, 1, 2)):
    centers = [int(row['inline']) for row in rows]
    if len(centers) != len(set(centers)):
        raise ValueError('Duplicate physical center in supervision')
    footprints = {split: set() for split in ('train', 'validation', 'test')}
    groups = {split: [] for split in footprints}
    for row in rows:
        split = row['split']
        groups[split].append(int(row['inline']))
        footprints[split].update((int(row['inline']) + offset for offset in offsets))
    if any((not group for group in groups.values())):
        raise ValueError('An essential split is empty')
    for left, right in [('train', 'validation'), ('train', 'test'), ('validation', 'test')]:
        if footprints[left] & footprints[right]:
            raise ValueError('2.5D input-footprint leakage between splits')
    gaps = {f'{left}_to_{right}': min((abs(a - b) for a in footprints[left] for b in footprints[right])) for left, right in [('train', 'validation'), ('train', 'test'), ('validation', 'test')]}
    return dict(unique_centers=len(centers), centers=groups, shared_input_footprints=False, minimum_input_footprint_gap_inlines=gaps, existing_test_previously_inspected=True)

def canonical_metrics(matrix):
    """Six foreground classes, with undefined recall/IoU for absent GT explicit."""
    matrix = np.asarray(matrix, np.int64)
    if matrix.shape != (6, 6) or (matrix < 0).any():
        raise ValueError('Expected nonnegative six-class confusion matrix')
    tp = np.diag(matrix).astype(float)
    actual, predicted = (matrix.sum(axis=1), matrix.sum(axis=0))
    present = actual > 0
    precision = np.divide(tp, predicted, out=np.zeros(6), where=predicted > 0)
    recall = np.divide(tp, actual, out=np.zeros(6), where=present)
    f1 = np.divide(2 * tp, actual + predicted, out=np.zeros(6), where=actual + predicted > 0)
    iou = np.divide(tp, actual + predicted - tp, out=np.zeros(6), where=actual + predicted - tp > 0)
    return dict(confusion_matrix=matrix.tolist(), canonical_codes=list(range(1, 7)), actual_counts=actual.tolist(), predicted_counts=predicted.tolist(), missing_ground_truth_classes=(np.flatnonzero(~present) + 1).tolist(), precision_per_class=[float(v) if n else None for v, n in zip(precision, predicted)], recall_per_class=[float(v) if yes else None for v, yes in zip(recall, present)], f1_per_class=[float(v) if yes else None for v, yes in zip(f1, present)], iou_per_class=[float(v) if yes else None for v, yes in zip(iou, present)], macro_f1_present_classes=float(f1[present].mean()) if present.any() else None, miou_present_classes=float(iou[present].mean()) if present.any() else None, pixel_accuracy=float(tp.sum() / matrix.sum()) if matrix.sum() else None, six_class_macro_is_fully_supported=bool(present.all()))

def logarithmic_support_pool(model_support, process_support, weight, valid):
    """Pool actual full six-class softmax and heuristic process support, not a
    calibrated posterior. Return zeros outside the declared geometry mask.
    """
    model = np.asarray(model_support, np.float32)
    process = np.asarray(process_support, np.float32)
    valid = np.asarray(valid, bool)
    weight = np.asarray(weight, np.float32)
    if model.shape != process.shape or model.shape[0] != 6 or model.shape[1:] != valid.shape:
        raise ValueError('Six-class support / mask shapes disagree')
    if weight.shape != valid.shape or ((weight < 0) | (weight > 1)).any():
        raise ValueError('Fusion weights must be spatial fields in [0,1]')
    for source in (model, process):
        if not np.isfinite(source).all() or (source < 0).any():
            raise ValueError('Support must be finite and nonnegative')
        if valid.any() and (not np.allclose(source[:, valid].sum(axis=0), 1, atol=0.002)):
            raise ValueError('Valid support must sum to one')
    score = (1 - weight)[None] * np.log(np.maximum(model, 1e-08)) + weight[None] * np.log(np.maximum(process, 1e-08))
    score -= score.max(axis=0, keepdims=True)
    score = np.exp(score)
    score /= score.sum(axis=0, keepdims=True)
    score[:, ~valid] = 0
    return score

def normalized_support_entropy(support, class_axis=1):
    """Promote float16 before clipping/log: 1e-8 underflows in float16."""
    values = np.asarray(support, np.float32)
    if not np.isfinite(values).all() or (values < 0).any():
        raise ValueError('Support must be finite and nonnegative')
    if values.shape[class_axis] < 2:
        raise ValueError('At least two classes required')
    return -np.sum(values * np.log(np.maximum(values, 1e-08)), axis=class_axis) / np.log(values.shape[class_axis])
