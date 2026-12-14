from __future__ import annotations
import numpy as np
from channel_interpretation.corrected_training import logarithmic_support_pool, normalized_support_entropy
from fuse_six_facies_with_process_prior import class_process_prior
from retrain_corrected_raw_facies import write_json

def fuse_volume(pre, process, registration, destination):
    for key in ('inlines', 'crosslines', 'fractions'):
        np.testing.assert_allclose(pre[key], process[key], atol=0.002)
    mask = pre['lateral_mask'].astype(bool)
    np.testing.assert_array_equal(mask, process['lateral_mask'])
    eta = abs(registration['target_channel_eta'].astype(np.float32))
    scores = np.zeros_like(pre['probabilities'])
    weight_all = np.zeros(pre['labels'].shape, np.float16)
    unsupported_process_samples = 0
    for layer, fraction in enumerate(pre['fractions']):
        nn = pre['probabilities'][:, :, layer].transpose(1, 0, 2).astype(np.float32)
        prior = class_process_prior(float(fraction), eta, mask, *[process[key][:, layer].astype(np.float32) for key in ('channel_activity_prior', 'flow_energy_prior', 'deposition_prior', 'erosion_prior', 'preservation_ratio')])
        confidence = nn.max(axis=0)
        quality = process['process_confidence'][:, layer].astype(np.float32)
        weight = np.clip(0.1 + 0.32 * quality * (1 - 0.3 * confidence), 0.1, 0.36)
        weight[~mask] = 0
        unsupported = mask & ((prior.sum(axis=0) < 0.5) | ~np.isfinite(quality))
        unsupported_process_samples += int(unsupported.sum())
        prior[:, unsupported] = nn[:, unsupported]
        weight[unsupported] = 0
        fused = logarithmic_support_pool(nn, prior, weight, mask)
        scores[:, :, layer] = fused.transpose(1, 0, 2).astype(np.float16)
        weight_all[:, layer] = weight
    labels = scores.argmax(axis=1).astype(np.uint8) + 1
    valid = np.broadcast_to(mask[:, None], labels.shape)
    labels[~valid] = 255
    confidence = scores.max(axis=1)
    uncertainty = normalized_support_entropy(scores, class_axis=1)
    uncertainty[~valid] = 1
    result = {key: pre[key] for key in ('top_ms', 'base_ms', 'inlines', 'crosslines', 'fractions', 'lateral_mask', 'center_crossline')}
    preserved = np.nan_to_num(process['preserved_deposition_m'].astype(np.float32))
    activity = np.nan_to_num(process['channel_activity_prior'].astype(np.float32))
    timing = (1 - pre['fractions'])[None, :, None]
    total = np.sum(preserved, axis=1)
    fallback = np.divide(np.sum(activity * timing, axis=1), np.sum(activity, axis=1), out=np.full(mask.shape, 0.5), where=np.sum(activity, axis=1) > 1e-06)
    development = np.divide(np.sum(preserved * timing, axis=1), total, out=fallback, where=total > 1e-06)
    development[~mask] = np.nan
    result.update(labels=labels, confidence=confidence, uncertainty=uncertainty.astype(np.float16), raw_fused_labels=labels.copy(), process_fused_supports=scores, fusion_weight=weight_all, deposition_development_time=development.astype(np.float32), channel_activity_persistence=activity.mean(axis=1).astype(np.float32), score_definition=np.array('Full-softmax / heuristic-process log-pool winning support, NOT calibrated posterior'))
    np.savez_compressed(destination, **result)
    report = dict(status='recomputed_from_corrected_checkpoint_and_full_softmax', approximated_nonwinning_probabilities=False, valid_voxels=int(valid.sum()), changed_voxels=int(np.count_nonzero((labels != pre['labels']) & valid)), changed_percent=float(100 * np.mean((labels != pre['labels'])[valid])), mean_fusion_weight=float(weight_all[valid].mean()), unsupported_process_samples_kept_as_network_support=unsupported_process_samples, original_class_counts=[int(np.count_nonzero(pre['labels'] == k)) for k in range(1, 7)], fused_class_counts=[int(np.count_nonzero(labels == k)) for k in range(1, 7)], accuracy_improvement_validated=False, horizons_modified=False, additional_integrated_label_regularization=False, warning='Process support uses empirical spatial/facies rules; it is not an independent facies classifier or sediment-composition evidence.')
    write_json(destination.parent / 'corrected_fusion_report.json', report)
    return (result, report)

def verify_corrected_volumes(pre, model):
    """Check saved six-class supports, labels, masks and uncertainty together."""
    valid = np.broadcast_to(model['lateral_mask'][:, None], model['labels'].shape)
    checks = {}
    for name, source, key in (('network', pre, 'probabilities'), ('process_fused', model, 'process_fused_supports')):
        support = source[key]
        expected = (len(model['inlines']), 6, len(model['fractions']), len(model['crosslines']))
        if support.shape != expected or not np.isfinite(support).all() or (support < 0).any():
            raise ValueError(f'{name}: invalid full six-class support volume')
        total = support.sum(axis=1, dtype=np.float32)
        np.testing.assert_allclose(total[valid], 1, atol=0.002, rtol=0)
        np.testing.assert_array_equal(total[~valid], 0)
        np.testing.assert_array_equal(source['labels'][valid], (support.argmax(axis=1) + 1)[valid])
        np.testing.assert_array_equal(source['labels'][~valid], 255)
        np.testing.assert_array_equal(source['confidence'], support.max(axis=1))
        for coordinate in ('inlines', 'crosslines', 'fractions', 'top_ms', 'base_ms', 'lateral_mask'):
            np.testing.assert_array_equal(source[coordinate], model[coordinate])
        checks[name] = dict(support_shape=list(support.shape), finite=True, labels_match_support_argmax=True, maximum_valid_normalization_error=float(abs(total[valid] - 1).max()))
    entropy = model['uncertainty']
    weights = model['fusion_weight']
    if not np.isfinite(entropy).all() or (entropy < 0).any() or (entropy > 1).any():
        raise ValueError('Invalid normalized support entropy')
    if not np.isfinite(weights).all() or (weights < 0).any() or (weights > 1).any():
        raise ValueError('Invalid process-fusion weights')
    return dict(**checks, valid_voxels=int(valid.sum()), canonical_class_codes=list(range(1, 7)), entropy_finite_and_bounded=True, fusion_weights_finite_and_bounded=True)
