from __future__ import annotations
from pathlib import Path
import csv
import json
import numpy as np
from scipy import ndimage as ndi
ROOT = Path(__file__).resolve().parents[1]
from build_joint_multichannel_geobodies import display_coordinates, load
from channel_interpretation.channel_network import morphological_skeleton, prune_short_terminal_branches
PROCESS = ROOT / 'outputs/channel_process_prior_v1/delft3d_48layer_process_prior.npz'
FLOW = ROOT / 'outputs/g5_morphodynamic_stages_v1/g5_48bin_transport_flow.npz'
GEOMETRY = ROOT / 'outputs/channel_system_reconstruction_v2/expanded_raw_facies.npz'
OUT = ROOT / 'outputs/g5_morphodynamic_stages_v1'

def chronological(volume):
    """(IL, seismic-layer, XL) -> (earliest-bin, IL, XL)."""
    return np.moveaxis(np.asarray(volume)[:, ::-1, :], 1, 0).astype(np.float32)

def junction_count(skeleton):
    degree = ndi.convolve(skeleton.astype(np.uint8), np.ones((3, 3), np.uint8), mode='constant') - skeleton
    clusters, count = ndi.label(skeleton & (degree >= 4), np.ones((3, 3), bool))
    sizes = np.bincount(clusters.ravel(), minlength=count + 1)
    return int(np.count_nonzero(sizes[1:] >= 2))

def robust_z(features):
    median = np.median(features, axis=0)
    scale = 1.4826 * np.median(abs(features - median), axis=0)
    scale[scale < 1e-06] = np.std(features, axis=0)[scale < 1e-06]
    scale[scale < 1e-06] = 1
    return (features - median) / scale

def segment_cost(z, start, stop):
    block = z[start:stop]
    return float(np.sum((block - block.mean(axis=0)) ** 2))

def penalised_segmentation(z, minimum_length=5, maximum_segments=6):
    """Select segment count with a conservative BIC-like penalty."""
    n, p = z.shape
    costs = np.full((n, n + 1), np.inf)
    for start in range(n):
        for stop in range(start + minimum_length, n + 1):
            costs[start, stop] = segment_cost(z, start, stop)
    dp = np.full((maximum_segments + 1, n + 1), np.inf)
    back = np.full((maximum_segments + 1, n + 1), -1, int)
    dp[0, 0] = 0
    for k in range(1, maximum_segments + 1):
        for stop in range(k * minimum_length, n + 1):
            candidates = np.arange((k - 1) * minimum_length, stop - minimum_length + 1)
            values = dp[k - 1, candidates] + costs[candidates, stop]
            if np.isfinite(values).any():
                choice = int(np.nanargmin(values))
                dp[k, stop] = values[choice]
                back[k, stop] = int(candidates[choice])
    criteria = []
    for k in range(1, maximum_segments + 1):
        sse = max(float(dp[k, n]), 1e-08)
        parameters = k * p + (k - 1)
        bic = n * p * np.log(sse / (n * p)) + 1.65 * parameters * np.log(n)
        criteria.append(bic)
    selected = int(np.argmin(criteria) + 1)
    stops = [n]
    cursor = n
    for k in range(selected, 0, -1):
        cursor = int(back[k, cursor])
        stops.append(cursor)
    boundaries = sorted(stops)
    return (boundaries, criteria, selected)

def descriptive_name(index, count, stage_metrics, global_medians, previous=None):
    if index == 0:
        return 'Initial incision and waterway establishment'
    if index == count - 1:
        if stage_metrics['preserved_deposition_Mm3'] >= global_medians['preserved_deposition_Mm3']:
            return 'Late filling and preserved deposition'
        return 'Late waterway reorganization'
    if stage_metrics['junction_count'] > global_medians['junction_count']:
        return 'Bifurcation–rejoining and lateral migration'
    if previous and stage_metrics['active_area_km2'] < 0.82 * previous['active_area_km2']:
        return 'Waterway convergence and concentration'
    return 'Waterway migration and reorganization'

def main():
    OUT.mkdir(parents=True, exist_ok=True)
    process = load(PROCESS)
    flow = load(FLOW)
    geometry = load(GEOMETRY)
    x, y = display_coordinates(geometry)
    mask = process['lateral_mask'].astype(bool)
    dx = float(abs(np.median(np.diff(x))))
    dy = float(abs(np.median(np.diff(y))))
    cell_area = dx * dy
    activity = chronological(process['channel_activity_prior'])
    energy = chronological(process['flow_energy_prior'])
    deposition = chronological(process['deposition_m'])
    erosion = chronological(process['erosion_m'])
    net = chronological(process['net_bed_change_m'])
    preserved = chronological(process['preserved_deposition_m'])
    preservation_ratio = chronological(process['preservation_ratio'])
    speed = chronological(process['mean_speed_mps'])
    along = flow['chronological_along_velocity'].astype(np.float32)
    across = flow['chronological_cross_velocity'].astype(np.float32)
    morph_time = process['layer_morphological_time_mid_days'][::-1].astype(float)
    all_scores = 0.55 * np.nan_to_num(activity) + 0.45 * np.nan_to_num(energy)
    global_values = all_scores[:, mask]
    global_weak, global_strong = np.percentile(global_values[np.isfinite(global_values)], (62, 80))
    metrics = []
    active_bodies = []
    skeletons = []
    scores = []
    for time_bin in range(48):
        valid = mask & np.isfinite(activity[time_bin])
        score = all_scores[time_bin]
        low = valid & (score >= global_weak)
        seed = valid & (score >= global_strong)
        labels0, count0 = ndi.label(low, np.ones((3, 3), bool))
        keep0 = np.zeros(count0 + 1, bool)
        keep0[np.unique(labels0[seed])] = True
        keep0[0] = False
        body = keep0[labels0]
        labels0, count0 = ndi.label(body, np.ones((3, 3), bool))
        size0 = np.bincount(labels0.ravel(), minlength=count0 + 1)
        retain0 = size0 >= 35
        retain0[0] = False
        body = retain0[labels0] & valid
        body = ndi.gaussian_filter(body.astype(float), 0.8) >= 0.45
        body = ndi.binary_closing(body, np.ones((3, 3), bool)) & valid
        skeleton = prune_short_terminal_branches(morphological_skeleton(body), minimum_length_cells=12) if body.any() else body
        labels, n_components = ndi.label(body, np.ones((3, 3), bool))
        sizes = np.bincount(labels.ravel(), minlength=n_components + 1)
        components = int(np.count_nonzero(sizes[1:] >= 35))
        area = float(body.sum() * cell_area)
        skeleton_length = float(skeleton.sum() * np.sqrt(dx * dy))
        width = float(area / max(skeleton_length, np.sqrt(cell_area)))
        weights = np.where(body, np.maximum(score, 1e-05), 0)
        total_weight = max(float(weights.sum()), 1e-08)
        centroid_x = float((weights * x[:, None]).sum() / total_weight)
        centroid_y = float((weights * y[None, :]).sum() / total_weight)
        vector_weight = np.where(body, np.hypot(along[time_bin], across[time_bin]) ** 2, 0)
        vector_denominator = max(float(np.nansum(vector_weight)), 1e-08)
        mean_along = float(np.nansum(np.nan_to_num(along[time_bin]) * vector_weight) / vector_denominator)
        mean_across = float(np.nansum(np.nan_to_num(across[time_bin]) * vector_weight) / vector_denominator)
        values = dict(bin=time_bin + 1, morph_time_days=float(morph_time[time_bin]), active_area_km2=area, component_count=components, junction_count=junction_count(skeleton), mean_width_km=width, centroid_inline_km=centroid_x, centroid_crossline_km=centroid_y, deposition_Mm3=float(np.nansum(deposition[time_bin]) * cell_area), erosion_Mm3=float(np.nansum(erosion[time_bin]) * cell_area), net_bed_change_Mm3=float(np.nansum(net[time_bin]) * cell_area), preserved_deposition_Mm3=float(np.nansum(preserved[time_bin]) * cell_area), mean_preservation_ratio=float(np.nanmean(preservation_ratio[time_bin][valid])), mean_speed_mps=float(np.nanmean(speed[time_bin][body])) if body.any() else 0, transport_along_mps=mean_along, transport_cross_mps=mean_across, weak_threshold=float(global_weak), strong_threshold=float(global_strong))
        metrics.append(values)
        active_bodies.append(body)
        skeletons.append(skeleton)
        scores.append(score)
    active_bodies = np.array(active_bodies)
    skeletons = np.array(skeletons)
    scores = np.array(scores)
    for index in range(48):
        if index == 0:
            metrics[index]['centroid_migration_km'] = 0
        else:
            metrics[index]['centroid_migration_km'] = float(np.hypot(metrics[index]['centroid_inline_km'] - metrics[index - 1]['centroid_inline_km'], metrics[index]['centroid_crossline_km'] - metrics[index - 1]['centroid_crossline_km']))
    feature_names = ['active_area_km2', 'component_count', 'junction_count', 'mean_width_km', 'centroid_crossline_km', 'centroid_migration_km', 'deposition_Mm3', 'erosion_Mm3', 'preserved_deposition_Mm3']
    feature_matrix = np.array([[record[name] for name in feature_names] for record in metrics], float)
    smoothed = ndi.median_filter(feature_matrix, size=(3, 1), mode='nearest')
    primary_boundaries, criteria, primary_stage_count = penalised_segmentation(robust_z(smoothed))
    boundaries = list(primary_boundaries)
    subphase_criteria = None
    if primary_stage_count == 2:
        mature_start = primary_boundaries[1]
        mature = smoothed[mature_start:]
        if len(mature) >= 20:
            sub_boundaries, subphase_criteria, mature_count = penalised_segmentation(robust_z(mature))
            if mature_count > 1:
                boundaries = [0] + [mature_start + value for value in sub_boundaries]
    boundaries = sorted(set(boundaries))
    stage_count = len(boundaries) - 1
    stage_records = []
    medians = {name: float(np.median(feature_matrix[:, i])) for i, name in enumerate(feature_names)}
    for stage, (start, stop) in enumerate(zip(boundaries[:-1], boundaries[1:])):
        aggregate = {}
        for name in feature_names:
            aggregate[name] = float(np.mean([metrics[i][name] for i in range(start, stop)]))
        aggregate['mean_preservation_ratio'] = float(np.mean([metrics[i]['mean_preservation_ratio'] for i in range(start, stop)]))
        aggregate['transport_along_mps'] = float(np.mean([metrics[i]['transport_along_mps'] for i in range(start, stop)]))
        aggregate['transport_cross_mps'] = float(np.mean([metrics[i]['transport_cross_mps'] for i in range(start, stop)]))
        name = descriptive_name(stage, stage_count, aggregate, medians, stage_records[-1] if stage_records else None)
        occurrence = active_bodies[start:stop].mean(axis=0)
        persistent = occurrence >= 0.5
        stage_records.append(dict(stage=stage + 1, name=name, start_bin=start + 1, end_bin=stop, start_morph_time_days=float(morph_time[start]), end_morph_time_days=float(morph_time[stop - 1]), persistence_area_km2=float(persistent.sum() * cell_area), **aggregate))
    with (OUT / 'g5_process_bin_metrics.csv').open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(metrics[0]))
        writer.writeheader()
        writer.writerows(metrics)
    stage_occurrence = []
    stage_deposition = []
    stage_erosion = []
    stage_net = []
    stage_preserved = []
    for record in stage_records:
        start, stop = (record['start_bin'] - 1, record['end_bin'])
        stage_occurrence.append(active_bodies[start:stop].mean(axis=0))
        stage_deposition.append(np.nansum(deposition[start:stop], axis=0))
        stage_erosion.append(np.nansum(erosion[start:stop], axis=0))
        stage_net.append(np.nansum(net[start:stop], axis=0))
        stage_preserved.append(np.nansum(preserved[start:stop], axis=0))
    np.savez_compressed(OUT / 'g5_stage_pattern_library.npz', stage_boundaries=np.array(boundaries), stage_occurrence=np.array(stage_occurrence, np.float32), stage_deposition_m=np.array(stage_deposition, np.float32), stage_erosion_m=np.array(stage_erosion, np.float32), stage_net_bed_change_m=np.array(stage_net, np.float32), stage_preserved_deposition_m=np.array(stage_preserved, np.float32), chronological_active_bodies=active_bodies, chronological_skeletons=skeletons, chronological_support=scores.astype(np.float32), chronological_morph_time_days=morph_time.astype(np.float32), chronological_along_velocity=along, chronological_cross_velocity=across, inlines=geometry['inlines'], crosslines=geometry['crosslines'], process_mask=mask)
    report = dict(status='objective_G5_stage_pattern_library', source_process_intervals=613, aggregated_process_bins=48, selected_stage_count=stage_count, primary_stage_count=primary_stage_count, stage_boundaries=boundaries, stage_selection_criterion='penalised multivariate piecewise-constant BIC', BIC_by_segment_count=criteria, mature_subphase_BIC_by_segment_count=subphase_criteria, feature_names=feature_names, stages=stage_records, D_E_N_P_definition=dict(D='cumulative deposition', E='cumulative erosion', N='D-E net bed change', P='deposition remaining after removal by later erosion'), chronology_policy='simulation stages only; no direct equality with seismic lower/middle/upper or 48 seismic layers', limits=['Metrics are evaluated after registration onto the target channel coordinate system.', 'Transport vectors are velocity-squared-weighted hydrodynamic directions, not calibrated sediment flux.', 'Stage names are descriptive labels assigned after numerical change-point detection.'])
    (OUT / 'g5_morphodynamic_stage_report.json').write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps({'stage_count': stage_count, 'boundaries': boundaries, 'stage_names': [r['name'] for r in stage_records]}, ensure_ascii=False))
