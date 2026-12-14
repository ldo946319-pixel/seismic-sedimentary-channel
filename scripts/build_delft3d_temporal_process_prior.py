from __future__ import annotations
from pathlib import Path
import numpy as np
from netCDF4 import Dataset
from scipy.spatial import cKDTree
ROOT = Path(__file__).resolve().parents[1]
NETCDF = Path('F:\\delftmoni\\trim-G5.nc')
REGISTRATION = ROOT / 'outputs/channel_registration_v1/delft3d_registered_to_down2_channel.npz'
TARGET_VOLUME = ROOT / 'outputs/paper_channel_3d_v1/channel_internal_six_facies_volume.npz'
OUTPUT_DIR = ROOT / 'outputs/channel_process_prior_v1'
N_LAYERS = 48

def as_float(data) -> np.ndarray:
    arr = np.ma.asarray(data)
    return np.asarray(arr.filled(np.nan), dtype=np.float32)

def robust01(values: np.ndarray) -> np.ndarray:
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        return np.zeros_like(values, dtype=np.float32)
    lo, hi = np.percentile(finite, [5, 95])
    if hi <= lo:
        return np.zeros_like(values, dtype=np.float32)
    return np.clip((values - lo) / (hi - lo), 0, 1).astype(np.float32)

def build_lookup(x: np.ndarray, y: np.ndarray, source_mask: np.ndarray, sample_x_m: np.ndarray, sample_y_m: np.ndarray, target_mask: np.ndarray):
    source_keep = source_mask & np.isfinite(x) & np.isfinite(y)
    points = np.column_stack([x[source_keep], y[source_keep]])
    queries = np.column_stack([sample_x_m[target_mask], sample_y_m[target_mask]])
    tree = cKDTree(points)
    distances, neighbors = tree.query(queries, k=4, workers=-1)
    weights = 1.0 / np.maximum(distances, 0.25) ** 2
    weights /= weights.sum(axis=1, keepdims=True)
    return (source_keep, neighbors, weights.astype(np.float32), distances[:, 0])

def sample_vector(field: np.ndarray, source_keep: np.ndarray, neighbors: np.ndarray, weights: np.ndarray):
    values = np.asarray(field, dtype=np.float32)[source_keep][neighbors]
    finite = np.isfinite(values)
    effective_weights = np.where(finite, weights, 0.0)
    denominator = effective_weights.sum(axis=1)
    return np.divide(np.sum(np.where(finite, values, 0.0) * effective_weights, axis=1), denominator, out=np.full(len(values), np.nan, dtype=np.float32), where=denominator > 0)

def preserve_deposition(deposition: np.ndarray, erosion: np.ndarray) -> np.ndarray:
    """Approximate removal of older deposits by later erosion."""
    preserved = deposition.copy()
    for current in range(deposition.shape[0]):
        removal = erosion[current].copy()
        for older in range(current, -1, -1):
            removed = np.minimum(preserved[older], removal)
            preserved[older] -= removed
            removal -= removed
            if not np.any(removal > 1e-07):
                break
    return preserved

def to_target_volume(binned: np.ndarray, target_mask: np.ndarray, reverse_time: bool=True, dtype=np.float16) -> np.ndarray:
    n_inline, n_crossline = target_mask.shape
    output = np.full((n_inline, N_LAYERS, n_crossline), np.nan, dtype=dtype)
    order = np.arange(N_LAYERS - 1, -1, -1) if reverse_time else np.arange(N_LAYERS)
    for layer, source_bin in enumerate(order):
        plane = output[:, layer, :]
        plane[target_mask] = binned[source_bin].astype(dtype)
    return output

def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    registration = np.load(REGISTRATION)
    target = np.load(TARGET_VOLUME)
    target_mask = registration['registration_mask'].astype(bool)
    sample_x_m = registration['source_sample_x_km'].astype(np.float64) * 1000.0
    sample_y_m = registration['source_sample_y_km'].astype(np.float64) * 1000.0
    n_target = int(target_mask.sum())
    deposition = np.zeros((N_LAYERS, n_target), dtype=np.float32)
    erosion = np.zeros_like(deposition)
    speed_sum = np.zeros_like(deposition)
    speed_max = np.zeros_like(deposition)
    shear_sum = np.zeros_like(deposition)
    shear_max = np.zeros_like(deposition)
    depth_sum = np.zeros_like(deposition)
    activity_sum = np.zeros_like(deposition)
    wet_count = np.zeros_like(deposition)
    bin_count = np.zeros(N_LAYERS, dtype=np.int32)
    with Dataset(NETCDF, 'r') as ds:
        x = as_float(ds['XZ'][:])
        y = as_float(ds['YZ'][:])
        source_mask = (np.asarray(ds['KCS'][:]) > 0) & (x != 0) & (y != 0)
        source_keep, neighbors, weights, nearest_distances = build_lookup(x, y, source_mask, sample_x_m, sample_y_m, target_mask)
        time_seconds = np.asarray(ds['time'][:], dtype=np.float64)
        morph_days = np.asarray(ds['MORFT'][:], dtype=np.float64)
        n_time = len(time_seconds)
        previous_bottom = sample_vector(as_float(ds['DPS'][0]), source_keep, neighbors, weights)
        for time_index in range(1, n_time):
            process_bin = min((time_index - 1) * N_LAYERS // (n_time - 1), N_LAYERS - 1)
            bottom = sample_vector(as_float(ds['DPS'][time_index]), source_keep, neighbors, weights)
            water_level = sample_vector(as_float(ds['S1'][time_index]), source_keep, neighbors, weights)
            u = sample_vector(as_float(ds['U1'][time_index, 0]), source_keep, neighbors, weights)
            v = sample_vector(as_float(ds['V1'][time_index, 0]), source_keep, neighbors, weights)
            shear = sample_vector(as_float(ds['TAUMAX'][time_index]), source_keep, neighbors, weights)
            bed_change = previous_bottom - bottom
            dep = np.maximum(bed_change, 0.0)
            ero = np.maximum(-bed_change, 0.0)
            speed = np.hypot(u, v).astype(np.float32)
            water_depth = water_level + bottom
            wet = np.isfinite(water_depth) & (water_depth > 0.1)
            activity = 0.45 * np.clip(speed / 2.0, 0, 1) + 0.3 * np.clip(np.maximum(shear, 0) / 8.0, 0, 1) + 0.25 * np.clip(np.maximum(water_depth, 0) / 5.0, 0, 1)
            activity[~wet] = 0.0
            deposition[process_bin] += np.nan_to_num(dep, nan=0.0)
            erosion[process_bin] += np.nan_to_num(ero, nan=0.0)
            speed_sum[process_bin] += np.where(wet, np.nan_to_num(speed, nan=0.0), 0.0)
            speed_max[process_bin] = np.maximum(speed_max[process_bin], np.where(wet, np.nan_to_num(speed, nan=0.0), 0.0))
            shear_sum[process_bin] += np.where(wet, np.nan_to_num(shear, nan=0.0), 0.0)
            shear_max[process_bin] = np.maximum(shear_max[process_bin], np.where(wet, np.nan_to_num(shear, nan=0.0), 0.0))
            depth_sum[process_bin] += np.where(wet, np.nan_to_num(water_depth, nan=0.0), 0.0)
            activity_sum[process_bin] += activity
            wet_count[process_bin] += wet.astype(np.float32)
            bin_count[process_bin] += 1
            previous_bottom = bottom
            if time_index % 50 == 0 or time_index == n_time - 1:
                print(f'processed {time_index}/{n_time - 1}', flush=True)
    divisor = np.maximum(wet_count, 1.0)
    mean_speed = speed_sum / divisor
    mean_shear = shear_sum / divisor
    mean_depth = depth_sum / divisor
    channel_activity = activity_sum / np.maximum(bin_count[:, None], 1)
    wet_fraction = wet_count / np.maximum(bin_count[:, None], 1)
    preserved_deposition = preserve_deposition(deposition, erosion)
    preservation_ratio = np.divide(preserved_deposition, deposition, out=np.zeros_like(deposition), where=deposition > 1e-07)
    net_bed_change = deposition - erosion
    deposition_prior = robust01(preserved_deposition)
    erosion_prior = robust01(erosion)
    speed_prior = robust01(mean_speed)
    shear_prior = robust01(mean_shear)
    flow_energy_prior = 0.55 * speed_prior + 0.45 * shear_prior
    process_confidence = np.clip(0.45 * channel_activity + 0.25 * flow_energy_prior + 0.2 * np.maximum(deposition_prior, erosion_prior) + 0.1 * wet_fraction, 0, 1)
    volumes = {'channel_activity_prior': to_target_volume(channel_activity, target_mask), 'flow_energy_prior': to_target_volume(flow_energy_prior, target_mask), 'deposition_prior': to_target_volume(deposition_prior, target_mask), 'erosion_prior': to_target_volume(erosion_prior, target_mask), 'preservation_ratio': to_target_volume(preservation_ratio, target_mask), 'process_confidence': to_target_volume(process_confidence, target_mask), 'deposition_m': to_target_volume(deposition, target_mask), 'preserved_deposition_m': to_target_volume(preserved_deposition, target_mask), 'erosion_m': to_target_volume(erosion, target_mask), 'net_bed_change_m': to_target_volume(net_bed_change, target_mask), 'mean_speed_mps': to_target_volume(mean_speed, target_mask), 'maximum_speed_mps': to_target_volume(speed_max, target_mask), 'mean_bed_shear_pa': to_target_volume(mean_shear, target_mask), 'maximum_bed_shear_pa': to_target_volume(shear_max, target_mask), 'mean_water_depth_m': to_target_volume(mean_depth, target_mask), 'wet_fraction': to_target_volume(wet_fraction, target_mask)}
    edges = np.linspace(0, len(time_seconds) - 1, N_LAYERS + 1, dtype=int)
    bin_morph_start = np.asarray([morph_days[edges[i]] for i in range(N_LAYERS)])
    bin_morph_end = np.asarray([morph_days[max(edges[i + 1] - 1, edges[i])] for i in range(N_LAYERS)])
    layer_morph_mid = ((bin_morph_start + bin_morph_end) / 2.0)[::-1]
    output_npz = OUTPUT_DIR / 'delft3d_48layer_process_prior.npz'
    np.savez_compressed(output_npz, **volumes, inlines=target['inlines'], crosslines=target['crosslines'], fractions=target['fractions'], lateral_mask=target_mask, top_ms=target['top_ms'], base_ms=target['base_ms'], layer_morphological_time_mid_days=layer_morph_mid.astype(np.float32), bin_sample_count=bin_count[::-1], nearest_source_distance_m=nearest_distances.astype(np.float32))
