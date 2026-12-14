from __future__ import annotations
import json
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / 'outputs/delft3d_g5_inspection/delft3d_g5_final_process_fields.npz'
TARGET = ROOT / 'outputs/paper_channel_3d_v1/channel_internal_six_facies_volume.npz'
OUTPUT_DIR = ROOT / 'outputs/channel_registration_v1'
SOURCE_CENTERLINE_KM = np.asarray([[113.25, 2055.75], [114.15, 2057.35], [115.25, 2059.05], [116.55, 2060.45], [118.05, 2060.75], [119.7, 2061.0], [121.45, 2060.6], [123.1, 2060.45], [124.55, 2060.85], [125.9, 2061.6], [127.45, 2062.45], [128.9, 2062.9], [130.35, 2062.55], [131.65, 2062.05], [132.45, 2061.05], [132.8, 2059.75]], dtype=np.float64)
SOURCE_HALF_WIDTH_KM = 0.85

def normalized_distance(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    segment = np.hypot(np.diff(x), np.diff(y))
    distance = np.r_[0.0, np.cumsum(segment)]
    if distance[-1] <= 0:
        raise ValueError('Degenerate centerline')
    return distance / distance[-1]

def resample_polyline(points: np.ndarray, s_query: np.ndarray):
    s_control = normalized_distance(points[:, 0], points[:, 1])
    x = np.interp(s_query, s_control, points[:, 0])
    y = np.interp(s_query, s_control, points[:, 1])
    dx = np.gradient(x)
    dy = np.gradient(y)
    length = np.maximum(np.hypot(dx, dy), 1e-08)
    tangent_x = dx / length
    tangent_y = dy / length
    normal_x = -tangent_y
    normal_y = tangent_x
    return (x, y, tangent_x, tangent_y, normal_x, normal_y)

def target_channel_coordinates(lateral_mask: np.ndarray, inlines: np.ndarray, crosslines: np.ndarray, center_crossline: np.ndarray):
    n_inline, n_crossline = lateral_mask.shape
    low = np.full(n_inline, np.nan, dtype=np.float64)
    high = np.full(n_inline, np.nan, dtype=np.float64)
    for i in range(n_inline):
        indices = np.flatnonzero(lateral_mask[i])
        if indices.size:
            low[i] = crosslines[indices.min()]
            high[i] = crosslines[indices.max()]
    valid = np.isfinite(low) & np.isfinite(high) & np.isfinite(center_crossline)
    if valid.sum() < 3:
        raise ValueError('Target channel does not contain a usable centerline')
    ids = np.arange(n_inline)
    low = np.interp(ids, ids[valid], low[valid])
    high = np.interp(ids, ids[valid], high[valid])
    center = np.clip(center_crossline.astype(np.float64), low, high)
    s = normalized_distance(inlines.astype(np.float64), center)
    eta = np.full((n_inline, n_crossline), np.nan, dtype=np.float32)
    for i in range(n_inline):
        below = crosslines <= center[i]
        lower_width = max(center[i] - low[i], 1e-06)
        upper_width = max(high[i] - center[i], 1e-06)
        eta[i, below] = (crosslines[below] - center[i]) / lower_width
        eta[i, ~below] = (crosslines[~below] - center[i]) / upper_width
    eta[~lateral_mask] = np.nan
    return (s, eta, low, high, center)

def build_curvilinear_lookup(x: np.ndarray, y: np.ndarray, source_mask: np.ndarray, sample_x_m: np.ndarray, sample_y_m: np.ndarray, target_mask: np.ndarray):
    source_keep = source_mask & np.isfinite(x) & np.isfinite(y)
    source_points = np.column_stack([x[source_keep], y[source_keep]])
    tree = cKDTree(source_points)
    query_points = np.column_stack([sample_x_m[target_mask], sample_y_m[target_mask]])
    distances, neighbors = tree.query(query_points, k=4, workers=-1)
    sample_ids = np.linspace(0, len(source_points) - 1, min(20000, len(source_points)), dtype=int)
    spacing = tree.query(source_points[sample_ids], k=2, workers=-1)[0][:, 1]
    typical_spacing_m = float(np.median(spacing[np.isfinite(spacing)]))
    accepted = distances[:, 0] <= 2.5 * typical_spacing_m
    return (source_keep, distances, neighbors, accepted, typical_spacing_m)

def idw_sample(field: np.ndarray, source_keep: np.ndarray, distances: np.ndarray, neighbors: np.ndarray, accepted: np.ndarray, target_mask: np.ndarray, fill_nan_with_zero: bool=False):
    source_values = np.asarray(field, dtype=np.float32)[source_keep]
    values = source_values[neighbors]
    if fill_nan_with_zero:
        values = np.nan_to_num(values, nan=0.0)
    finite = np.isfinite(values)
    weights = np.where(finite, 1.0 / np.maximum(distances, 0.25) ** 2, 0.0)
    numerator = np.sum(np.where(finite, values, 0.0) * weights, axis=1)
    denominator = np.sum(weights, axis=1)
    sampled = np.divide(numerator, denominator, out=np.full_like(numerator, np.nan, dtype=np.float64), where=denominator > 0)
    sampled[~accepted] = np.nan
    output = np.full(target_mask.shape, np.nan, dtype=np.float32)
    output[target_mask] = sampled.astype(np.float32)
    return output

def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    source = np.load(SOURCE)
    target = np.load(TARGET)
    lateral_mask = target['lateral_mask'].astype(bool)
    inlines = target['inlines'].astype(np.float64)
    crosslines = target['crosslines'].astype(np.float64)
    target_s, target_eta, target_low, target_high, target_center = target_channel_coordinates(lateral_mask, inlines, crosslines, target['center_crossline'])
    source_x_km, source_y_km, tangent_x, tangent_y, normal_x, normal_y = resample_polyline(SOURCE_CENTERLINE_KM, target_s)
    sample_x_km = source_x_km[:, None] + target_eta * SOURCE_HALF_WIDTH_KM * normal_x[:, None]
    sample_y_km = source_y_km[:, None] + target_eta * SOURCE_HALF_WIDTH_KM * normal_y[:, None]
    source_keep, distances, neighbors, accepted, typical_spacing_m = build_curvilinear_lookup(source['x'], source['y'], source['model_mask'].astype(bool), sample_x_km * 1000.0, sample_y_km * 1000.0, lateral_mask)
    registration_mask = np.zeros_like(lateral_mask)
    registration_mask[lateral_mask] = accepted
    fields = {'channel_likelihood': 'mapped_channel_likelihood', 'final_sediment_thickness': 'mapped_sediment_thickness', 'final_bed_elevation_change': 'mapped_bed_elevation_change', 'final_water_depth': 'mapped_water_depth', 'final_velocity_magnitude': 'mapped_velocity_magnitude', 'final_bed_shear': 'mapped_bed_shear'}
    mapped: dict[str, np.ndarray] = {}
    for source_name, output_name in fields.items():
        values = idw_sample(source[source_name], source_keep, distances, neighbors, accepted, lateral_mask, fill_nan_with_zero=source_name == 'channel_likelihood')
        values[~registration_mask] = np.nan
        mapped[output_name] = values.astype(np.float32)
    velocity_x = idw_sample(source['final_velocity_x'], source_keep, distances, neighbors, accepted, lateral_mask)
    velocity_y = idw_sample(source['final_velocity_y'], source_keep, distances, neighbors, accepted, lateral_mask)
    mapped_along_velocity = velocity_x * tangent_x[:, None] + velocity_y * tangent_y[:, None]
    mapped_cross_velocity = velocity_x * normal_x[:, None] + velocity_y * normal_y[:, None]
    mapped_along_velocity[~registration_mask] = np.nan
    mapped_cross_velocity[~registration_mask] = np.nan
    output_npz = OUTPUT_DIR / 'delft3d_registered_to_down2_channel.npz'
    np.savez_compressed(output_npz, target_inlines=inlines.astype(np.float32), target_crosslines=crosslines.astype(np.float32), target_lateral_mask=lateral_mask, registration_mask=registration_mask, target_channel_s=target_s.astype(np.float32), target_channel_eta=target_eta, target_center_crossline=target_center.astype(np.float32), source_sample_x_km=sample_x_km.astype(np.float32), source_sample_y_km=sample_y_km.astype(np.float32), mapped_along_velocity=mapped_along_velocity.astype(np.float32), mapped_cross_velocity=mapped_cross_velocity.astype(np.float32), **mapped)
    metadata = {'status': 'initial_channel_coordinate_registration', 'method': 'normalized downstream distance s plus signed cross-channel coordinate eta', 'source': str(SOURCE), 'target': str(TARGET), 'downstream_mapping': 'Delft3D traced inlet-to-terminal path -> target low-to-high Inline', 'source_centerline_control_points_km': SOURCE_CENTERLINE_KM.tolist(), 'source_sampling_half_width_km': SOURCE_HALF_WIDTH_KM, 'excluded_variables': ['sediment_fraction_s', 'sediment_fraction_m', 'sediment_mass_s', 'sediment_mass_m'], 'curvilinear_interpolation': 'four-neighbour inverse-distance weighting using original XZ/YZ coordinates', 'typical_source_grid_spacing_m': typical_spacing_m, 'nearest_source_distance_median': float(np.median(distances[accepted, 0])), 'nearest_source_distance_maximum': float(np.max(distances[accepted, 0])), 'target_channel_cells': int(lateral_mask.sum()), 'registered_valid_cells': int(registration_mask.sum()), 'registered_coverage_percent': float(100 * registration_mask.sum() / lateral_mask.sum()), 'scientific_scope': 'Registration transfers process trends, not absolute facies labels. The target channel outline remains the hard geometric constraint.', 'output': str(output_npz)}
    metadata_path = OUTPUT_DIR / 'registration_report.json'
    metadata_path.write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding='utf-8')
