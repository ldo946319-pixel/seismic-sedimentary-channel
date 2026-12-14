from __future__ import annotations
from pathlib import Path
import json
import numpy as np
from netCDF4 import Dataset
from scipy.spatial import cKDTree
from channel_interpretation.paper_metrics import staggered_velocity_to_cartesian
from register_delft3d_to_target_channel import SOURCE_CENTERLINE_KM, resample_polyline
ROOT = Path(__file__).resolve().parents[1]
SOURCE = Path('F:\\delftmoni\\trim-G5.nc')
REGISTRATION = ROOT / 'outputs/channel_registration_v1/delft3d_registered_to_down2_channel.npz'
OUT = ROOT / 'outputs/g5_morphodynamic_stages_v1'
N_BINS = 48
TIME_STRIDE = 4

def as_float(values):
    array = np.ma.asarray(values)
    return np.asarray(array.filled(np.nan), np.float32)

def main():
    OUT.mkdir(parents=True, exist_ok=True)
    registration = np.load(REGISTRATION)
    target_mask = registration['registration_mask'].astype(bool)
    sample_x = registration['source_sample_x_km'].astype(np.float64) * 1000
    sample_y = registration['source_sample_y_km'].astype(np.float64) * 1000
    target_s = registration['target_channel_s'].astype(np.float64)
    n_target = int(target_mask.sum())
    numerator_x = np.zeros((N_BINS, n_target), np.float64)
    numerator_y = np.zeros_like(numerator_x)
    transport_weight = np.zeros_like(numerator_x)
    sample_count = np.zeros(N_BINS, np.int32)
    with Dataset(SOURCE) as dataset:
        x = as_float(dataset['XZ'][:])
        y = as_float(dataset['YZ'][:])
        grid_angle = as_float(dataset['ALFAS'][:])
        source_mask = (np.asarray(dataset['KCS'][:]) > 0) & np.isfinite(x) & np.isfinite(y)
        source_mask[0] = False
        source_mask[:, 0] = False
        tree = cKDTree(np.column_stack((x[source_mask], y[source_mask])))
        distance, neighbours = tree.query(np.column_stack((sample_x[target_mask], sample_y[target_mask])), k=4, workers=-1)
        weights = 1 / np.maximum(distance, 0.25) ** 2
        n_time = len(dataset['time'])
        time_ids = np.arange(1, n_time, TIME_STRIDE, dtype=int)

        def sample(field):
            values = as_float(field)[source_mask][neighbours]
            finite = np.isfinite(values)
            local_weights = np.where(finite, weights, 0)
            denominator = local_weights.sum(axis=1)
            return np.divide(np.sum(np.where(finite, values, 0) * local_weights, axis=1), denominator, out=np.full(len(values), np.nan), where=denominator > 0)
        for counter, time_id in enumerate(time_ids, 1):
            process_bin = min((time_id - 1) * N_BINS // (n_time - 1), N_BINS - 1)
            face_u, face_v = staggered_velocity_to_cartesian(dataset['U1'][time_id, 0], dataset['V1'][time_id, 0], grid_angle)
            u, v = (sample(face_u), sample(face_v))
            finite = np.isfinite(u) & np.isfinite(v)
            speed2 = u * u + v * v
            numerator_x[process_bin, finite] += u[finite] * speed2[finite]
            numerator_y[process_bin, finite] += v[finite] * speed2[finite]
            transport_weight[process_bin, finite] += speed2[finite]
            sample_count[process_bin] += 1
            if counter % 20 == 0 or counter == len(time_ids):
                print(f'sampled {counter}/{len(time_ids)} time steps', flush=True)
    source_tx = resample_polyline(SOURCE_CENTERLINE_KM, target_s)[2]
    source_ty = resample_polyline(SOURCE_CENTERLINE_KM, target_s)[3]
    source_nx, source_ny = (-source_ty, source_tx)
    cart_x = np.divide(numerator_x, transport_weight, out=np.full_like(numerator_x, np.nan), where=transport_weight > 1e-10)
    cart_y = np.divide(numerator_y, transport_weight, out=np.full_like(numerator_y, np.nan), where=transport_weight > 1e-10)

    def restore(values):
        output = np.full((N_BINS,) + target_mask.shape, np.nan, np.float32)
        output[:, target_mask] = values.astype(np.float32)
        return output
    cart_x, cart_y = (restore(cart_x), restore(cart_y))
    along = cart_x * source_tx[None, :, None] + cart_y * source_ty[None, :, None]
    across = cart_x * source_nx[None, :, None] + cart_y * source_ny[None, :, None]
    output = OUT / 'g5_48bin_transport_flow.npz'
    np.savez_compressed(output, chronological_along_velocity=along, chronological_cross_velocity=across, chronological_cartesian_x=cart_x, chronological_cartesian_y=cart_y, bin_sample_count=sample_count, sampled_time_indices=time_ids, target_mask=target_mask)
    report = dict(source=str(SOURCE), source_saved_times=int(n_time), sampled_times=int(len(time_ids)), time_stride=TIME_STRIDE, process_bins=N_BINS, order='bin 0 = earliest; bin 47 = latest', vector_definition='sum(|u|^2 u) / sum(|u|^2)', coordinate_mapping='source tangent/normal mapped to target Inline/Crossline registration', sediment_fractions_used=False, output=str(output))
    (OUT / 'g5_48bin_transport_flow_report.json').write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    print(output)
