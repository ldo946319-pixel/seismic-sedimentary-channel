from __future__ import annotations
from pathlib import Path
import cv2
import numpy as np
from netCDF4 import Dataset, chartostring, num2date
SOURCE = Path('F:\\delftmoni\\trim-G5.nc')
OUTPUT_DIR = Path(__file__).resolve().parents[1] / 'outputs/delft3d_g5_inspection'

def as_float(data) -> np.ndarray:
    arr = np.ma.asarray(data)
    return np.asarray(arr.filled(np.nan), dtype=np.float32)

def robust01(data: np.ndarray, mask: np.ndarray) -> np.ndarray:
    values = data[mask & np.isfinite(data)]
    if values.size == 0:
        return np.zeros_like(data, dtype=np.float32)
    lo, hi = np.percentile(values, [5, 95])
    if not np.isfinite(lo + hi) or hi <= lo:
        return np.zeros_like(data, dtype=np.float32)
    return np.clip((data - lo) / (hi - lo), 0, 1).astype(np.float32)

def masked_smooth(data: np.ndarray, mask: np.ndarray, sigma: float=2.0) -> np.ndarray:
    valid = mask & np.isfinite(data)
    numerator = cv2.GaussianBlur(np.where(valid, data, 0).astype(np.float32), (0, 0), sigma)
    denominator = cv2.GaussianBlur(valid.astype(np.float32), (0, 0), sigma)
    return np.divide(numerator, denominator, out=np.zeros_like(numerator), where=denominator > 1e-06)

def center_staggered_velocity(u: np.ndarray, v: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    uc = np.array(u, copy=True)
    vc = np.array(v, copy=True)
    uc[1:, :] = 0.5 * (u[1:, :] + u[:-1, :])
    vc[:, 1:] = 0.5 * (v[:, 1:] + v[:, :-1])
    return (uc, vc)

def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    with Dataset(SOURCE, 'r') as ds:
        time_index = len(ds.dimensions['time']) - 1
        time_var = ds.variables['time']
        time_value = float(time_var[time_index])
        timestamp = str(num2date(time_value, units=time_var.units, calendar=getattr(time_var, 'calendar', 'standard')))
        morph_days = float(ds.variables['MORFT'][time_index])
        morfac = float(ds.variables['MORFAC'][time_index])
        sediment_names = [name.strip() for name in chartostring(ds['NAMCON'][:]).tolist()]
        x = as_float(ds.variables['XZ'][:])
        y = as_float(ds.variables['YZ'][:])
        kcs = np.asarray(ds.variables['KCS'][:])
        initial_bottom_depth = as_float(ds.variables['DPS0'][:])
        bottom_depth = as_float(ds.variables['DPS'][time_index])
        water_level = as_float(ds.variables['S1'][time_index])
        water_depth = water_level + bottom_depth
        u = as_float(ds.variables['U1'][time_index, 0])
        v = as_float(ds.variables['V1'][time_index, 0])
        u_local, v_local = center_staggered_velocity(u, v)
        angle = np.deg2rad(as_float(ds.variables['ALFAS'][:]))
        velocity_x = u_local * np.cos(angle) - v_local * np.sin(angle)
        velocity_y = u_local * np.sin(angle) + v_local * np.cos(angle)
        velocity_magnitude = np.hypot(u_local, v_local).astype(np.float32)
        bed_shear = as_float(ds.variables['TAUMAX'][time_index])
        bed_interfaces = as_float(ds.variables['DP_BEDLYR'][time_index])
        sediment_thickness = np.abs(bed_interfaces[1] - bed_interfaces[0])
        sediment_fraction = as_float(ds.variables['LYRFRAC'][time_index, :, 0])
        sediment_mass = as_float(ds.variables['MSED'][time_index, :, 0])
        bed_elevation_change = initial_bottom_depth - bottom_depth
        base_mask = (kcs > 0) & (x != 0) & (y != 0)
        wet_mask = base_mask & np.isfinite(water_depth) & (water_depth > 0.1)
        depth_component = robust01(water_depth, wet_mask)
        flow_component = robust01(velocity_magnitude, wet_mask)
        shear_component = robust01(np.log1p(np.maximum(bed_shear, 0)), wet_mask)
        thin_component = 1.0 - robust01(sediment_thickness, wet_mask)
        erosion_component = robust01(-bed_elevation_change, wet_mask)
        channel_likelihood = 0.25 * depth_component + 0.3 * flow_component + 0.2 * shear_component + 0.15 * thin_component + 0.1 * erosion_component
        channel_likelihood = masked_smooth(channel_likelihood, wet_mask, sigma=2.0)
        channel_likelihood[~wet_mask] = np.nan
        threshold = float(np.nanpercentile(channel_likelihood[wet_mask], 75))
        channel_core = (channel_likelihood >= threshold) & wet_mask
        kernel = np.ones((3, 3), dtype=np.uint8)
        channel_core = cv2.morphologyEx(channel_core.astype(np.uint8), cv2.MORPH_CLOSE, kernel).astype(bool)
    output_npz = OUTPUT_DIR / 'delft3d_g5_final_process_fields.npz'
    np.savez_compressed(output_npz, x=x, y=y, model_mask=base_mask, wet_mask=wet_mask, initial_bottom_depth=initial_bottom_depth, final_bottom_depth=bottom_depth, final_water_level=water_level, final_water_depth=water_depth, final_velocity_x=velocity_x, final_velocity_y=velocity_y, final_velocity_magnitude=velocity_magnitude, final_bed_shear=bed_shear, final_sediment_thickness=sediment_thickness, final_bed_elevation_change=bed_elevation_change, sediment_fraction_s=sediment_fraction[0], sediment_fraction_m=sediment_fraction[1], sediment_mass_s=sediment_mass[0], sediment_mass_m=sediment_mass[1], channel_likelihood=channel_likelihood, preliminary_channel_core=channel_core, time_index=np.int32(time_index), time_seconds=np.float64(time_value), morph_days=np.float64(morph_days), morfac=np.float32(morfac), sediment_names=np.asarray(sediment_names))
    extent = (float(np.nanmin(x[base_mask])) / 1000, float(np.nanmax(x[base_mask])) / 1000, float(np.nanmin(y[base_mask])) / 1000, float(np.nanmax(y[base_mask])) / 1000)
    panels = [(sediment_thickness, 'Sediment-layer thickness', 'viridis', 'm'), (bed_elevation_change, 'Bed-elevation change', 'RdBu_r', 'm'), (velocity_magnitude, 'Flow-speed magnitude', 'magma', 'm/s'), (bed_shear, 'Maximum bed shear', 'inferno', 'N/m²'), (sediment_fraction[0], f'Volume fraction: {sediment_names[0]}', 'YlGnBu', 'fraction'), (channel_likelihood, 'Simulation-derived channel likelihood', 'turbo', '0–1')]
