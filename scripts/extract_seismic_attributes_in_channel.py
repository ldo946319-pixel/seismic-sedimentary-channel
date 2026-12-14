from __future__ import annotations
from pathlib import Path
import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates, uniform_filter
from scipy.signal import hilbert
ROOT = Path(__file__).resolve().parents[1]
SEGY = Path('E:\\model\\data\\seismic')
MODEL = ROOT / 'outputs/channel_facies_integrated_v1/channel_facies_integrated_volume.npz'
OUTPUT = ROOT / 'outputs/channel_seismic_attributes_v1'
from channel_interpretation.segy import RegularSegyVolume

def masked_filter(values, mask, size):
    numerator = uniform_filter(np.where(mask, values, 0.0).astype(np.float32), size=size, mode='nearest')
    denominator = uniform_filter(mask.astype(np.float32), size=size, mode='nearest')
    return np.divide(numerator, denominator, out=np.zeros_like(numerator), where=denominator > 1e-06)

def robust01(values, mask, percentiles=(3.0, 97.0)):
    finite = values[mask & np.isfinite(values)]
    lo, hi = np.percentile(finite, percentiles)
    return (np.clip((values - lo) / max(hi - lo, 1e-08), 0, 1).astype(np.float32), float(lo), float(hi))

def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    model = np.load(MODEL)
    inlines = model['inlines'].astype(int)
    crosslines = model['crosslines'].astype(np.float64)
    fractions = model['fractions'].astype(np.float64)
    top = model['top_ms'].astype(np.float64)
    base = model['base_ms'].astype(np.float64)
    mask2d = model['lateral_mask'].astype(bool)
    shape = (len(inlines), len(fractions), len(crosslines))
    amplitude = np.full(shape, np.nan, dtype=np.float32)
    envelope = np.full(shape, np.nan, dtype=np.float32)
    phase_sin = np.full(shape, np.nan, dtype=np.float32)
    phase_cos = np.full(shape, np.nan, dtype=np.float32)
    volume = RegularSegyVolume(SEGY)
    for index, inline in enumerate(inlines):
        section = volume.read_inline(int(inline))
        traces = section.amplitudes.astype(np.float32)
        analytic = hilbert(traces, axis=1)
        trace_envelope = np.abs(analytic).astype(np.float32)
        phase = np.angle(analytic).astype(np.float32)
        x_index = np.interp(crosslines, section.crosslines.astype(float), np.arange(len(section.crosslines), dtype=float))
        times = top[index][None, :] + fractions[:, None] * (base[index] - top[index])[None, :]
        time_index = (times - volume.geometry.delay_ms) / (volume.geometry.sample_interval_us / 1000.0)
        x_grid = np.broadcast_to(x_index[None, :], time_index.shape)
        coordinates = np.asarray([x_grid, time_index])
        valid = np.broadcast_to(mask2d[index][None, :], time_index.shape).copy()
        valid &= np.isfinite(time_index) & (time_index >= 0) & (time_index <= volume.geometry.sample_count - 1)
        for target, source in ((amplitude[index], traces), (envelope[index], trace_envelope), (phase_sin[index], np.sin(phase)), (phase_cos[index], np.cos(phase))):
            sampled = map_coordinates(source, coordinates, order=1, mode='nearest')
            target[valid] = sampled[valid]
        if (index + 1) % 50 == 0 or index == len(inlines) - 1:
            print(f'sampled {index + 1}/{len(inlines)} inlines', flush=True)
    mask3d = np.broadcast_to(mask2d[:, None, :], shape) & np.isfinite(amplitude)
    amplitude_scale = float(np.nanpercentile(np.abs(amplitude[mask3d]), 98.5))
    amplitude_normalized = np.clip(amplitude / max(amplitude_scale, 1e-08), -1, 1).astype(np.float32)
    envelope_normalized, envelope_lo, envelope_hi = robust01(envelope, mask3d)
    neighbourhood = (5, 3, 5)
    mean_amplitude = masked_filter(amplitude_normalized, mask3d, neighbourhood)
    mean_energy = masked_filter(amplitude_normalized ** 2, mask3d, neighbourhood)
    semblance = np.clip(mean_amplitude ** 2 / np.maximum(mean_energy, 1e-06), 0, 1)
    mean_sin = masked_filter(np.nan_to_num(phase_sin), mask3d, neighbourhood)
    mean_cos = masked_filter(np.nan_to_num(phase_cos), mask3d, neighbourhood)
    phase_coherence = np.clip(np.hypot(mean_sin, mean_cos), 0, 1)
    reflector_coherence = np.sqrt(semblance * phase_coherence).astype(np.float32)
    discontinuity = (1.0 - reflector_coherence).astype(np.float32)
    filled = np.where(mask3d, amplitude_normalized, 0.0)
    support = gaussian_filter(mask3d.astype(np.float32), sigma=(1.4, 0.8, 1.4), mode='nearest')
    smooth_amplitude = np.divide(gaussian_filter(filled, sigma=(1.4, 0.8, 1.4), mode='nearest'), support, out=np.zeros_like(filled), where=support > 1e-05)
    grad_inline, grad_vertical, grad_crossline = np.gradient(smooth_amplitude)
    lateral_gradient = np.hypot(grad_inline, grad_crossline)
    structural_texture, texture_lo, texture_hi = robust01(lateral_gradient, mask3d)
    rms = np.sqrt(np.nanmean(np.where(mask3d, amplitude_normalized ** 2, np.nan), axis=1))
    max_envelope = np.nanpercentile(np.where(mask3d, envelope_normalized, np.nan), 85, axis=1)
    mean_coherence = np.nanmean(np.where(mask3d, reflector_coherence, np.nan), axis=1)
    mean_discontinuity = np.nanmean(np.where(mask3d, discontinuity, np.nan), axis=1)
    mean_texture = np.nanmean(np.where(mask3d, structural_texture, np.nan), axis=1)
    for array in (rms, max_envelope, mean_coherence, mean_discontinuity, mean_texture):
        array[~mask2d] = np.nan
    output_npz = OUTPUT / 'channel_stratigraphic_seismic_attributes.npz'
    np.savez_compressed(output_npz, amplitude=amplitude_normalized.astype(np.float16), envelope=envelope_normalized.astype(np.float16), reflector_coherence=reflector_coherence.astype(np.float16), discontinuity=discontinuity.astype(np.float16), structural_texture=structural_texture.astype(np.float16), rms_amplitude=rms.astype(np.float32), max_envelope=max_envelope.astype(np.float32), mean_coherence=mean_coherence.astype(np.float32), mean_discontinuity=mean_discontinuity.astype(np.float32), mean_structural_texture=mean_texture.astype(np.float32), inlines=inlines.astype(np.int32), crosslines=crosslines.astype(np.float32), fractions=fractions.astype(np.float32), lateral_mask=mask2d)
