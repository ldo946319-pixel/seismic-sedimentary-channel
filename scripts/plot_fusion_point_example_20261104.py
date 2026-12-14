from pathlib import Path
import sys, json, hashlib
ROOT = Path(__file__).resolve().parents[1]
import numpy as np
import build_voxel_channel_bodies_20261103 as body
from fuse_six_facies_with_process_prior import class_process_prior
from channel_interpretation.joint_channel_tracking import normalize_layers, masked_joint_gaussian
FILES = {**body.FILES, 'candidates': ROOT / '河道体融合前后对比_20261103/河道体候选与坐标.npz', 'extraction_report': ROOT / '河道体融合前后对比_20261103/计算与方法报告.json', 'registration': ROOT / 'outputs/channel_registration_v1/delft3d_registered_to_down2_channel.npz', 'C_boxes': ROOT / '候选水道平面九宫格_20261104/C1-C3局部核查位置坐标.csv', 'prior_code': ROOT / 'scripts/fuse_six_facies_with_process_prior.py', 'fusion_code': ROOT / 'scripts/rebuild_corrected_fusion_and_figures.py', 'body_code': ROOT / 'scripts/build_voxel_channel_bodies_20261103.py', 'process_code': ROOT / 'scripts/build_delft3d_temporal_process_prior.py'}
PROC = ['channel_activity_prior', 'flow_energy_prior', 'deposition_prior', 'erosion_prior', 'preservation_ratio']
CN = ['底部强振幅相', '轴部连续充填相', '侧缘楔状相', '杂乱不连续相', '堤状边缘相', '弱振幅披覆充填相']

def load(path):
    with np.load(path) as z:
        return {k: z[k] for k in z.files}

def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda: f.read(1024 * 1024), b''):
            h.update(b)
    return h.hexdigest()

def capture_prior(f, eta, mask, arrays):
    """Observe the actual function's return frame, without modifying its operations."""
    captured = {}

    def trace(frame, event, arg):
        if frame.f_code is class_process_prior.__code__ and event == 'return':
            captured.update(frame.f_locals)
        return trace
    previous = sys.gettrace()
    try:
        sys.settrace(trace)
        q = class_process_prior(float(f), eta, mask, *arrays)
    finally:
        sys.settrace(previous)
    return (q, captured)

def reproduce_candidates(m, pre, post, attr, proc):
    mask = m['lateral_mask']
    valid = np.broadcast_to(mask[:, None], m['before_body'].shape)
    weights = np.array([0.18, 0.34, 0.2, 0.08, 0.12, 0.08], np.float32)
    f0 = np.zeros(valid.shape, np.float32)
    f1 = np.zeros_like(f0)
    for k, w in enumerate(weights):
        f0 += w * pre['probabilities'][:, k].astype(np.float32)
        f1 += w * post['process_fused_supports'][:, k].astype(np.float32)
    weighted_f0 = f0.copy()
    weighted_f1 = f1.copy()
    f0, f1, fscale = body.shared_normalize(f0, f1, mask)
    seismic = normalize_layers(0.18 * abs(attr['amplitude'].astype(np.float32)) + 0.36 * attr['envelope'].astype(np.float32) + 0.28 * attr['discontinuity'].astype(np.float32) + 0.18 * attr['structural_texture'].astype(np.float32), mask)
    proc_support = normalize_layers(0.38 * proc['channel_activity_prior'].astype(np.float32) + 0.24 * proc['flow_energy_prior'].astype(np.float32) + 0.19 * proc['erosion_prior'].astype(np.float32) + 0.19 * proc['deposition_prior'].astype(np.float32), mask)
    raw0 = (0.47 * seismic + 0.36 * f0) / 0.83
    raw1 = 0.47 * seismic + 0.36 * f1 + 0.17 * proc_support
    smooth0 = masked_joint_gaussian(raw0, mask, (1.35, 0.95, 1.25))
    smooth1 = masked_joint_gaussian(raw1, mask, (1.35, 0.95, 1.25))
    s0, s1, sscale = body.shared_normalize(smooth0, smooth1, mask)
    lo, hi = np.percentile(s0[valid & (s0 > 0)], [70, 84])
    report = json.loads(FILES['extraction_report'].read_text(encoding='utf-8'))
    np.testing.assert_allclose([lo, hi], [report['weak_threshold'], report['strong_threshold']], atol=1e-12, rtol=0)
    components = []
    for tag, s in [('before', s0), ('after', s1)]:
        b, c, cr = body.extract(s, mask, lo, hi)
        np.testing.assert_array_equal(s.astype(np.float16), m[tag + '_score'])
        np.testing.assert_array_equal(b, m[tag + '_body'])
        np.testing.assert_array_equal(c, m[tag + '_component_ids'])
        components.append(cr)
    print('Both complete candidate masks, component IDs and stored scores reproduced exactly.', flush=True)
    return dict(f0=f0, f1=f1, weighted_f0=weighted_f0, weighted_f1=weighted_f1, seismic=seismic, proc_support=proc_support, raw0=raw0, raw1=raw1, smooth0=smooth0, smooth1=smooth1, s0=s0, s1=s1, lo=float(lo), hi=float(hi), fscale=fscale, sscale=sscale, components=components)
