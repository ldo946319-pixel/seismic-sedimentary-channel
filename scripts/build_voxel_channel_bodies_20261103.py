from pathlib import Path
import json, csv
ROOT = Path(__file__).resolve().parents[1]
import numpy as np
from scipy import ndimage as ndi
from channel_interpretation.joint_channel_tracking import masked_joint_gaussian, normalize_layers
OUT = ROOT / '河道体融合前后对比_20261103'
MAIN = ROOT / 'outputs/paper_main_labeme3_20261020'
FILES = {'network': MAIN / 'full_volume/network_full_softmax_volume.npz', 'fusion': MAIN / 'full_volume/process_fused_volume.npz', 'attributes': ROOT / 'outputs/channel_seismic_attributes_v1/channel_stratigraphic_seismic_attributes.npz', 'process': ROOT / 'outputs/channel_process_prior_v1/delft3d_48layer_process_prior.npz', 'sites': MAIN / 'channel_revision_metrics.json'}

def load(p, keys=None):
    with np.load(p) as z:
        return {k: z[k] for k in keys or z.files}

def csv_out(name, rows):
    with (OUT / name).open('w', encoding='utf-8-sig', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

def shared_normalize(a, b, mask):
    """Fit per-layer P5/P95 only on A, and use it unchanged for B."""
    outa = np.zeros_like(a, np.float32)
    outb = np.zeros_like(b, np.float32)
    scales = []
    for k in range(a.shape[1]):
        valid = mask & np.isfinite(a[:, k])
        lo, hi = np.percentile(a[:, k][valid], [5, 95])
        scale = max(float(hi - lo), 1e-08)
        for v, out in [(a, outa), (b, outb)]:
            out[:, k] = np.clip((np.nan_to_num(v[:, k]) - lo) / scale, 0, 1)
            out[:, k][~mask] = 0
        scales.append([float(lo), float(hi)])
    return (outa, outb, scales)

def extract(score, mask, lo, hi, minvox=80, minlayers=4):
    valid = np.broadcast_to(mask[:, None, :], score.shape)
    weak = valid & (score >= lo)
    strong = valid & (score >= hi)
    labels, n = ndi.label(weak, structure=np.ones((3, 3, 3), bool))
    size = np.bincount(labels.ravel(), minlength=n + 1)
    seeded = np.zeros(n + 1, bool)
    seeded[np.unique(labels[strong])] = True
    seeded[0] = False
    layer_count = np.zeros(n + 1, int)
    for k in range(score.shape[1]):
        layer_count[np.unique(labels[:, k])] += 1
    keep = seeded & (size >= minvox) & (layer_count >= minlayers)
    keep[0] = False
    body = keep[labels]
    ids = np.flatnonzero(keep)
    ids = ids[np.argsort(size[ids])[::-1]]
    mapping = np.zeros(n + 1, np.int32)
    mapping[ids] = np.arange(1, len(ids) + 1)
    components = mapping[labels]
    report = [dict(component_id=i + 1, voxels=int(size[old]), layer_count=int(layer_count[old])) for i, old in enumerate(ids)]
    return (body, components, report)

def compute():
    geo = ['inlines', 'crosslines', 'fractions', 'lateral_mask', 'top_ms', 'base_ms']
    pre = load(FILES['network'], geo + ['probabilities'])
    full = load(FILES['fusion'], geo + ['process_fused_supports'])
    attr = load(FILES['attributes'], geo[:4] + ['amplitude', 'envelope', 'discontinuity', 'structural_texture'])
    proc = load(FILES['process'], geo[:4] + ['channel_activity_prior', 'flow_energy_prior', 'erosion_prior', 'deposition_prior'])
    for src in [full, attr, proc]:
        for k in geo[:4]:
            np.testing.assert_allclose(pre[k], src[k], equal_nan=True)
    for k in ['top_ms', 'base_ms']:
        np.testing.assert_allclose(pre[k], full[k], equal_nan=True)
    m = {k: pre[k] for k in geo}
    mask = m['lateral_mask']
    valid = np.broadcast_to(mask[:, None], (len(m['inlines']), len(m['fractions']), len(m['crosslines'])))
    weights = np.array([0.18, 0.34, 0.2, 0.08, 0.12, 0.08], np.float32)
    f0 = np.zeros(valid.shape, np.float32)
    f1 = np.zeros_like(f0)
    for k, w in enumerate(weights):
        f0 += w * pre['probabilities'][:, k].astype(np.float32)
        f1 += w * full['process_fused_supports'][:, k].astype(np.float32)
    f0, f1, fscale = shared_normalize(f0, f1, mask)
    seismic = normalize_layers(0.18 * abs(attr['amplitude'].astype(np.float32)) + 0.36 * attr['envelope'].astype(np.float32) + 0.28 * attr['discontinuity'].astype(np.float32) + 0.18 * attr['structural_texture'].astype(np.float32), mask)
    p = normalize_layers(0.38 * proc['channel_activity_prior'].astype(np.float32) + 0.24 * proc['flow_energy_prior'].astype(np.float32) + 0.19 * proc['erosion_prior'].astype(np.float32) + 0.19 * proc['deposition_prior'].astype(np.float32), mask)
    raw0 = (0.47 * seismic + 0.36 * f0) / 0.83
    raw1 = 0.47 * seismic + 0.36 * f1 + 0.17 * p
    sig = (1.35, 0.95, 1.25)
    s0 = masked_joint_gaussian(raw0, mask, sig)
    s1 = masked_joint_gaussian(raw1, mask, sig)
    s0, s1, sscale = shared_normalize(s0, s1, mask)
    positive = s0[valid & (s0 > 0)]
    lo, hi = np.percentile(positive, [70, 84])
    print('Shared score thresholds', lo, hi, flush=True)
    b0, c0, r0 = extract(s0, mask, lo, hi)
    b1, c1, r1 = extract(s1, mask, lo, hi)
    for body in [b0, b1]:
        assert not np.any(body & ~valid)
    assert b0.any() and b1.any()
    sensitivity = []
    for weak, strong in [(65, 79), (75, 89)]:
        a, b = np.percentile(positive, [weak, strong])
        for name, score, base in [('before', s0, b0), ('after', s1, b1)]:
            body, _, rr = extract(score, mask, a, b)
            sensitivity.append(dict(group=name, weak_percentile=weak, strong_percentile=strong, weak_threshold=float(a), strong_threshold=float(b), candidate_voxels=int(body.sum()), component_count=len(rr), IoU_with_central=float((body & base).sum() / max((body | base).sum(), 1))))
    csv_out('阈值敏感性.csv', sensitivity)
    csv_out('融合前三维连通体.csv', r0)
    csv_out('融合后三维连通体.csv', r1)
    np.savez_compressed(OUT / '河道体候选与坐标.npz', **m, before_body=b0, after_body=b1, before_component_ids=c0, after_component_ids=c1, before_score=s0.astype(np.float16), after_score=s1.astype(np.float16))
    report = dict(method='Shared-threshold 3D hysteresis and 26-neighbour connected voxel filtering', new_exploratory_extraction=True, not_the_existing_path_width_algorithm=True, before_weights=dict(seismic_attributes=0.47 / 0.83, seismic_facies=0.36 / 0.83), after_weights=dict(seismic_attributes=0.47, fused_facies=0.36, process=0.17), facies_weights=weights.tolist(), smoothing_sigma_IL_layer_XL=list(sig), weak_percentile=70, strong_percentile=84, weak_threshold=float(lo), strong_threshold=float(hi), threshold_source='before positive scores only; identical numeric thresholds for both groups', minimum_voxels=80, minimum_layers=4, before_candidate_voxels=int(b0.sum()), after_candidate_voxels=int(b1.sum()), before_component_count=len(r0), after_component_count=len(r1), body_voxel_IoU=float((b0 & b1).sum() / max((b0 | b1).sum(), 1)), reference_scales=dict(facies=fscale, final_score=sscale), validation='No internal-boundary truth. Candidate geometry, not validated channels or volume.', sensitivity=sensitivity)
    print(json.dumps({k: v for k, v in report.items() if k in ['before_candidate_voxels', 'after_candidate_voxels', 'before_component_count', 'after_component_count', 'body_voxel_IoU']}, ensure_ascii=False), flush=True)
    return (m, [b0, b1], report)
