from pathlib import Path
import csv
import hashlib
import json
ROOT = Path(__file__).resolve().parents[1]
import numpy as np
from build_voxel_channel_bodies_20261103 import extract, shared_normalize
from channel_interpretation.joint_channel_tracking import masked_joint_gaussian, normalize_layers
OUT = ROOT / '三维候选水道体消融_20261111'
MAIN = ROOT / 'outputs/paper_main_labeme3_20261020/full_volume'
SOURCES = {'network': MAIN / 'network_full_softmax_volume.npz', 'fusion': MAIN / 'process_fused_volume.npz', 'attributes': ROOT / 'outputs/channel_seismic_attributes_v1/channel_stratigraphic_seismic_attributes.npz', 'process': ROOT / 'outputs/channel_process_prior_v1/delft3d_48layer_process_prior.npz', 'candidates': ROOT / '河道体融合前后对比_20261103/河道体候选与坐标.npz', 'report': ROOT / '河道体融合前后对比_20261103/计算与方法报告.json', 'projections': ROOT / '候选水道平面九宫格_20261104/二维投影掩膜与实际坐标.npz', 'audit': ROOT / '候选水道平面九宫格_20261104/核查记录.json'}
NAMES = {'baseline': '地震基线', 'support_only': '仅构型支持度融合', 'direct_only': '仅直接过程评分', 'full': '完整融合'}
WINDOWS = [('下部', 0.66, 0.98), ('中部', 0.34, 0.72), ('上部', 0.02, 0.42)]
FORMULAS = {'baseline': '(0.47 S + 0.36 F0) / 0.83', 'support_only': '(0.47 S + 0.36 F1) / 0.83', 'direct_only': '0.47 S + 0.36 F0 + 0.17 Gp', 'full': '0.47 S + 0.36 F1 + 0.17 Gp'}

def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()

def csv_write(name, rows):
    with (OUT / name).open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

def load(path, fields):
    with np.load(path) as data:
        return {key: data[key] for key in fields}

def iou(a, b):
    union = int((a | b).sum())
    return float((a & b).sum() / union) if union else 1.0

def calculate():
    source_hashes = {key: digest(path) for key, path in SOURCES.items()}
    audit = json.loads(SOURCES['audit'].read_text(encoding='utf-8'))
    for key in ['network', 'fusion', 'attributes', 'process', 'candidates']:
        assert source_hashes[key] == audit['input_sha256'][key], f'Changed production input: {key}'
    reference = json.loads(SOURCES['report'].read_text(encoding='utf-8'))
    geometry_keys = ['inlines', 'crosslines', 'fractions', 'lateral_mask']
    geo = load(SOURCES['network'], geometry_keys)
    for key in ['fusion', 'attributes', 'process', 'projections', 'candidates']:
        other = load(SOURCES[key], geometry_keys)
        for field in geometry_keys:
            np.testing.assert_array_equal(geo[field], other[field])
    mask = geo['lateral_mask']
    shape = (len(geo['inlines']), len(geo['fractions']), len(geo['crosslines']))
    valid = np.broadcast_to(mask[:, None, :], shape)
    facies = []
    weights = np.array([0.18, 0.34, 0.2, 0.08, 0.12, 0.08], np.float32)
    for source, field in [('network', 'probabilities'), ('fusion', 'process_fused_supports')]:
        with np.load(SOURCES[source]) as data:
            supports = data[field]
        score = np.zeros(shape, np.float32)
        for c, weight in enumerate(weights):
            score += weight * supports[:, c].astype(np.float32)
        assert np.isfinite(score[valid]).all()
        facies.append(score)
        del supports
    f0, f1, fscale = shared_normalize(facies[0], facies[1], mask)
    del facies
    attributes = load(SOURCES['attributes'], ['amplitude', 'envelope', 'discontinuity', 'structural_texture'])
    seismic = normalize_layers(0.18 * abs(attributes['amplitude'].astype(np.float32)) + 0.36 * attributes['envelope'].astype(np.float32) + 0.28 * attributes['discontinuity'].astype(np.float32) + 0.18 * attributes['structural_texture'].astype(np.float32), mask)
    del attributes
    process = load(SOURCES['process'], ['channel_activity_prior', 'flow_energy_prior', 'erosion_prior', 'deposition_prior'])
    gp = normalize_layers(0.38 * process['channel_activity_prior'].astype(np.float32) + 0.24 * process['flow_energy_prior'].astype(np.float32) + 0.19 * process['erosion_prior'].astype(np.float32) + 0.19 * process['deposition_prior'].astype(np.float32), mask)
    del process
    raw = {'baseline': (0.47 * seismic + 0.36 * f0) / 0.83, 'support_only': (0.47 * seismic + 0.36 * f1) / 0.83, 'direct_only': 0.47 * seismic + 0.36 * f0 + 0.17 * gp, 'full': 0.47 * seismic + 0.36 * f1 + 0.17 * gp}
    del f0, f1, seismic, gp
    sigma = tuple(reference['smoothing_sigma_IL_layer_XL'])
    base_smooth = masked_joint_gaussian(raw.pop('baseline'), mask, sigma)
    base_score, _, scale = shared_normalize(base_smooth, base_smooth, mask)
    np.testing.assert_allclose(scale, reference['reference_scales']['final_score'], rtol=0, atol=0)
    np.testing.assert_allclose(fscale, reference['reference_scales']['facies'], rtol=0, atol=0)
    weak, strong = np.percentile(base_score[valid & (base_score > 0)], [70, 84])
    np.testing.assert_allclose([weak, strong], [reference['weak_threshold'], reference['strong_threshold']], rtol=0, atol=0)
    bodies = {}
    components = {}
    bodies['baseline'], _, components['baseline'] = extract(base_score, mask, weak, strong)
    for key in ['support_only', 'direct_only', 'full']:
        smooth = masked_joint_gaussian(raw.pop(key), mask, sigma)
        _, score, candidate_scale = shared_normalize(base_smooth, smooth, mask)
        np.testing.assert_array_equal(scale, candidate_scale)
        bodies[key], _, components[key] = extract(score, mask, weak, strong)
        print(key, int(bodies[key].sum()), flush=True)
    with np.load(SOURCES['candidates']) as saved:
        np.testing.assert_array_equal(bodies['baseline'], saved['before_body'])
        np.testing.assert_array_equal(bodies['full'], saved['after_body'])
    assert int(bodies['baseline'].sum()) == 385482
    assert int(bodies['full'].sum()) == 276845
    print('Exact reproduction of both archived candidate masks passed', flush=True)
    projection = load(SOURCES['projections'], ['x_km', 'y_km', 'x_edges_km', 'y_edges_km', 'cell_area_km2', 'window0_ids', 'window1_ids', 'window2_ids', 'window0_before', 'window1_before', 'window2_before', 'window0_after', 'window1_after', 'window2_after'])
    voxel_rows = []
    for key, body in bodies.items():
        assert not np.any(body & ~valid)
        for component in components[key]:
            assert component['voxels'] >= 80 and component['layer_count'] >= 4
        n = int(body.sum())
        voxel_rows.append({'group': key, '组别': NAMES[key], '候选体素数': n, '相对基线净变化_pct': 100 * (n / bodies['baseline'].sum() - 1), '相对基线三维IoU': iou(body, bodies['baseline']), '相对完整融合三维IoU': iou(body, bodies['full']), '三维连通体数': len(components[key]), '相对基线退出体素': int((bodies['baseline'] & ~body).sum()), '相对基线新增体素': int((body & ~bodies['baseline']).sum())})
    maps = {}
    window_rows = []
    for w, (name, lo, hi) in enumerate(WINDOWS):
        ids = projection[f'window{w}_ids']
        expected_ids = np.flatnonzero((geo['fractions'] >= lo - 1e-07) & (geo['fractions'] <= hi + 1e-07))
        np.testing.assert_array_equal(ids, expected_ids)
        maps[w] = {key: body[:, ids, :].any(axis=1) for key, body in bodies.items()}
        np.testing.assert_array_equal(maps[w]['baseline'], projection[f'window{w}_before'])
        np.testing.assert_array_equal(maps[w]['full'], projection[f'window{w}_after'])
        area = projection['cell_area_km2']
        baseline = maps[w]['baseline']
        baseline_area = float(area[baseline].sum())
        for key, p in maps[w].items():
            common = float(area[baseline & p].sum())
            removed = float(area[baseline & ~p].sum())
            added = float(area[p & ~baseline].sum())
            total = float(area[p].sum())
            np.testing.assert_allclose(total, common + added)
            np.testing.assert_allclose(baseline_area, common + removed)
            window_rows.append({'窗口': name, 'group': key, '组别': NAMES[key], 'f下限': lo, 'f上限': hi, '层数': len(ids), '投影面积_km2': total, '相对基线净变化_pct': 100 * (total / baseline_area - 1), '相对基线投影IoU': common / (common + removed + added), '共有面积_km2': common, '退出面积_km2': removed, '新增面积_km2': added})
    csv_write('三维体素消融统计.csv', voxel_rows)
    csv_write('三个窗口投影消融统计.csv', window_rows)
    np.savez_compressed(OUT / '四组候选体与投影掩膜.npz', **geo, **{key + '_body': value for key, value in bodies.items()}, **{f'window{w}_{key}': p for w, row in maps.items() for key, p in row.items()})
    report = {'formulas': FORMULAS, 'design': 'Two-by-two factorial diagnostic of support fusion and direct process scoring. When the direct term is omitted, remaining weights are normalized by 0.83.', 'normalization': 'F0 and F1 use baseline layerwise P5/P95 endpoints. All four smoothed scores use the identical baseline final endpoints.', 'thresholds': [float(weak), float(strong)], 'percentiles': [70, 84], 'sigma_IL_layer_XL': sigma, 'minimum_voxels': 80, 'minimum_layers': 4, 'connectivity': 26, 'baseline_and_full_masks_exactly_reproduced': True, 'projection': 'Union of retained voxels over each archived overlapping window, using audited coordinate cell areas.', 'limitation': 'Conditional candidate-geometry effects with fixed network, envelope, priors, scales and extraction rules. No independent internal-boundary truth or accuracy gain is established.', 'source_sha256': source_hashes, 'source_files_unchanged': True, 'voxel_statistics': voxel_rows, 'window_statistics': window_rows}
    assert all((digest(path) == source_hashes[key] for key, path in SOURCES.items()))
    report['script_sha256'] = digest(Path(__file__))
    (OUT / '计算与核查记录.json').write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    return (geo, projection, maps, voxel_rows, window_rows)
