from pathlib import Path
import json, csv, struct
ROOT = Path(__file__).resolve().parents[1]
import numpy as np
from scipy import ndimage as ndi
from channel_interpretation.segy import RegularSegyVolume
OUT = ROOT / '候选水道平面九宫格_20261104'
MAIN = ROOT / 'outputs/paper_main_labeme3_20261020'
INPUTS = {'candidates': ROOT / '河道体融合前后对比_20261103/河道体候选与坐标.npz', 'extraction_report': ROOT / '河道体融合前后对比_20261103/计算与方法报告.json', 'extraction_script': ROOT / 'scripts/build_voxel_channel_bodies_20261103.py', 'network': MAIN / 'full_volume/network_full_softmax_volume.npz', 'fusion': MAIN / 'full_volume/process_fused_volume.npz', 'attributes': ROOT / 'outputs/channel_seismic_attributes_v1/channel_stratigraphic_seismic_attributes.npz', 'process': ROOT / 'outputs/channel_process_prior_v1/delft3d_48layer_process_prior.npz', 'sites': MAIN / 'channel_revision_metrics.json', 'seismic': Path('E:/model/data/seismic')}
WINDOWS = [('下部', 0.66, 0.98), ('中部', 0.34, 0.72), ('上部', 0.02, 0.42)]

def csv_out(name, rows):
    with (OUT / name).open('w', encoding='utf-8-sig', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

def edges(a):
    a = np.asarray(a, float)
    return np.r_[a[0] - (a[1] - a[0]) / 2, (a[1:] + a[:-1]) / 2, a[-1] + (a[-1] - a[-2]) / 2]

def verify_coordinates(m):
    """Check every native XL header on every sampled IL, then interpolate coordinates.

The underlying survey is orthogonal/affine. Stop rather than silently distort if
this invariant fails. Stored fractional XL values came from attribute sampling.
"""
    v = RegularSegyVolume(INPUTS['seismic'])
    g = v.geometry
    with INPUTS['seismic'].open('rb') as f:
        textual = f.read(3200).decode('cp500')
        binary = f.read(400)
    assert struct.unpack_from('>h', binary, 54)[0] == 1, 'SEG-Y distance units are not metres'
    il, xl = (m['inlines'], m['crosslines'].astype(float))
    assert np.all(np.diff(il) > 0) and np.all(np.diff(xl) > 0)
    xy = np.empty((len(il), len(xl), 2), float)
    max_error = 0.0
    max_alternate_error = 0.0
    origin = None
    for i, inline in enumerate(il):
        start = (int(inline) - g.first_inline) * g.crossline_count
        headers = v._traces['header'][start:start + g.crossline_count]
        ils = v._header_i32(headers, 188)
        xls = v._header_i32(headers, 192)
        assert np.all(ils == inline)
        np.testing.assert_array_equal(xls, np.arange(g.first_crossline, g.last_crossline + 1))
        scalar = v._header_i16(headers, 70).astype(float)
        factor = np.where(scalar < 0, 1 / np.maximum(abs(scalar), 1), np.where(scalar > 0, scalar, 1))
        assert np.all(v._header_i16(headers, 88) == 1), 'Trace coordinate units are not lengths'
        xx = v._header_i32(headers, 180) * factor
        yy = v._header_i32(headers, 184) * factor
        sx = v._header_i32(headers, 72) * factor
        sy = v._header_i32(headers, 76) * factor
        max_alternate_error = max(max_alternate_error, float(np.max(abs(xx - sx))), float(np.max(abs(yy - sy))))
        if origin is None:
            origin = np.array([xx[0], yy[0]])
        expected_x = origin[0] + (inline - il[0]) * 12.5
        expected_y = origin[1] - (xls - xl[0]) * 12.5
        max_error = max(max_error, float(np.max(abs(xx - expected_x))), float(np.max(abs(yy - expected_y))))
        xy[i, :, 0] = np.interp(xl, xls, xx)
        xy[i, :, 1] = np.interp(xl, xls, yy)
    assert max_error < 0.011 and max_alternate_error < 0.011, 'Non-affine or inconsistent SEG-Y geometry: stop'
    x = (xy[:, 0, 0] - origin[0]) / 1000
    y = (origin[1] - xy[0, :, 1]) / 1000
    np.testing.assert_allclose(xy[:, :, 0], np.broadcast_to(x[:, None] * 1000 + origin[0], xy.shape[:2]), atol=0.011)
    np.testing.assert_allclose(xy[:, :, 1], np.broadcast_to(origin[1] - y[None, :] * 1000, xy.shape[:2]), atol=0.011)
    xe, ye = (edges(x), edges(y))
    area = np.diff(xe)[:, None] * np.diff(ye)[None, :]
    assert np.all(area > 0)
    report = dict(original_grid_m_per_index=[12.5, 12.5], sampled_inline_step_m=np.unique(np.round(np.diff(x) * 1000, 8)).tolist(), sampled_crossline_step_m_range=[float(np.diff(y).min() * 1000), float(np.diff(y).max() * 1000)], cell_area_km2_range=[float(area.min()), float(area.max())], reference_inline=float(il[0]), reference_crossline=float(xl[0]), reference_xy_m=origin.tolist(), local_axes='x=(SEG-Y X-X0)/1000; y=(Y0-SEG-Y Y)/1000; positive IL right, positive XL down', native_headers_checked=int(len(il) * g.crossline_count), max_affine_error_m=max_error, max_coordinate_header_disagreement_m=max_alternate_error, area_method='Midpoint cell edges, half-step extrapolation at full-grid endpoints; individual dx*dy', crs='Undefined in SEG-Y; local metric relative coordinates, not georeferenced latitude/longitude')
    return (x, y, xe, ye, area, xy, report)

def audit_inputs():
    with np.load(INPUTS['candidates']) as z:
        m = {k: z[k] for k in z.files}
    shape = m['before_body'].shape
    assert shape == (len(m['inlines']), len(m['fractions']), len(m['crosslines']))
    assert shape == m['after_body'].shape
    assert m['before_body'].dtype == bool and m['after_body'].dtype == bool
    assert np.all(np.diff(m['fractions']) > 0)
    envelope = m['lateral_mask']
    valid = np.broadcast_to(envelope[:, None], shape).copy()
    horizon_valid = np.isfinite(m['top_ms']) & np.isfinite(m['base_ms']) & (m['base_ms'] > m['top_ms'])
    assert np.all(horizon_valid[envelope]), 'Invalid interpreted top/base inside envelope'
    validity_report = {}
    sources = [('network', ['probabilities']), ('fusion', ['process_fused_supports']), ('attributes', ['amplitude', 'envelope', 'discontinuity', 'structural_texture']), ('process', ['channel_activity_prior', 'flow_energy_prior', 'erosion_prior', 'deposition_prior'])]
    bg = None
    for source, keys in sources:
        with np.load(INPUTS[source]) as z:
            for k in ['inlines', 'crosslines', 'fractions', 'lateral_mask']:
                np.testing.assert_array_equal(m[k], z[k], err_msg=f'{source}: {k} mismatch; no resampling permitted')
            if source in ['network', 'fusion', 'process']:
                for k in ['top_ms', 'base_ms']:
                    np.testing.assert_allclose(m[k], z[k], rtol=0, atol=0, equal_nan=True)
            for key in keys:
                a = z[key]
                ok = np.isfinite(a)
                if a.ndim == 4:
                    ok = ok.all(axis=1) & (a.astype(np.float32).sum(axis=1) > 0)
                validity_report[f'{source}.{key}'] = int((np.broadcast_to(envelope[:, None], shape) & ~ok).sum())
                valid &= ok
            if source == 'attributes':
                bg = z['max_envelope'].astype(float)
            if source == 'fusion':
                validity_report['fusion_class_support_fallback_to_network_voxels'] = int(((z['fusion_weight'] == 0) & np.broadcast_to(envelope[:, None], shape)).sum())
    for k in ['before_score', 'after_score']:
        valid &= np.isfinite(m[k])
    for k in ['before_body', 'after_body']:
        assert not np.any(m[k] & ~np.broadcast_to(envelope[:, None], shape)), f'{k} outside original envelope'
    excluded = int((np.broadcast_to(envelope[:, None], shape) & ~valid).sum())
    print('Audit common valid voxels:', valid.sum(), 'excluded:', excluded, flush=True)
    if excluded:
        print('Explicit common validity exclusion (not classified as non-candidate):', validity_report, flush=True)
    assert excluded == 0, 'Unexpected missing data: report and review before publication'
    assert np.isfinite(bg[envelope]).all()
    report = json.loads(INPUTS['extraction_report'].read_text(encoding='utf-8'))
    assert int(m['before_body'].sum()) == report['before_candidate_voxels']
    assert int(m['after_body'].sum()) == report['after_candidate_voxels']
    assert report['threshold_source'].startswith('before positive scores only')
    return (m, valid, bg, report, validity_report)

def project(m, valid, area):
    output = []
    rows = []
    f = m['fractions'].astype(float)
    for name, lo, hi in WINDOWS:
        ids = np.flatnonzero((f >= lo - 1e-07) & (f <= hi + 1e-07))
        assert len(ids)
        vv = valid[:, ids, :]
        plane_valid = vv.any(axis=1)
        a = (m['before_body'][:, ids, :] & vv).any(axis=1)
        b = (m['after_body'][:, ids, :] & vv).any(axis=1)
        common = a & b
        removed = a & ~b
        added = b & ~a
        assert not np.any(common & removed | common & added | removed & added)
        np.testing.assert_array_equal(a, common | removed)
        np.testing.assert_array_equal(b, common | added)
        masks = dict(before=a, after=b, common=common, removed=removed, added=added)
        areas = {k: float(area[v].sum()) for k, v in masks.items()}
        assert np.isclose(areas['before'], areas['common'] + areas['removed'], atol=1e-10)
        assert np.isclose(areas['after'], areas['common'] + areas['added'], atol=1e-10)
        union = areas['common'] + areas['removed'] + areas['added']
        iou = areas['common'] / union if union else np.nan
        net = 100 * (areas['after'] - areas['before']) / areas['before'] if areas['before'] else np.nan
        classes = np.zeros(a.shape, np.uint8)
        classes[common] = 1
        classes[removed] = 2
        classes[added] = 3
        row = {'窗口': name, 'f下限': lo, 'f上限': hi, '实际f最小': float(f[ids].min()), '实际f最大': float(f[ids].max()), '层数': len(ids), '融合前面积_km2': areas['before'], '融合后面积_km2': areas['after'], '共有面积_km2': areas['common'], '减少面积_km2': areas['removed'], '新增面积_km2': areas['added'], '净面积变化率_pct': net, '投影交并比': iou, '共同有效面积_km2': float(area[plane_valid].sum()), **{k + '_像元数': int(v.sum()) for k, v in masks.items()}}
        rows.append(row)
        output.append(dict(name=name, lo=lo, hi=hi, ids=ids, valid=plane_valid, classes=classes, **masks, stats=row))
    print(json.dumps(rows, ensure_ascii=False, indent=2), flush=True)
    csv_out('各窗口二维面积与差异统计.csv', rows)
    return output

def select_boxes(panels, m, x, y, xe, ye, area):
    """Diagnostic boxes selected from true difference masks; no geometry editing.

Prefer M1-M3 if their strongest local change is at least 85% of the global one.
Third selection seeks retained pieces of one pre-component separated in post.
Connectivity is 8-neighbour for this *selection diagnostic only*.
"""
    sites = json.loads(INPUTS['sites'].read_text(encoding='utf-8'))['path_spacing_sites']
    nx = int(round(2.8 / np.median(np.diff(x))))
    ny = int(round(2.0 / np.median(np.diff(y))))
    nx += (nx + 1) % 2
    ny += (ny + 1) % 2
    out = []
    for idx, kind in [(0, 'removed'), (1, 'added'), (2, 'topology')]:
        p = panels[idx]
        category = kind
        topology_info = {}
        if kind == 'topology':
            la, na = ndi.label(p['before'], np.ones((3, 3), bool))
            lb, nb = ndi.label(p['after'], np.ones((3, 3), bool))
            best = None
            for ca in range(1, na + 1):
                overlap = np.bincount(lb[la == ca], minlength=nb + 1)
                overlap[0] = 0
                children = np.flatnonzero(overlap >= 30)
                if len(children) < 2:
                    continue
                children = children[np.argsort(overlap[children])[::-1]][:5]
                for j, cb in enumerate(children):
                    for cc in children[j + 1:]:
                        da = ndi.distance_transform_edt(~((la == ca) & (lb == cb)), sampling=(np.median(np.diff(x)), np.median(np.diff(y))))
                        db = ndi.distance_transform_edt(~((la == ca) & (lb == cc)), sampling=(np.median(np.diff(x)), np.median(np.diff(y))))
                        score = np.where(p['removed'] & (la == ca), da + db, np.inf)
                        target = np.unravel_index(np.argmin(score), score.shape)
                        distance = float(score[target])
                        if best is None or distance < best[0]:
                            best = (distance, target, ca, int(cb), int(cc), int(overlap[cb]), int(overlap[cc]))
            if best is not None and best[0] < 1.8:
                r, c = best[1]
                reason = '同一融合前二维连通区对应两个融合后连通区，框选其间减少范围，供核查平面分离变化'
                topology_info = dict(distance_sum_km=best[0], pre_component=best[2], post_components=list(best[3:5]), overlap_pixels=list(best[5:7]))
                chosen_m = ''
                category = '二维连接关系变化待核查'
            else:
                kind = 'removed'
                category = '局部范围收缩'
                reason = '未找到满足条件的明确平面分离位置，改选真实收缩范围'
        if kind != 'topology':
            change = p[kind].astype(float) * area
            score = ndi.uniform_filter(change, size=(nx, ny), mode='constant') * nx * ny
            score[~p[kind]] = -1
            assert np.max(score) > 0, f'No {kind} changes: do not fabricate a box'
            r, c = np.unravel_index(np.argmax(score), score.shape)
            global_max = score[r, c]
            chosen_m = ''
            for s in sites:
                rr = int(np.argmin(abs(m['inlines'] - s['inline'])))
                cc = int(np.argmax(score[rr]))
                if score[rr, cc] >= 0.85 * global_max and score[rr, cc] > 0:
                    r, c = (rr, cc)
                    chosen_m = s['label']
                    break
            reason = '固定大小局部窗口内减少面积显著' if kind == 'removed' else '固定大小局部窗口内新增面积显著'
        r0 = max(0, r - nx // 2)
        r1 = min(len(x), r0 + nx)
        r0 = max(0, r1 - nx)
        c0 = max(0, c - ny // 2)
        c1 = min(len(y), c0 + ny)
        c0 = max(0, c1 - ny)
        box = (xe[r0], xe[r1], ye[c0], ye[c1])
        region = np.s_[r0:r1, c0:c1]
        nearest = min(sites, key=lambda s: abs(float(m['inlines'][r]) - s['inline']))
        row = {'编号': f'C{idx + 1}', '窗口': p['name'], '选点依据': reason, 'Inline最小_中心': int(m['inlines'][r0]), 'Inline最大_中心': int(m['inlines'][r1 - 1]), 'Crossline最小_中心': float(m['crosslines'][c0]), 'Crossline最大_中心': float(m['crosslines'][c1 - 1]), 'Inline相对距离最小_km_框边界': float(box[0]), 'Inline相对距离最大_km_框边界': float(box[1]), 'Crossline相对距离最小_km_框边界': float(box[2]), 'Crossline相对距离最大_km_框边界': float(box[3]), '建议核查Inline': int(m['inlines'][r]), '建议核查Crossline': float(m['crosslines'][c]), '框内减少面积_km2': float(area[region][p['removed'][region]].sum()), '框内新增面积_km2': float(area[region][p['added'][region]].sum()), '最近M位置': nearest['label'], '最近M的Inline': nearest['inline'], '距最近M的Inline方向距离_km': abs(float(m['inlines'][r]) - nearest['inline']) * 0.0125, '优先选中M剖面': chosen_m or '否；按真实变化另设C编号', '二维连接诊断': json.dumps(topology_info, ensure_ascii=False)}
        out.append(dict(row=idx, box=box, label=f'C{idx + 1}', record=row))
    csv_out('C1-C3局部核查位置坐标.csv', [b['record'] for b in out])
    print('Boxes', json.dumps([b['record'] for b in out], ensure_ascii=False), flush=True)
    return out
