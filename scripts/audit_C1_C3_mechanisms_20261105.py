import json, csv
import numpy as np
from scipy import ndimage as ndi
import plot_fusion_point_example_20261104 as s
ROOT = s.ROOT
OUT = ROOT / 'C1-C3局部变化机制核查_20261105'
SECTIONS = ROOT / 'C1-C3局部地震剖面对照_20261105/选线与坐标核对记录.json'

def scalar(x):
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, np.generic):
        return x.item()
    raise TypeError(type(x).__name__)

def write_csv(name, rows):
    if not rows:
        return
    keys = list(dict.fromkeys((k for row in rows for k in row)))
    with (OUT / name).open('w', encoding='utf-8-sig', newline='') as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)

def stats(v):
    a = np.asarray(v, dtype=float)
    return dict(n=int(a.size), mean=float(a.mean()), median=float(np.median(a)), q25=float(np.percentile(a, 25)), q75=float(np.percentile(a, 75)), minimum=float(a.min()), maximum=float(a.max())) if a.size else dict(n=0)

def main():
    OUT.mkdir(exist_ok=True)
    hashes = {key: s.sha(p) for key, p in s.FILES.items()}
    sections = json.loads(SECTIONS.read_text(encoding='utf-8'))['rows']
    m = s.load(s.FILES['candidates'])
    pre = s.load(s.FILES['network'])
    post = s.load(s.FILES['fusion'])
    proc = s.load(s.FILES['process'])
    attr = s.load(s.FILES['attributes'])
    reg = s.load(s.FILES['registration'])
    for src in [pre, post, proc, attr]:
        for key in ['inlines', 'crosslines', 'fractions', 'lateral_mask']:
            np.testing.assert_array_equal(src[key], m[key])
    np.testing.assert_array_equal(pre['class_codes'], np.arange(1, 7))
    np.testing.assert_array_equal(reg['target_inlines'], m['inlines'])
    np.testing.assert_array_equal(reg['target_crosslines'], m['crosslines'])
    calc = s.reproduce_candidates(m, pre, post, attr, proc)
    lo, hi = (calc['lo'], calc['hi'])
    mask = m['lateral_mask']
    fs = m['fractions']
    xl = m['crosslines']
    il = m['inlines']
    eta = abs(reg['target_channel_eta'].astype(np.float32))
    scale = np.array(calc['sscale'])
    raw_cut = (scale[:, 0] + lo * np.maximum(scale[:, 1] - scale[:, 0], 1e-08))[None, :, None]
    rawweak = [calc['raw' + str(n)] >= raw_cut for n in [0, 1]]
    weak = [mask[:, None] & (calc['s' + str(n)] >= lo) for n in [0, 1]]
    global_summaries = []
    for n in [0, 1]:
        labs, num = ndi.label(weak[n], np.ones((3, 3, 3), bool))
        size = np.bincount(labs.ravel())
        strong = np.bincount(labs[calc['s' + str(n)] >= hi], minlength=len(size))
        layercounts = np.zeros(len(size), int)
        for k in range(len(fs)):
            layercounts[np.unique(labs[:, k])] += 1
        global_summaries.append((labs, size, strong, layercounts))
    point_rows = []
    support_rows = []
    region_rows = []
    full_report = []
    point_reports = []
    qcache = {}

    def q_at_layer(k):
        if k not in qcache:
            q, trace = s.capture_prior(float(fs[k]), eta, mask, [proc[key][:, k].astype(np.float32) for key in s.PROC])
            p = pre['probabilities'][:, :, k].transpose(1, 0, 2).astype(np.float32)
            conf = proc['process_confidence'][:, k].astype(np.float32)
            weight = np.clip(0.1 + 0.32 * conf * (1 - 0.3 * p.max(axis=0)), 0.1, 0.36)
            weight[~mask] = 0
            invalid = mask & ((q.sum(axis=0) < 0.5) | ~np.isfinite(conf))
            q[:, invalid] = p[:, invalid]
            weight[invalid] = 0
            fused = s.logarithmic_support_pool(p, q, weight, mask)
            np.testing.assert_array_equal(fused.astype(np.float16), post['process_fused_supports'][:, :, k].transpose(1, 0, 2))
            np.testing.assert_array_equal(weight.astype(np.float16), post['fusion_weight'][:, k])
            qcache[k] = (q, trace, weight, fused)
        return qcache[k]
    for row in sections:
        region = row['region']
        i = row['inline_index']
        box = row['original_box']
        a, b = row['f_window']
        cw = (xl >= float(box['Crossline最小_中心'])) & (xl <= float(box['Crossline最大_中心']))
        fw = (fs >= a - 1e-07) & (fs <= b + 1e-07)
        roi = fw[:, None] & cw[None, :]
        before = m['before_body'][i]
        after = m['after_body'][i]
        change = (after & ~before if region == 'C2' else before & ~after) & roi
        valid = reg['registration_mask'][i][None, :] & np.isfinite(eta[i])[None, :] & mask[i][None, :]
        valid = np.broadcast_to(valid, change.shape).copy()
        for key in s.PROC + ['process_confidence']:
            valid &= np.isfinite(proc[key][i])
        crossing = (calc['s0'][i] < lo) & (calc['s1'][i] >= lo) if region == 'C2' else (calc['s0'][i] >= lo) & (calc['s1'][i] < lo)
        eligible = change & valid & (post['fusion_weight'][i] > 0)
        preferred = eligible & crossing if (eligible & crossing).any() else eligible
        labs, n = ndi.label(preferred, np.ones((3, 3), bool))
        sizes = np.bincount(labs.ravel())
        sizes[0] = 0
        if not n:
            raise ValueError(f'No eligible point in {region}')
        coords = np.argwhere(labs == np.argmax(sizes))
        centroid = coords.mean(axis=0)
        k, c = map(int, coords[np.argmin(((coords - centroid) ** 2).sum(axis=1))])
        idx = (i, k, c)
        q, trace, weight, fused = q_at_layer(k)
        p = pre['probabilities'][i, :, k, c].astype(np.float32)
        qp = q[:, i, c]
        fr = post['process_fused_supports'][i, :, k, c].astype(np.float32)
        assert int(np.argmax(p) + 1) == int(pre['labels'][idx])
        assert int(np.argmax(fr) + 1) == int(post['labels'][idx])
        for arr in [p, qp, fr]:
            np.testing.assert_allclose(arr.sum(), 1, atol=0.002, rtol=0)
        position = {key: float(trace[key][i, c]) if isinstance(trace[key], np.ndarray) else float(trace[key]) for key in ['axis', 'axial_margin', 'outer_margin', 'bottom_band', 'middle_band', 'upper_band', 'low_energy', 'process_gradient']}
        position.update(eta_signed=float(reg['target_channel_eta'][i, c]), f=float(fs[k]))
        decisions = []
        for j, tag in enumerate(['before', 'after']):
            lab, sz, seeds, layers = global_summaries[j]
            code = int(lab[idx])
            on = bool(weak[j][idx])
            dec = dict(group=tag, score=float(calc['s' + str(j)][idx]), passes_weak=on, passes_strong=bool(calc['s' + str(j)][idx] >= hi), raw_before_smoothing=float(calc['raw' + str(j)][idx]), smoothed_before_final_scaling=float(calc['smooth' + str(j)][idx]), same_scale_pre_smoothing_weak_pass=bool(rawweak[j][idx]), final_candidate=bool(m[tag + '_body'][idx]), final_component_id=int(m[tag + '_component_ids'][idx]), weak_component_label=code, weak_component_voxels=int(sz[code]) if on else 0, weak_component_layers=int(layers[code]) if on else 0, weak_component_strong_seeds=int(seeds[code]) if on else 0)
            assert dec['final_candidate'] == (on and dec['weak_component_voxels'] >= 80 and (dec['weak_component_layers'] >= 4) and (dec['weak_component_strong_seeds'] > 0))
            decisions.append(dec)
        point = dict(region=region, index_0based=list(idx), inline=int(il[i]), crossline=float(xl[c]), f=float(fs[k]), twt_ms=float(m['top_ms'][i, c] + fs[k] * (m['base_ms'][i, c] - m['top_ms'][i, c])), selection='Within this selected Inline, original C box and f window; prioritize true weak-threshold crossings, select largest 8-neighbour changed patch then nearest index centroid, row-major tie.', selected_patch_voxels=int(sizes.max()), process={key: float(proc[key][idx]) for key in s.PROC + ['process_confidence']}, position=position, lambda_computed=float(weight[i, c]), lambda_stored_float16=float(post['fusion_weight'][idx]), p=p.tolist(), q=qp.tolist(), raw_q=trace['scores'][:, i, c].tolist(), fused_support_used=fr.tolist(), before_class=int(pre['labels'][idx]), after_class=int(post['labels'][idx]), score_terms={key: float(calc[key][idx]) for key in ['f0', 'f1', 'weighted_f0', 'weighted_f1', 'seismic', 'proc_support', 'raw0', 'raw1', 'smooth0', 'smooth1', 's0', 's1']}, weak_threshold=lo, strong_threshold=hi, same_scale_raw_weak_cutoff=float(raw_cut[0, k, 0]), decisions=decisions)
        point['raw_score_change_identity'] = dict(facies_change_term=0.36 * (point['score_terms']['f1'] - point['score_terms']['f0']), direct_process_reweighting_term=0.17 * (point['score_terms']['proc_support'] - point['score_terms']['raw0']), observed_raw_change=point['score_terms']['raw1'] - point['score_terms']['raw0'])
        terms = point['raw_score_change_identity']
        np.testing.assert_allclose(terms['facies_change_term'] + terms['direct_process_reweighting_term'], terms['observed_raw_change'], atol=1e-07, rtol=0)
        point_reports.append(point)
        point_rows.append(dict(region=region, inline=point['inline'], crossline=point['crossline'], twt_ms=point['twt_ms'], index=str(idx), **point['process'], **position, fusion_weight=point['lambda_computed'], before_class=point['before_class'], after_class=point['after_class'], before_score=point['score_terms']['s0'], after_score=point['score_terms']['s1'], weak_threshold=lo, strong_threshold=hi, before_candidate=decisions[0]['final_candidate'], after_candidate=decisions[1]['final_candidate'], before_component_id=decisions[0]['final_component_id'], after_component_id=decisions[1]['final_component_id']))
        for j in range(6):
            support_rows.append(dict(region=region, inline=int(il[i]), crossline=float(xl[c]), f=float(fs[k]), code=f'U{j + 1}', name=s.CN[j], p=float(p[j]), raw_q=float(trace['scores'][j, i, c]), q=float(qp[j]), fused_used=float(fr[j])))
        region_stats = dict(region=region, inline=int(il[i]), scope='Selected Inline intersected with original C box and f window; changed voxels only', changed_voxels=int(change.sum()), valid_changed_voxels=int((change & valid).sum()), weak_crossing_voxels=int((change & crossing).sum()), both_weak_but_retention_changes=int((change & weak[0][i] & weak[1][i]).sum()), before_weak_pass=int((change & weak[0][i]).sum()), after_weak_pass=int((change & weak[1][i]).sum()), before_strong_pass=int((change & (calc['s0'][i] >= hi)).sum()), after_strong_pass=int((change & (calc['s1'][i] >= hi)).sum()), after_raw_passes_same_scale_weak=int((change & rawweak[1][i]).sum()), after_smoothed_pass_but_raw_below_same_cut=int((change & weak[1][i] & ~rawweak[1][i]).sum()), before_score=stats(calc['s0'][i][change]), after_score=stats(calc['s1'][i][change]), direct_process_support=stats(calc['proc_support'][i][change]), before_facies_support=stats(calc['f0'][i][change]), after_facies_support=stats(calc['f1'][i][change]), class_changes=int((change & (pre['labels'][i] != post['labels'][i])).sum()), process_metrics={key: stats(proc[key][i][change]) for key in s.PROC + ['process_confidence']})
        retained_both_weak = change & weak[0][i] & weak[1][i]
        rejected_group = 0 if region == 'C2' else 1
        labs3, sz, seeds, layers = global_summaries[rejected_group]
        rejects = []
        for code in np.unique(labs3[i][retained_both_weak]):
            if code == 0:
                continue
            rejects.append(dict(weak_component_label=int(code), affected_section_voxels=int((retained_both_weak & (labs3[i] == code)).sum()), component_voxels=int(sz[code]), component_layers=int(layers[code]), strong_seed_count=int(seeds[code]), fails_size=bool(sz[code] < 80), fails_layer_count=bool(layers[code] < 4), fails_strong_seed=bool(seeds[code] == 0)))
        region_stats['both_weak_retention_change_details'] = rejects
        region_stats['raw_score_change_identity_means'] = dict(facies_change_term=float((0.36 * (calc['f1'][i] - calc['f0'][i]))[change].mean()), direct_process_reweighting_term=float((0.17 * (calc['proc_support'][i] - calc['raw0'][i]))[change].mean()), observed_raw_change=float((calc['raw1'][i] - calc['raw0'][i])[change].mean()))
        pmean = []
        qmean = []
        rmean = []
        weights = []
        for layer in np.flatnonzero(change.any(axis=1)):
            qq, _, ww, _ = q_at_layer(int(layer))
            columns = change[layer]
            pmean.extend(pre['probabilities'][i, :, layer, columns].astype(float))
            qmean.extend(qq[:, i, columns].T.astype(float))
            rmean.extend(post['process_fused_supports'][i, :, layer, columns].astype(float))
            weights.extend(ww[i, columns].astype(float))
        region_stats['mean_p'] = np.array(pmean).mean(axis=0).tolist()
        region_stats['mean_q'] = np.array(qmean).mean(axis=0).tolist()
        region_stats['mean_fused'] = np.array(rmean).mean(axis=0).tolist()
        for key in ['mean_p', 'mean_q', 'mean_fused']:
            np.testing.assert_allclose(sum(region_stats[key]), 1, atol=0.002, rtol=0)
        region_stats['fusion_weight'] = stats(weights)
        full_report.append(region_stats)
        region_rows.append(dict(region=region, inline=int(il[i]), changed_voxels=region_stats['changed_voxels'], threshold_crossings=region_stats['weak_crossing_voxels'], both_weak_retention_changed=region_stats['both_weak_but_retention_changes'], mean_score_before=region_stats['before_score']['mean'], mean_score_after=region_stats['after_score']['mean'], median_score_before=region_stats['before_score']['median'], median_score_after=region_stats['after_score']['median'], raw_after_same_scale_weak_pass=region_stats['after_raw_passes_same_scale_weak'], after_smoothing_pass_raw_below=region_stats['after_smoothed_pass_but_raw_below_same_cut'], after_strong_voxels=region_stats['after_strong_pass'], class_change_voxels=region_stats['class_changes'], mean_lambda=region_stats['fusion_weight']['mean']))
        print(region, 'point', idx, 'counts', region_stats['changed_voxels'], region_stats['weak_crossing_voxels'], flush=True)
    row = sections[2]
    i = row['inline_index']
    low, high = row['f_window']
    fw = (fs >= low - 1e-07) & (fs <= high + 1e-07)
    visible = (xl >= row['xlim_crossline'][0]) & (xl <= row['xlim_crossline'][1])
    local = m['before_body'][i] & fw[:, None]
    edge_runs = []
    xe = s.body.edges(xl)
    for c in np.flatnonzero(visible):
        if c == 0:
            continue
        ks = np.flatnonzero(local[:, c] & ~local[:, c - 1])
        groups = np.split(ks, np.flatnonzero(np.diff(ks) > 1) + 1)
        for group in groups:
            if len(group) < 3:
                continue
            left_valid = bool(mask[i, c - 1])
            right_valid = bool(mask[i, c])
            edge_runs.append(dict(inline=int(il[i]), crossline_cell_edge=float(xe[c]), inside_XL=float(xl[c]), outside_XL=float(xl[c - 1]), layers=len(group), f_min=float(fs[group.min()]), f_max=float(fs[group.max()]), inside_lateral_valid=right_valid, outside_lateral_valid=left_valid, inside_registration_valid=bool(reg['registration_mask'][i, c]), outside_registration_valid=bool(reg['registration_mask'][i, c - 1]), outside_before_scores=calc['s0'][i, group, c - 1].tolist(), inside_before_scores=calc['s0'][i, group, c].tolist(), outside_above_weak=int(weak[0][i, group, c - 1].sum()), outside_retained=int(m['before_body'][i, group, c - 1].sum()), f_window_creates_vertical_edge=False, raw_seismic_contains_both_XL=True, origin='lateral_valid_mask_edge' if not left_valid else 'below_weak_score' if not weak[0][i, group, c - 1].any() else 'candidate_selection_edge'))
    edge_runs.sort(key=lambda x: (x['crossline_cell_edge'], -x['layers']))
    after = m['after_body'][i] & fw[:, None] & visible[None, :]
    labs, n = ndi.label(after, np.ones((3, 3), bool))
    patches = []
    for patchid in range(1, n + 1):
        kc = np.argwhere(labs == patchid)
        indices = (np.full(len(kc), i), kc[:, 0], kc[:, 1])
        ids = np.unique(m['after_component_ids'][indices])
        components = []
        for component_id in ids:
            whole = m['after_component_ids'] == component_id
            rr, kk, cc = np.where(whole)
            assert component_id > 0
            components.append(dict(id=int(component_id), voxels=int(whole.sum()), inline_range=[int(il[rr.min()]), int(il[rr.max()])], f_range=[float(fs[kk.min()]), float(fs[kk.max()])], crossline_range=[float(xl[cc.min()]), float(xl[cc.max()])], appearances_in_this_windowed_section=[int(v) for v in np.unique(labs[after & (m['after_component_ids'][i] == component_id)]) if v > 0]))
        contacts = []
        for di in [-1, 1]:
            contact = set()
            for k, c in kc:
                for dk in [-1, 0, 1]:
                    for dc in [-1, 0, 1]:
                        if 0 <= k + dk < len(fs) and 0 <= c + dc < len(xl):
                            code = int(m['after_component_ids'][i + di, k + dk, c + dc])
                            if code in ids:
                                contact.add((k + dk, c + dc))
            contacts.append(dict(inline=int(il[i + di]), touching_candidate_voxels=len(contact)))
        patches.append(dict(patch_2D_id=patchid, voxels=len(kc), crossline_range=[float(xl[kc[:, 1]].min()), float(xl[kc[:, 1]].max())], f_range=[float(fs[kc[:, 0]].min()), float(fs[kc[:, 0]].max())], full_3D_components=components, adjacent_Inline_26_neighbour_contacts=contacts))
    row = sections[1]
    i = row['inline_index']
    low, high = row['f_window']
    fw = (fs >= low - 1e-07) & (fs <= high + 1e-07)
    visible = (xl >= row['xlim_crossline'][0]) & (xl <= row['xlim_crossline'][1])
    section_after = m['after_body'][i] & fw[:, None] & visible[None, :]
    labels, n = ndi.label(section_after, np.ones((3, 3), bool))
    bridges = []
    for code in range(1, n + 1):
        comp = labels == code
        for k, c in np.argwhere(comp):
            comp[k, c] = False
            _, parts = ndi.label(comp, np.ones((3, 3), bool))
            comp[k, c] = True
            if parts > 1:
                bridges.append(dict(index=[int(i), int(k), int(c)], crossline=float(xl[c]), f=float(fs[k]), section_component=code, parts_after_removal=parts, was_before=bool(m['before_body'][i, k, c]), raw_after_same_scale_weak=bool(rawweak[1][i, k, c]), after_score=float(calc['s1'][i, k, c]), above_strong=bool(calc['s1'][i, k, c] >= hi), component_3D=int(m['after_component_ids'][i, k, c])))
    c2ids = np.unique(m['after_component_ids'][i][section_after]).tolist()
    section_before = m['before_body'][i] & fw[:, None] & visible[None, :]
    pre_labels, pre_n = ndi.label(section_before, np.ones((3, 3), bool))
    c2_pre_ids = np.unique(m['before_component_ids'][i][section_before]).tolist()
    raw_remaining = section_after & rawweak[1][i]
    raw_labels, raw_n = ndi.label(raw_remaining, np.ones((3, 3), bool))
    raw_sizes = np.bincount(raw_labels.ravel())[1:].tolist()
    report = dict(input_sha256=hashes, selected_sections=str(SECTIONS), verification='Whole-volume masks, component IDs, half-precision saved scores and all sampled layers fused supports/weights reproduced exactly.', region_statistics=full_report, points=point_reports, C3_left_vertical_edges=edge_runs, C3_2D_patches=patches, C2_connectivity=dict(section_components_8_neighbour=n, retained_3D_component_ids=c2ids, before_section_components_8_neighbour=pre_n, before_section_component_sizes=np.bincount(pre_labels.ravel())[1:].tolist(), before_retained_3D_component_ids=c2_pre_ids, single_cell_articulations=bridges, displayed_section_candidate_voxels=int(section_after.sum()), within_after_mask_raw_same_scale_weak_components=raw_n, raw_remaining_component_sizes=raw_sizes, smoothed_pass_raw_below_same_scale_weak=int((section_after & ~rawweak[1][i]).sum()), interpretation='Section graph connectivity only; not depositional timing or geological unit identity. Raw-score pruning diagnostic uses frozen final-scale cutoff, not a separate extraction experiment.'), raw_score_diagnostic='Pre-smoothing score compared with the same per-layer numerical threshold corresponding to final normalization, fixed from before. Diagnostic only, no new extraction or isolated causal contribution.', limits='No independent internal-boundary or facies truth is used. Algorithmic consistency cannot establish removed errors, new channels, erosion, abandonment or coeval fill. Existing P at IL4780 is not used as a proxy for this IL4784 section.')
    (OUT / '完整核查记录.json').write_text(json.dumps(report, ensure_ascii=False, indent=2, default=scalar), encoding='utf-8')
    write_csv('各区实际样点.csv', point_rows)
    write_csv('各样点六类支持度.csv', support_rows)
    write_csv('各剖面变化区统计.csv', region_rows)
    write_csv('原始评分变化逐项核对.csv', [dict(region=p['region'], **p['raw_score_change_identity']) for p in point_reports])
    write_csv('C3直边界来源.csv', edge_runs)
    patchrows = []
    for p in patches:
        patchrows.append(dict(patch_2D_id=p['patch_2D_id'], section_voxels=p['voxels'], crossline_range=p['crossline_range'], f_range=p['f_range'], full_3D_component_ids=[x['id'] for x in p['full_3D_components']], full_3D_voxels=[x['voxels'] for x in p['full_3D_components']], contacts=p['adjacent_Inline_26_neighbour_contacts']))
    write_csv('C3二维斑块三维追踪.csv', patchrows)
    write_csv('C2单体素连接位置.csv', bridges)
    lines = ['# C1—C3局部变化机制核查及5.2节可用文字', '', '以下统计仅针对已绘制的三条Inline与各自原始C框、相对层位窗口的交集，且只统计实际减少或新增体素；不是整个C框的三维统计，也不是九宫格二维投影面积。全部来自同一冻结实验。原图、原始振幅和候选掩膜均未修改。', '', '## 逐处机制简表', '', '| 位置与变化 | 样点实际过程信息及融合权重 | 六类相对支持变化中的主要项 | 候选评分与判定 |', '|---|---|---|---|']
    for p in point_reports:
        v = p['process']
        r = p['region']
        terms = p['score_terms']
        maincode = 0 if r == 'C1' else 1 if r == 'C2' else 5
        j = maincode
        supporting = f"U{j + 1}：p={p['p'][j]:.3f}，q={p['q'][j]:.3f}，融合后={p['fused_support_used'][j]:.3f}；最大类别U{p['before_class']}→U{p['after_class']}"
        if r == 'C1':
            supporting += f"；U2由{p['p'][1]:.3f}降至{p['fused_support_used'][1]:.3f}"
        state = '纳入→未纳入' if r != 'C2' else '未纳入→纳入'
        reason = '降至弱阈值以下' if r != 'C2' else '超过弱阈值、低于强阈值；所在三维连通区有强种子并满足规模及跨层要求'
        lines.append(f"| {r}，{('新增' if r == 'C2' else '减少')} | 活动{v['channel_activity_prior']:.3f}，流动能量{v['flow_energy_prior']:.3f}，保存沉积支持{v['deposition_prior']:.3f}，侵蚀支持{v['erosion_prior']:.3f}，保存比例{v['preservation_ratio']:.3f}；λ={p['lambda_computed']:.3f} | {supporting} | {terms['s0']:.3f}→{terms['s1']:.3f}；{state}。{reason} |")
    lines += ['', '过程信息为支持函数实际使用的归一化指标；保存比例与保存沉积支持是不同变量。支持度未经地质概率校准。表中每行所有数值严格对应同一体素。弱阈值为' + f'{lo:.9f}，强阈值为{hi:.9f}。', '', '## 样点完整坐标及可复现选取规则', '', '| 区域 | Inline | Crossline | f | TWT/ms | 零基索引(Inline,f,XL) |', '|---|---:|---:|---:|---:|---|']
    for p in point_reports:
        lines.append(f"| {p['region']} | {p['inline']} | {p['crossline']:.8f} | {p['f']:.9f} | {p['twt_ms']:.8f} | {p['index_0based']} |")
    lines += ['', '在各自已选Inline、原始C框及f窗口中，优先选取实际跨越弱阈值的有效变化体素；按f—XL平面8邻接划分，取最大变化块内最接近网格索引质心的体素，相同距离按数组顺序确定。未按最大改类幅度选点。C2新样点来自Inline 4784，与原样点P所在Inline 4780区分。', '', '## 变化区整体统计', '', '| 区域/Inline | 变化体素 | 跨弱阈值体素 | 两组都过弱阈值但保留条件变化 | 变化区平均评分(前→后) | 最大类别改变体素 |', '|---|---:|---:|---:|---|---:|']
    for r in full_report:
        lines.append(f"| {r['region']}/{r['inline']} | {r['changed_voxels']} | {r['weak_crossing_voxels']} | {r['both_weak_but_retention_changes']} | {r['before_score']['mean']:.3f}→{r['after_score']['mean']:.3f} | {r['class_changes']} |")
    lines += ['', '区域均值先逐体素计算再汇总，仅说明区域分布；未将区域平均指标代入支持函数解释单个体素。逐项分位数和六类平均支持度均在完整核查记录.json中。', '', '## 可用于5.2节的正文', '', '在C1下部窗口的Inline 4640剖面中，原始C框内共有237个候选体素在融合后减少，其中193个由高于弱阈值降至阈值以下。其余44个虽然仍超过弱阈值，但分属仅含23、5和71体素的三个弱连通区，三者均无强种子且不足80体素，因而未被保留；其中5体素区也不满足至少4个层位要求。变化区平均评分由0.725降至0.562。所选样点仍以U2为最大支持类别，但过程支持在下部层位权重作用下更偏向U1，U2相对支持由0.553降至0.463，候选评分由0.728降至0.570。该结果解释了过程约束与提取规则怎样引起收缩，尚不能据此将减少部分判定为地震误识别。', '', '在C2中部窗口的Inline 4784剖面中，框内254个新增体素均由弱阈值以下升至阈值以上，变化区平均评分由0.453升至0.759，其中112个超过强阈值。候选提取沿用三维掩膜归一化高斯平滑，参数按Inline、相对层位和Crossline依次为(1.35,0.95,1.25)个网格单元，随后以26邻接进行强弱阈值筛选。以同一最终归一化尺度对应的数值门槛检查平滑前评分，209个新增体素已过门槛，45个未过门槛而在平滑后过线。该对照仅为定位邻域平滑影响的诊断，不是重新定义候选实验。连通筛选不填补低分体素，只保留符合强种子、至少80体素和至少4层要求的弱连通区。所选C2样点的高活动及轴部、中部位置共同影响U2过程支持，使U2相对支持由0.227升至0.378；较高能量与侵蚀支持另经直接过程评分参与候选增强，而非直接进入该点的U2支持函数。最终评分由0.330升至0.713；该点自身未超过强阈值，但所在1号三维连通区含强种子，因而保留。该候选范围是支持阈值与连通规则共同定义的范围集合，不能将剖面上的连接解释为同一期独立水道的连续充填。', '', 'C2显示范围内的融合前掩膜分成5个8邻接剖面斑块，但它们已同属融合前1号三维候选连通体；融合后剖面构成一个8邻接区，属于融合后1号三维候选连通体。前后编号均为按规模排序的独立编号，并非地质身份标识。不存在移除单个体素便分裂的连接点；从当前融合后剖面范围中排除平滑前未过同尺度门槛的52个体素后，其余313个体素仍为一个8邻接区。因此，当前核查不支持将主连接简单归因于某一单体素补连，亦不能凭该诊断证明连接具备地质同期性。此处52个体素统计覆盖整条显示范围，前述45个仅针对原始C框内的新增体素，两者统计对象不同。', '', '在C3上部窗口的Inline 3864剖面中，框内241个减少体素均降至弱阈值以下，变化区平均评分由0.735降至0.520。所选样点最大支持类别保持U6，U6支持由0.206升至0.230，但候选评分由0.673降至0.433；这说明候选范围变化不能由最大类别是否改变单独解释。该点低活动、较高保存比例及上部位置共同影响六类支持，直接过程项和候选类别加权也参与最终评分。', '', 'C3融合前剖面左侧XL约9338.888的长直边界连续跨越14个相对层位单元。该边界内侧为有效预测及配准位置，紧邻外侧的预测与配准掩膜均无效，原始SEG-Y在两侧均有振幅记录。故该直边界来自有效预测域的裁定，不能作为地质接触面；外侧保存的零值属于无效范围的填充值，不能解释为零候选支持。该竖直边界不由本次f窗口裁切或二值插值产生。', '', 'C3融合后剖面中共见5个二维斑块，体素数依次为16、1、50、4和18。其中16、1和4体素斑块属于同一个8号三维候选连通体，该体共523体素、Inline范围3828—3868；单体素和4体素斑块均与相邻Inline 3860上的同编号候选体直接26邻接。50体素斑块属于15号体(292体素)，18体素斑块属于9号体(488体素)。二维分散外观因此不代表多个独立水道，也不构成删除小斑块的依据。', '', '上述核查建立的是“过程与位置约束—相对支持变化—候选评分—筛选状态”的计算对应关系。现有原始时间域剖面可见多组反射带，但本次没有独立的内部边界解释或接触关系标签，尚不足以确认减少范围属于误识别、新增范围对应真实充填，或判定截切、上超等关系。因此正文宜使用“候选范围收缩、扩展及连接形态调整”，暂不使用“纠正误识别”“识别新生水道”或“恢复同一期连续充填”等表述。', '', '## 原始评分变化的可核对恒等式', '', '记S为地震属性组合，F0/F1为归一化的融合前后六类加权构型项，G为直接过程项。实际平滑前评分为R0=(0.47S+0.36F0)/0.83，R1=0.47S+0.36F1+0.17G。因此R1−R0=0.36(F1−F0)+0.17(G−R0)。下表是该阶段的数值恒等式，不是六类非线性过程函数的贡献率，也不是最终平滑评分的百分比分解。', '', '| 样点 | 0.36(F1−F0) | 0.17(G−R0) | 实际R1−R0 |', '|---|---:|---:|---:|']
    for p in point_reports:
        t = p['raw_score_change_identity']
        lines.append(f"| {p['region']} | {t['facies_change_term']:.6f} | {t['direct_process_reweighting_term']:.6f} | {t['observed_raw_change']:.6f} |")
    lines += ['', '## 验证与局限', '', '- 整个候选体的融合前后布尔掩膜、三维连通体编号和保存的半精度评分已逐元素复算一致；所涉及层位的六类融合支持和权重也与保存结果一致。', '- 三个样点在各自同一三维坐标提取，未借用前版P点、区域均值或二维投影数值。', '- 连通区定义是26邻接，允许角点邻接，属于计算连通；相对层位覆盖范围和三维编号不等于沉积期次。', '- 平滑前门槛诊断固定使用最终评分的同一尺度，仅用于说明邻域处理的影响，不用于宣称已独立验证的因果贡献。', '- 后续地震合理性核验宜由未查看候选轮廓的解释人员，在第一列原始剖面及相邻Inline/Crossline中先标记可追踪反射和不确定范围，再叠加候选轮廓比较；当前尚未完成这一步，不能写为已经完成的独立验证。', '']
    (OUT / '5.2节机制简表与正文建议.md').write_text('\n'.join(lines), encoding='utf-8')
    for key, path in s.FILES.items():
        assert s.sha(path) == hashes[key]
    print(json.dumps(dict(points=[{k: p[k] for k in ['region', 'inline', 'crossline', 'f', 'twt_ms', 'p', 'q', 'fused_support_used', 'before_class', 'after_class', 'score_terms', 'decisions']} for p in point_reports], regions=region_rows, edges=edge_runs, patches=patchrows, C2=report['C2_connectivity']), ensure_ascii=False, indent=2, default=scalar), flush=True)
