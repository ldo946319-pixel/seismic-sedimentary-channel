"""Explicit computational stages for the final manuscript. No figure generation."""
from pathlib import Path
import argparse, importlib, json
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
def write(p,value):
    p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(value,ensure_ascii=False,indent=2),encoding='utf-8')
def main():
    simple={'train':'train_final','simulation':'extract_delft3d_channel_prior','registration':'register_delft3d_to_target_channel','process':'build_delft3d_temporal_process_prior','flow':'extract_g5_48bin_flow','stages':'analyze_g5_morphodynamic_stages','attributes':'extract_seismic_attributes_in_channel','local-audit':'audit_C1_C3_mechanisms_20261105'}
    parser=argparse.ArgumentParser();parser.add_argument('stage',choices=list(simple)+['infer','fusion','bodies','projection','ablation']);args=parser.parse_args()
    if args.stage in simple:return importlib.import_module(simple[args.stage]).main()
    if args.stage=='infer':
        import switch_paper_main_labeme3_20261020 as s
        s.PRODUCT.mkdir(parents=True,exist_ok=True)
        frozen=json.loads((s.TRAIN/'frozen_selection.json').read_text(encoding='utf-8'))
        members=[Path(p) for p in frozen['selected']['members']];hashes={str(p):s.sha(p) for p in members}
        assert hashes==frozen['checkpoint_sha256']
        s.predict(s.geometry(),members,hashes);return
    if args.stage=='fusion':
        import rebuild_corrected_fusion_and_figures as f
        def load(p):
            with np.load(p) as z:return {k:z[k] for k in z.files}
        folder=ROOT/'outputs/paper_main_labeme3_20261020/full_volume'
        pre=load(folder/'network_full_softmax_volume.npz')
        model,report=f.fuse_volume(pre,load(ROOT/'outputs/channel_process_prior_v1/delft3d_48layer_process_prior.npz'),load(ROOT/'outputs/channel_registration_v1/delft3d_registered_to_down2_channel.npz'),folder/'process_fused_volume.npz')
        write(folder/'fusion_report.json',report);write(folder/'volume_checks.json',f.verify_corrected_volumes(pre,model));return
    if args.stage=='bodies':
        import build_voxel_channel_bodies_20261103 as b
        b.OUT.mkdir(parents=True,exist_ok=True);_,_,report=b.compute();write(b.OUT/'计算与方法报告.json',report);return
    if args.stage=='projection':
        import plot_channel_window_plan_comparison_20261104 as p
        p.OUT.mkdir(parents=True,exist_ok=True)
        m,valid,bg,extraction,vr=p.audit_inputs();x,y,xe,ye,area,xy,coord=p.verify_coordinates(m)
        panels=p.project(m,valid,area)
        p.select_boxes(panels,m,x,y,xe,ye,area)
        arrays=dict(inlines=m['inlines'],crosslines=m['crosslines'],fractions=m['fractions'],x_km=x,y_km=y,x_edges_km=xe,y_edges_km=ye,cell_area_km2=area,actual_xy_m=xy,common_valid_3d=valid,lateral_mask=m['lateral_mask'])
        for i,panel in enumerate(panels):
            for key in ['before','after','common','removed','added','valid','classes','ids']:arrays[f'window{i}_{key}']=panel[key]
        np.savez_compressed(p.OUT/'二维投影掩膜与实际坐标.npz',**arrays)
        write(p.OUT/'核查记录.json',dict(input_sha256={k:p.sha(v) for k,v in p.INPUTS.items() if k!='seismic'},coordinates=coord,validity=vr,windows=[p['stats'] for p in panels]));return
    if args.stage=='ablation':
        import build_channel_body_ablation_20261111 as a
        a.OUT.mkdir(parents=True,exist_ok=True);a.calculate()
if __name__=='__main__':main()
