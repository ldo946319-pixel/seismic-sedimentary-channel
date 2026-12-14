"""Final two-seed training; no historical-model comparison or plotting."""
from pathlib import Path
import csv, json
import numpy as np
import torch
import run_native_patch_recovery as core
from channel_interpretation.corrected_training import audit_unique_splits
from channel_interpretation.segy import RegularSegyVolume
ROOT=Path(__file__).resolve().parents[1]

def main():
    cfg=core.read(ROOT/'configs/retrain_labeme3_u5_20261019.json')
    out=ROOT/cfg['output']; out.mkdir(parents=True,exist_ok=True)
    if (out/'frozen_selection.json').exists():
        raise RuntimeError('Selection is already frozen; use a new output directory for a new run.')
    with (ROOT/cfg['manifest']).open(encoding='utf-8-sig',newline='') as f: rows=list(csv.DictReader(f))
    audit=audit_unique_splits(rows,tuple(cfg['offsets']))
    assert {k:len(v) for k,v in audit['centers'].items()}=={'train':17,'validation':7,'test':1}
    torch.set_num_threads(cfg['torch_threads']);torch.use_deterministic_algorithms(True)
    clip=core.read(ROOT/'outputs/corrected_retraining_v1/calibration.json')['amplitude_clip']
    volume=RegularSegyVolume(cfg['segy'])
    samples=core.load_samples(volume,[r for r in rows if r['split']!='test'],cfg['offsets'],clip)
    train=[s for s in samples if s['split']=='train']; val=[s for s in samples if s['split']=='validation']
    counts=np.array([sum((s['target']==k).sum() for s in train) for k in range(6)])
    np.testing.assert_array_equal(counts,[1824,12904,4291,3397,11282,4474])
    weights=np.sqrt(counts.sum()/counts);weights/=weights.mean()
    core.write(out/'data_audit.json',dict(**audit,training_native_counts=counts.tolist(),class_weights=weights.tolist(),amplitude_clip=clip))
    runs=[core.train_run(cfg,cfg,v,seed,samples,out,weights) for v in cfg['variants'] for seed in cfg['seeds']]
    candidates=[dict(name=r['name'],members=[r['checkpoint']],validation=r['evaluations']['validation']) for r in runs]
    members=[r['checkpoint'] for r in runs]
    candidates.append(dict(name='BN_mixed_U5_added_equal_ensemble',members=members,validation=core.evaluate_probabilities(val,core.mean_predictions(members,val,cfg))))
    chosen=max(candidates,key=lambda x:(x['validation']['macro_f1_present_classes'],x['validation']['pixel_accuracy']))
    core.write(out/'frozen_selection.json',dict(selected=chosen,candidates=candidates,checkpoint_sha256={p:core.digest(p) for p in chosen['members']},historical_diagnostic_evaluated_at_freeze=False))
    diagnostic=core.load_samples(volume,[r for r in rows if r['split']=='test'],cfg['offsets'],clip)
    results={}
    for split,group in [('train',train),('validation',val),('historical_diagnosis',diagnostic)]:
        prob=core.mean_predictions(chosen['members'],group,cfg)
        results[split]=core.evaluate_probabilities(group,prob)
        core.save_predictions(out/'selected_predictions',group,prob)
    core.write(out/'final_evaluation.json',results)
if __name__=='__main__':main()
