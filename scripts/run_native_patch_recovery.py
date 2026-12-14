from __future__ import annotations
import hashlib
import json
from pathlib import Path
import time
import numpy as np
import torch
from channel_interpretation.corrected_training import canonical_metrics, network_target
from channel_interpretation.losses import multiclass_dice_loss
from channel_interpretation.model import build_model
from channel_interpretation.native_patches import BalancedNativeSampler, predict_native
from channel_interpretation.mixed_native_sampler import MixedNativeSampler
from channel_interpretation.runtime import seed_everything

def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))

def write(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')

def digest(path):
    result = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            result.update(chunk)
    return result.hexdigest()

def load_samples(volume, rows, offsets, amplitude_clip):
    cache, samples = ({}, [])
    for row in rows:
        inline = int(row['inline'])
        with np.load(row['targets_path']) as archive:
            canonical = archive['native_' + row['recommended_supervision_variant']].copy()
            crosslines, times = (archive['crosslines'].copy(), archive['times_ms'].copy())
        images = []
        for offset in offsets:
            neighbor = inline + offset
            if neighbor not in cache:
                section = volume.read_inline(neighbor)
                np.testing.assert_allclose(section.crosslines, crosslines, atol=1e-06)
                np.testing.assert_allclose(section.times_ms, times, atol=1e-06)
                cache[neighbor] = np.clip(section.amplitudes.T / amplitude_clip, -1, 1).astype(np.float32)
            images.append(cache[neighbor])
        samples.append(dict(inline=inline, split=row['split'], image=np.stack(images), target=network_target(canonical), canonical=canonical, crosslines=crosslines, times_ms=times))
    return samples

def matrix_for(sample, probability):
    valid = sample['target'] != 255
    prediction = probability.argmax(0)
    return np.bincount(6 * sample['target'][valid] + prediction[valid], minlength=36).reshape(6, 6)

def infer(model, samples, config):
    matrices, probabilities, sections = ([], {}, [])
    for sample in samples:
        probability = predict_native(model, sample['image'], config['patch_width'], config['inference_stride'], config['batch_size'])
        matrix = matrix_for(sample, probability)
        matrices.append(matrix)
        probabilities[sample['inline']] = probability
        sections.append(dict(inline=sample['inline'], **canonical_metrics(matrix)))
    return (dict(**canonical_metrics(np.sum(matrices, axis=0)), sections=sections), probabilities)

def evaluate_probabilities(samples, probabilities):
    matrices = [matrix_for(sample, probabilities[sample['inline']]) for sample in samples]
    return dict(**canonical_metrics(np.sum(matrices, axis=0)), sections=[dict(inline=sample['inline'], **canonical_metrics(matrix)) for sample, matrix in zip(samples, matrices)])

def load_model(path):
    checkpoint = torch.load(path, map_location='cpu', weights_only=False)
    model = build_model(dict(model=checkpoint['model_config']))
    model.load_state_dict(checkpoint['model_state'])
    return model

def save_predictions(directory, samples, probabilities):
    directory.mkdir(exist_ok=True, parents=True)
    for sample in samples:
        probability = probabilities[sample['inline']]
        np.savez_compressed(directory / f"Inline_{sample['inline']}.npz", prediction=probability.argmax(0).astype(np.uint8) + 1, target=sample['canonical'], crosslines=sample['crosslines'], times_ms=sample['times_ms'], split=np.array(sample['split']), probabilities=probability.astype(np.float16))

def train_run(config, source, variant, seed, samples, output, weights):
    name = f"{variant['name']}_seed{seed}"
    directory = output / name
    directory.mkdir(exist_ok=True)
    if (directory / 'result.json').exists():
        return read(directory / 'result.json')
    if (directory / 'history.json').exists():
        raise RuntimeError(f'Unfinished run preserved at {directory}; not overwriting it')
    seed_everything(seed)
    training = [s for s in samples if s['split'] == 'train']
    validation = [s for s in samples if s['split'] == 'validation']
    sampler_type = variant.get('sampler', 'balanced')
    if sampler_type not in ('balanced', 'mixed'):
        raise ValueError('Unknown native sampler: ' + sampler_type)
    sampler_class = MixedNativeSampler if sampler_type == 'mixed' else BalancedNativeSampler
    sampler = sampler_class(training, config['patch_width'], seed)
    model_config = dict(source['model'], dropout=variant['dropout'])
    if 'normalization' in variant:
        model_config['normalization'] = variant['normalization']
    model = build_model(dict(model=model_config))
    for parameter in model.boundary_head.parameters():
        parameter.requires_grad_(False)
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=variant['learning_rate'], weight_decay=variant['weight_decay'])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=config['maximum_epochs'], eta_min=0.0001)
    class_weights = torch.tensor(weights, dtype=torch.float32)
    best, best_epoch, history, started = (-1.0, 0, [], time.perf_counter())
    for epoch in range(1, config['maximum_epochs'] + 1):
        model.train()
        classes = sampler.rng.permutation(np.tile(np.arange(6), config['patches_per_epoch'] // 6))
        losses, seen = ([], [])
        for first in range(0, len(classes), config['batch_size']):
            drawn = [sampler.draw(int(k), variant['augment']) for k in classes[first:first + config['batch_size']]]
            images = torch.from_numpy(np.stack([d[0] for d in drawn]))
            target = torch.from_numpy(np.stack([d[1] for d in drawn]))
            seen.extend((d[2] for d in drawn))
            optimizer.zero_grad(set_to_none=True)
            logits = model(images)['unit_logits']
            loss = torch.nn.functional.cross_entropy(logits, target, weight=class_weights, ignore_index=255)
            loss = loss + multiclass_dice_loss(logits, target)
            if not torch.isfinite(loss):
                raise RuntimeError('Nonfinite loss; source targets and prior results preserved')
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5)
            optimizer.step()
            losses.append(float(loss.detach()))
        scheduler.step()
        record = dict(epoch=epoch, train_loss=float(np.mean(losses)), elapsed_seconds=round(time.perf_counter() - started, 2), learning_rate=optimizer.param_groups[0]['lr'], training_centers_seen=sorted(set(seen)))
        if epoch == 1 or epoch % config['evaluation_interval'] == 0:
            validation_report, _ = infer(model, validation, config)
            train_report, _ = infer(model, training, config)
            score = validation_report['macro_f1_present_classes']
            record.update(validation_macro_f1=score, validation_accuracy=validation_report['pixel_accuracy'], validation_f1_per_class=validation_report['f1_per_class'], training_macro_f1=train_report['macro_f1_present_classes'])
            if score > best:
                best, best_epoch = (score, epoch)
                torch.save(dict(model_state=model.state_dict(), model_config=model_config, epoch=epoch, validation=validation_report, seed=seed, input_domain='native_signed_amplitude_2.5D', variant=variant, class_mapping='network 0..5 -> canonical 1..6; other targets ignored', selected_on='native validation present-class Macro-F1 only'), directory / 'best.pt')
            print(json.dumps(dict(run=name, **record, best_epoch=best_epoch)), flush=True)
        history.append(record)
        write(directory / 'history.json', history)
        write(output / 'status.json', dict(status='training', run=name, epoch=epoch, best_epoch=best_epoch))
        if epoch >= config['minimum_epochs'] and epoch - best_epoch >= config['early_stopping_patience_epochs']:
            break
    model = load_model(directory / 'best.pt')
    reports = {split: infer(model, [s for s in samples if s['split'] == split], config)[0] for split in ('train', 'validation')}
    result = dict(name=name, variant=variant['name'], seed=seed, best_epoch=best_epoch, checkpoint=str(directory / 'best.pt'), checkpoint_sha256=digest(directory / 'best.pt'), epochs_run=len(history), elapsed_seconds=time.perf_counter() - started, evaluations=reports, test_not_evaluated=True)
    if hasattr(sampler, 'draw_counts'):
        result['sampling_draw_counts'] = dict(sampler.draw_counts)
    write(directory / 'result.json', result)
    return result

def mean_predictions(members, samples, config):
    sums = {s['inline']: np.zeros((6, *s['target'].shape), np.float32) for s in samples}
    for member in members:
        _, probabilities = infer(load_model(member), samples, config)
        for inline, values in probabilities.items():
            sums[inline] += values / len(members)
    return sums
