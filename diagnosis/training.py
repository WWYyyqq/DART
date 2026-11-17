"""Train the two original method components on one frozen data protocol."""
import copy
import csv
import json
import math
import time
from pathlib import Path

import dgl
import numpy as np
import torch

from .data import WindowDataset, collate_windows
from .models import TGSphereDetector, build_localizer, localizer_loss
from .prepare import guard_seconds
from .runtime import implementation_fingerprint


def move(batch, device):
    return {**batch, 'graphs': [g.to(device) for g in batch['graphs']],
            'features': batch['features'].to(device), 'labels': batch['labels'].to(device),
            'root_labels': batch['root_labels'].to(device)}


def batches(dataset, size, indices=None):
    indices = list(range(len(dataset))) if indices is None else list(indices)
    for i in range(0, len(indices), size):
        yield collate_windows([dataset[j] for j in indices[i:i + size]])


def training_sets(config, data, norm):
    settings = config['datasets'][data.name]
    guard = guard_seconds(config, data.name)
    def windows(steps, split, labels, clean=False):
        return WindowDataset(data, norm, steps, split, labels=labels, guard=guard, clean_normal=clean)
    return {
        'normal': windows(settings['detection_steps'], 'train', (0,), True),
        'anomaly': windows(settings['detection_steps'], 'train', (1,)),
        'rca': windows(settings['localization_steps'], 'train', (1,)),
        'rca_normal': windows(settings['localization_steps'], 'train', (0,), True),
        'validation': windows(settings['detection_steps'], 'validation', (0, 1)),
        'rca_validation': windows(settings['localization_steps'], 'validation', (1,)),
    }


def initialize_center(model, normal, device, size=8):
    model.eval()
    embeddings = []
    with torch.no_grad():
        for batch in batches(normal, size):
            b = move(batch, device)
            embeddings.append(model(b['graphs'], b['features']).cpu())
    if not embeddings:
        raise ValueError('no clean normal training windows')
    center = torch.cat(embeddings).mean(dim=0).to(device)
    center = torch.where(center.abs() < .1, torch.where(center < 0, -.1, .1), center)
    model.native.set_center(center)


def binary_metrics(labels, scores, threshold):
    labels, scores = np.asarray(labels), np.asarray(scores)
    pred = scores >= threshold
    tp, fp, fn = int(((labels == 1) & pred).sum()), int(((labels == 0) & pred).sum()), int(((labels == 1) & ~pred).sum())
    return {'count': len(labels), 'positive': int((labels == 1).sum()), 'negative': int((labels == 0).sum()),
            'f1': 2 * tp / max(2 * tp + fp + fn, 1), 'tp': tp, 'fp': fp, 'fn': fn,
            'threshold': float(threshold)}


def score_detector(model, dataset, device, size=8):
    model.eval()
    scores, labels, metadata = [], [], []
    with torch.no_grad():
        for batch in batches(dataset, size):
            b = move(batch, device)
            scores.extend(model.score(b['graphs'], b['features']).cpu().tolist())
            labels.extend(batch['labels'].tolist())
            metadata.extend(batch['metadata'])
    if not np.isfinite(scores).all():
        raise ValueError('nonfinite detector scores')
    return labels, scores, metadata


def rca_validation(model, dataset, device, size=8):
    model.eval()
    hits, total = {k: 0 for k in (1, 3, 5)}, 0
    with torch.no_grad():
        for batch in batches(dataset, size):
            b = move(batch, device)
            output = model(b['graphs'], b['features'])
            order = output['rank_output']['final_score'].argsort(dim=1, descending=True)
            for k in hits:
                hits[k] += int(b['root_labels'].gather(1, order[:, :k]).sum(dim=1).gt(0).sum())
            total += len(order)
    return {'window_count': total, **{f'A@{k}': hits[k] / total if total else None for k in hits}}


def assert_gradients(module):
    gradients = [p.grad for p in module.parameters() if p.grad is not None]
    if not gradients or not all(torch.isfinite(g).all() for g in gradients):
        raise ValueError('missing or nonfinite model gradients')
    return float(sum(g.double().square().sum() for g in gradients).sqrt())


def finite_loss(loss, stage):
    if not torch.isfinite(loss).all():
        raise ValueError(f'nonfinite {stage} loss; optimizer update cancelled')


def save_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + '\n')


def smoke_modules(config, data, normalizer, device='cpu'):
    sets = training_sets(config, data, normalizer)
    if any(len(sets[k]) < 2 for k in ('normal', 'anomaly', 'rca', 'rca_normal')):
        raise ValueError('not enough clean training windows for both branches')
    detector = TGSphereDetector(config, data, device)
    # The smoke center and threshold use training normals only, never test rows.
    normal_batch = collate_windows([sets['normal'][i] for i in range(min(8, len(sets['normal'])))])
    detector.eval()
    with torch.no_grad():
        b = move(normal_batch, device)
        detector.native.set_center(detector(b['graphs'], b['features']).mean(dim=0).detach())
    mixed = move(collate_windows([sets['normal'][0], sets['normal'][1],
                                 sets['anomaly'][0], sets['anomaly'][1]]), device)
    detector.train()
    optimizer = torch.optim.Adam(detector.parameters(), lr=config['training']['learning_rate'])
    loss, details = detector.cabl_loss(mixed['graphs'], mixed['features'], mixed['labels'], config)
    optimizer.zero_grad()
    loss.backward()
    detector_grad = assert_gradients(detector)
    torch.nn.utils.clip_grad_norm_(detector.parameters(), 5)
    optimizer.step()
    model = build_localizer(config, data, device)
    model.train()
    cases = move(collate_windows([sets['rca'][0], sets['rca'][1]]), device)
    normals = move(collate_windows([sets['rca_normal'][0], sets['rca_normal'][1]]), device)
    output, normal_output = model(cases['graphs'], cases['features']), model(normals['graphs'], normals['features'])
    loss_rca, details_rca = localizer_loss(config, output, cases['root_labels'], normal_output)
    optimizer_rca = torch.optim.Adam(model.parameters(), lr=config['training']['learning_rate'])
    optimizer_rca.zero_grad()
    loss_rca.backward()
    rca_grad = assert_gradients(model)
    torch.nn.utils.clip_grad_norm_(model.parameters(), 5)
    optimizer_rca.step()
    # Rank one actual detection-triggered historical window; routing code has no
    # access to incident labels. Probe threshold deliberately routes all scores.
    from fusion_pipeline import Bucket, Decision, route_alarms
    detector.eval()
    stream_buckets = [Bucket(s.session_id, t, t + data.bucket_seconds, (s.graphs[i], normalizer.transform(s.features[i])))
                      for s in data.sessions if s.split == 'train' for i, t in enumerate(s.times)]
    model.eval()
    shared = WindowDataset(data, normalizer, config['datasets'][data.name]['detection_steps'], 'train', labels=None)
    long_steps = config['datasets'][data.name]['localization_steps']
    from fusion_pipeline import causal_history
    chosen = next(shared[i] for i in range(len(shared)) if causal_history(
        stream_buckets, shared[i]['session_id'], shared[i]['end'], long_steps, data.bucket_seconds))
    b = move(collate_windows([chosen]), device)
    with torch.no_grad():
        score = float(detector.score(b['graphs'], b['features'])[0])
    d = Decision(chosen['sample_id'], chosen['session_id'], chosen['start'], chosen['end'], chosen['end'], score)
    def rank(history):
        graphs = [dgl.batch([h.payload[0]]).to(device) for h in history]
        x = torch.stack([h.payload[1] for h in history]).unsqueeze(0).to(device)
        with torch.no_grad():
            scores = model(graphs, x)['rank_output']['final_score'][0]
        return [data.nodes[i] for i in scores.argsort(descending=True).tolist()]
    routed = route_alarms([d], stream_buckets, score - 1, rank, long_steps, data.bucket_seconds)
    if len(routed) != 1 or routed[0].status != 'ok' or max(routed[0].bucket_ends) > d.available_at:
        raise ValueError('alarm routing violated history contract')
    return {'purpose': 'one optimizer step per module plus actual shared-view routing; not performance',
            'dataset': data.name, 'feature_width': data.sessions[0].features.shape[-1],
            'detector_cabl': details, 'detector_gradient_norm': detector_grad,
            'localizer_loss': details_rca, 'localizer_gradient_norm': rca_grad,
            'node_anomaly_shape': list(output['anomaly_output']['anomaly_score'].shape),
            'rank_shape': list(output['rank_output']['final_score'].shape),
            'alarm_at': d.available_at, 'history_ends': routed[0].bucket_ends,
            'history_completed_before_alarm': True,
            'training_only': True, 'probe_threshold_is_not_a_calibrated_operational_threshold': True}


def train_two_stages(config, data, norm, output, device='cpu'):
    """Full training entry. Select checkpoints by validation; test only afterward."""
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    model_info = config.get('model', {'name': 'DART'})
    status = {'model': model_info, 'dataset': data.name, 'status': 'running',
              'epochs_per_stage': config['training']['epochs'], 'device': str(device),
              'threshold_source': 'training clean normals only',
              'implementation_fingerprint': implementation_fingerprint(config)}
    save_json(output / 'run_status.json', status)
    sets = training_sets(config, data, norm)
    if any(len(v) == 0 for v in sets.values()):
        raise ValueError('each training/validation pool must contain usable windows')
    cfg = config['training']
    print(f"[{data.name}] {model_info['name']} training pools: "
          + ', '.join(f'{k}={len(v)}' for k, v in sets.items()), flush=True)
    rng = np.random.default_rng(cfg['seed'])
    selected = rng.choice(len(sets['anomaly']), size=min(len(sets['anomaly']),
                          max(1, math.ceil(len(sets['normal']) * cfg['anomaly_fraction']))), replace=False)
    selection_manifest = {'seed': cfg['seed'], 'source_split': 'train',
                          'anomaly_sample_ids': [sets['anomaly'][int(i)]['sample_id'] for i in selected]}
    (output / 'cabl_selection.json').write_text(json.dumps(selection_manifest, indent=2) + '\n')
    detector = TGSphereDetector(config, data, device)
    initialize_center(detector, sets['normal'], device)
    opt = torch.optim.Adam(detector.parameters(), lr=cfg['learning_rate'])
    history, best_f1, best_detector = [], -1, None
    half_batch = max(1, cfg['batch_size'] // 2)
    for epoch in range(cfg['epochs']):
        detector.train()
        order = rng.permutation(len(sets['normal']))
        losses = []
        for i in range(0, len(order), half_batch):
            indices = order[i:i + half_batch]
            rows = [sets['normal'][int(j)] for j in indices]
            rows += [sets['anomaly'][int(rng.choice(selected))] for _ in indices]
            b = move(collate_windows(rows), device)
            loss, _ = detector.cabl_loss(b['graphs'], b['features'], b['labels'], config)
            finite_loss(loss, 'detector')
            opt.zero_grad(); loss.backward(); assert_gradients(detector)
            torch.nn.utils.clip_grad_norm_(detector.parameters(), 5); opt.step()
            losses.append(float(loss.detach()))
        _, scores, _ = score_detector(detector, sets['normal'], device)
        threshold = float(np.percentile(scores, cfg['threshold_percentile']))
        labels, scores, _ = score_detector(detector, sets['validation'], device)
        validation = binary_metrics(labels, scores, threshold)
        history.append({'epoch': epoch, 'loss': float(np.mean(losses)), 'validation': validation})
        print(f'[{data.name}] detector epoch {epoch + 1}/{cfg["epochs"]} '
              f'loss={np.mean(losses):.6g} val_f1={validation["f1"]:.4f} threshold={threshold:.6g}', flush=True)
        save_json(output / 'training_history.json', {'detection': history, 'localization': []})
        if validation['f1'] > best_f1:
            best_f1, best_detector = validation['f1'], copy.deepcopy(detector.state_dict())
    detector.load_state_dict(best_detector)
    _, scores, _ = score_detector(detector, sets['normal'], device)
    threshold = float(np.percentile(scores, cfg['threshold_percentile']))
    detector.native.set_threshold(threshold)
    selected_detector_epoch = max(history, key=lambda r: r['validation']['f1'])['epoch']
    localizer = build_localizer(config, data, device)
    opt_rca = torch.optim.Adam(localizer.parameters(), lr=cfg['learning_rate'])
    rca_history, best_a1, best_localizer = [], -1, None
    for epoch in range(cfg['epochs']):
        localizer.train()
        losses = []
        for batch in batches(sets['rca'], cfg['batch_size'], rng.permutation(len(sets['rca']))):
            normal_rows = [sets['rca_normal'][int(rng.integers(len(sets['rca_normal'])))] for _ in batch['labels']]
            b, n = move(batch, device), move(collate_windows(normal_rows), device)
            result, n_result = localizer(b['graphs'], b['features']), localizer(n['graphs'], n['features'])
            loss, _ = localizer_loss(config, result, b['root_labels'], n_result)
            finite_loss(loss, 'localizer')
            opt_rca.zero_grad(); loss.backward(); assert_gradients(localizer)
            torch.nn.utils.clip_grad_norm_(localizer.parameters(), 5); opt_rca.step()
            losses.append(float(loss.detach()))
        validation = rca_validation(localizer, sets['rca_validation'], device)
        rca_history.append({'epoch': epoch, 'loss': float(np.mean(losses)), 'validation': validation})
        print(f'[{data.name}] localizer epoch {epoch + 1}/{cfg["epochs"]} '
              f'loss={np.mean(losses):.6g} val_A@1={validation["A@1"]:.4f}', flush=True)
        save_json(output / 'training_history.json', {'detection': history, 'localization': rca_history})
        if validation['A@1'] > best_a1:
            best_a1, best_localizer = validation['A@1'], copy.deepcopy(localizer.state_dict())
    localizer.load_state_dict(best_localizer)
    checkpoint = {'model': model_info, 'dataset': data.name, 'config': config, 'nodes': data.nodes, 'modalities': data.modalities,
                  'implementation_fingerprint': implementation_fingerprint(config), 'normalizer': norm.state_dict(),
                  'detector': detector.state_dict(), 'localizer': localizer.state_dict(), 'threshold': threshold}
    torch.save(checkpoint, output / 'two_stage.pt')
    # The test run uses reloaded weights and normalization rather than relying
    # on training-process objects that would disappear at program exit.
    detector, localizer, norm, threshold = load_checkpoint(output / 'two_stage.pt', data, device)
    print(f'[{data.name}] checkpoint reloaded; scoring held-out data and replaying calibrated alarms', flush=True)
    settings, guard = config['datasets'][data.name], guard_seconds(config, data.name)
    test = WindowDataset(data, norm, settings['detection_steps'], 'test', guard=guard)
    y, scores, _ = score_detector(detector, test, device)
    test_rca = WindowDataset(data, norm, settings['localization_steps'], 'test', labels=(1,), guard=guard)
    evaluation = {'model': model_info, 'dataset': data.name,
                  'selected_detector_epoch': selected_detector_epoch,
                  'selected_localizer_epoch': max(rca_history, key=lambda r: r['validation']['A@1'])['epoch'],
                  'checkpoint_reload_verified': True,
                  'detection': binary_metrics(y, scores, threshold),
                  'localization_on_labeled_windows': rca_validation(localizer, test_rca, device),
                  'e2e': replay_evaluate(config, data, norm, detector, localizer, threshold, device, output)}
    (output / 'training_history.json').write_text(json.dumps({'detection': history, 'localization': rca_history}, indent=2) + '\n')
    (output / 'test_evaluation.json').write_text(json.dumps(evaluation, indent=2) + '\n')
    status.update(status='complete', elapsed_seconds=time.perf_counter() - started,
                  checkpoint_reload_verified=True, calibrated_replay_complete=True)
    save_json(output / 'run_status.json', status)
    print(f'[{data.name}] COMPLETE: detection_F1={evaluation["detection"]["f1"]:.4f} '
          f'E2E@1={evaluation["e2e"]["e2e_success"]["1"]} '
          f'alarms={evaluation["e2e"]["emitted_alarm_count"]}', flush=True)
    return evaluation


def load_checkpoint(path, data, device='cpu'):
    from .data import Normalizer
    checkpoint = torch.load(path, map_location='cpu')
    config = checkpoint['config']
    if checkpoint['dataset'] != data.name or checkpoint['nodes'] != data.nodes or checkpoint['modalities'] != data.modalities:
        raise ValueError('checkpoint dataset/node/modality mismatch')
    if checkpoint['implementation_fingerprint'] != implementation_fingerprint(config):
        raise ValueError('checkpoint implementation/config fingerprint differs from current source')
    detector, localizer = TGSphereDetector(config, data, device), build_localizer(config, data, device)
    detector.load_state_dict(checkpoint['detector'])
    localizer.load_state_dict(checkpoint['localizer'])
    normalizer = Normalizer(**checkpoint['normalizer'])
    detector.eval(); localizer.eval()
    return detector, localizer, normalizer, checkpoint['threshold']


def replay_evaluate(config, data, norm, detector, localizer, threshold, device, output_dir=None):
    from fusion_pipeline import Bucket, Decision, route_alarms
    settings = config['datasets'][data.name]
    # Runtime schedule includes ambiguous/unlabelled windows; ground truth is
    # consulted only after all scores and rankings have been generated.
    stream = WindowDataset(data, norm, settings['detection_steps'], 'test', labels=None)
    _, scores, rows = score_detector(detector, stream, device)
    decisions = [Decision(r['sample_id'], r['session_id'], r['start'], r['end'], r['end'], float(s))
                 for r, s in zip(rows, scores)]
    buckets = [Bucket(s.session_id, t, t + data.bucket_seconds, (g, norm.transform(x)))
               for s in data.sessions if s.split == 'test' for t, g, x in zip(s.times, s.graphs, s.features)]
    localizer.eval()
    compute = []
    def rank(history):
        begin = time.perf_counter()
        with torch.no_grad():
            result = localizer([dgl.batch([b.payload[0]]).to(device) for b in history],
                               torch.stack([b.payload[1] for b in history]).unsqueeze(0).to(device))
        node_scores = result['rank_output']['final_score'][0]
        if not torch.isfinite(node_scores).all():
            raise ValueError('nonfinite calibrated replay localization scores')
        order = node_scores.argsort(descending=True).tolist()
        if str(device).startswith('cuda'):
            torch.cuda.synchronize()
        compute.append(time.perf_counter() - begin)
        return [data.nodes[i] for i in order]
    routed = route_alarms(decisions, buckets, threshold, rank,
                           settings['localization_steps'], data.bucket_seconds)
    events = [e for s in data.sessions if s.split == 'test' for e in s.incidents if e.eligible]
    excluded = [e for s in data.sessions if s.split == 'test' for e in s.incidents if not e.eligible]
    hits, detected, delay = {k: 0 for k in (1, 3, 5)}, 0, []
    case_records = []
    for event in events:
        alarms = [r for r in routed if r.session_id == event.session_id and event.start <= r.alarm_at < event.end]
        case = {'case_id': event.case_id, 'session_id': event.session_id,
                'event_start': event.start, 'event_end': event.end, 'duration_known': event.duration_known,
                'label_candidates': [data.nodes[i] for i in event.candidates],
                'detected': bool(alarms), 'diagnosis_status': 'missed',
                'first_alarm_sample_id': None, 'first_alarm_at': None,
                'first_alarm_delay_seconds': None, 'top5': [], 'hits': {str(k): False for k in hits}}
        case_records.append(case)
        if not alarms:
            continue
        first = min(alarms, key=lambda a: (a.alarm_at, a.sample_id))
        detected += 1
        delay.append(first.alarm_at - event.start)
        case.update(diagnosis_status=first.status, first_alarm_sample_id=first.sample_id,
                    first_alarm_at=first.alarm_at, first_alarm_delay_seconds=first.alarm_at - event.start,
                    top5=list(first.ranking[:5]))
        if first.status == 'ok':
            truth = {data.nodes[i] for i in event.candidates}
            for k in hits:
                hit = bool(truth.intersection(first.ranking[:k]))
                hits[k] += hit
                case['hits'][str(k)] = hit
    outside = sum(not any(e.session_id == a.session_id and e.start <= a.alarm_at < e.end
                          for e in events + excluded) for a in routed)
    successful = [r for r in routed if r.status == 'ok']
    if output_dir is not None:
        output_dir = Path(output_dir)
        with (output_dir / 'detection_stream.csv').open('w', newline='') as handle:
            writer = csv.DictWriter(handle, fieldnames=['sample_id', 'session_id', 'start', 'end', 'score', 'threshold', 'alarm'])
            writer.writeheader()
            for row, score in zip(rows, scores):
                writer.writerow({**row, 'score': float(score), 'threshold': threshold, 'alarm': score >= threshold})
        with (output_dir / 'alarm_diagnoses.jsonl').open('w') as handle:
            for alarm in routed:
                handle.write(json.dumps({'sample_id': alarm.sample_id, 'session_id': alarm.session_id,
                                         'alarm_at': alarm.alarm_at, 'diagnosis_at': alarm.diagnosis_at,
                                         'status': alarm.status, 'history_ends': alarm.bucket_ends,
                                         'top5': alarm.ranking[:5]}, allow_nan=False) + '\n')
        with (output_dir / 'case_results.jsonl').open('w') as handle:
            for case in case_records:
                handle.write(json.dumps(case, allow_nan=False) + '\n')
    return {'eligible_fault_count': len(events), 'detected_fault_count': detected,
            'e2e_success': {str(k): hits[k] / len(events) if events else None for k in hits},
            'detection_recall': detected / len(events) if events else None,
            'first_alarm_delay_mean_seconds': float(np.mean(delay)) if delay else None,
            'localizer_compute_seconds_mean': float(np.mean(compute)) if compute else None,
            'emitted_alarm_count': len(routed), 'alarms_outside_all_annotated_event_horizons': outside,
            'successful_localization_call_count': len(successful),
            'history_completed_before_diagnosis': all(max(a.bucket_ends) <= a.diagnosis_at for a in successful),
            'operational_threshold_source': '99th percentile of clean training scores' if config['training']['threshold_percentile'] == 99 else 'configured training-normal percentile',
            'matching_rule': 'first alarm per eligible case; an alarm may serve overlapping active cases',
            'latency_scope': 'event-time detection delay and separate localizer compute time; no ingestion measurement',
            'history_failure_count': sum(r.status != 'ok' for r in routed)}
