"""Preprocessing CLI: raw data -> in-memory shared observations -> small manifest."""
import json
from collections import Counter
from pathlib import Path

import torch

from .data import Normalizer, WindowDataset
from .runtime import implementation_fingerprint


def guard_seconds(config, name):
    return config['datasets'][name].get('normal_guard_seconds', 0)


def prepare_summary(config, data):
    settings = config['datasets'][data.name]
    guard = guard_seconds(config, data.name)
    normalizer = Normalizer.fit(data, guard)
    windows = {}
    for split in ('train', 'validation', 'test'):
        windows[split] = {}
        for stage, steps in [('detection', settings['detection_steps']), ('localization', settings['localization_steps'])]:
            ds = WindowDataset(data, normalizer, steps, split, guard=guard)
            windows[split][stage] = {str(k): v for k, v in Counter(row[2] for row in ds.rows).items()}
        clean = WindowDataset(data, normalizer, settings['detection_steps'], split,
                              labels=(0,), guard=guard, clean_normal=True)
        windows[split]['clean_detection_normal'] = len(clean)
    feature_width = int(data.sessions[0].features.shape[-1])
    log_indices = data.modalities['log']
    log_nonzero = sum(int(torch.count_nonzero(s.features[..., log_indices])) for s in data.sessions)
    summary = {
        'schema_version': config['schema_version'], 'dataset': data.name,
        'implementation_fingerprint': implementation_fingerprint(config),
        'bucket_seconds': data.bucket_seconds,
        'detection_steps': settings['detection_steps'], 'localization_steps': settings['localization_steps'],
        'detection_label_rule': 'last completed bucket; past observations form the input window',
        'interval_semantics': '[bucket_start, bucket_end), available at bucket_end',
        'feature_width': feature_width, 'node_names': data.nodes, 'modalities': data.modalities,
        'raw_log_nonzero_elements': log_nonzero,
        'training_normalization_buckets': normalizer.training_buckets,
        'normalization_scope': 'clean training buckets only; all annotated/excluded event guards removed',
        'windows': windows,
        'sessions': [{'session_id': s.session_id, 'split': s.split, 'buckets': len(s.times),
                      'start': s.times[0], 'end': s.times[-1] + data.bucket_seconds,
                      'incident_count': len(s.incidents),
                      'eligible_incident_count': sum(e.eligible for e in s.incidents)} for s in data.sessions],
        'incident_manifest': [{'case_id': e.case_id, 'session_id': e.session_id,
                               'start': e.start, 'end': e.end, 'eligible': e.eligible,
                               'duration_known': e.duration_known,
                               'candidate_nodes': [data.nodes[i] for i in e.candidates]}
                              for s in data.sessions for e in s.incidents],
        'data_audit': data.audit,
        'storage_policy': 'datasets/graphs/features remain in RAM; only small manifests and normalizer parameters saved'}
    return summary, normalizer


def write_preparation(output, config, data):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    summary, normalizer = prepare_summary(config, data)
    (output / (data.name + '_manifest.json')).write_text(json.dumps(summary, indent=2, ensure_ascii=False) + '\n')
    torch.save(normalizer.state_dict(), output / (data.name + '_normalizer.pt'))
    return summary, normalizer
