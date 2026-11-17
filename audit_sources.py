"""Read existing artifacts in place; write only a small JSON audit."""
import argparse
import csv
import gc
import hashlib
import importlib.util
import json
import pickle
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def session_for(start, end, sessions, bucket):
    hits = [s['session_id'] for s in sessions
            if (s['start_time'] // bucket) * bucket <= start
            and end <= ((s['end_time'] - 1) // bucket + 1) * bucket]
    return hits[0] if len(hits) == 1 else None


def audit_dataset(name, tg_root, chunk_root, reacr_root):
    tg_meta = json.loads((chunk_root / name / 'metadata.json').read_text())
    re_meta = json.loads((reacr_root / 'data' / name / 'metadata.json').read_text())
    sessions, bucket = re_meta['session_audit'], re_meta['bucket_seconds']
    info_module = load_module('tg_preprocess_util', tg_root / 'preprocess/util.py')
    info = info_module.Info('SocialNetwork' if name == 'SN' else 'TrainTicket')
    pools = {}
    log_stats = Counter()
    shapes = {}
    lengths = Counter()
    for split in ('train', 'test'):
        path = chunk_root / name / ('chunk_' + split + '.pkl')
        with path.open('rb') as handle:
            chunks = pickle.load(handle)
        rows = {}
        for key, chunk in chunks.items():
            rows[key] = {k: chunk[k] for k in ('window_start', 'window_end', 'culprit')}
            lengths[chunk['window_end'] - chunk['window_start'] + 1] += 1
            for logs in chunk.get('temporal_logs', [chunk['logs']]):
                log_stats['total_elements'] += logs.size
                log_stats['nonzero_float'] += int(np.count_nonzero(logs))
                log_stats['nonzero_int64'] += int(np.count_nonzero(logs.astype(np.int64)))
            if not shapes:
                shapes = {k: list(np.shape(v)) for k, v in chunk.items()
                          if k in ('logs', 'metrics', 'traces', 'temporal_logs',
                                   'temporal_metrics', 'temporal_traces', 'dependency_graphs')}
        pools[split] = rows
        del chunks
        gc.collect()
    rows = {**pools['train'], **pools['test']}
    offset_matches = {}
    for offset in (0, -28800, 28800):
        offset_matches[str(offset)] = sum(
            session_for(r['window_start'] + offset, r['window_end'] + 1 + offset,
                        sessions, bucket) is not None for r in rows.values())
    best_offset = max(map(int, offset_matches), key=lambda x: offset_matches[str(x)])
    strict = load_module('tg_strict_protocol', tg_root / 'strict_protocol.py')
    manifest = strict.build_split_manifest(pools['train'], pools['test'], name)
    sessions_by_split = defaultdict(set)
    for row in manifest['records']:
        session = session_for(row['window_start'] + best_offset,
                              row['window_end'] + 1 + best_offset, sessions, bucket)
        if session:
            sessions_by_split[session].add(row['split'])
    fault_sessions = [s['session_id'] for s in sorted(sessions, key=lambda s: s['start_time']) if s['is_fault']]
    train_end = max(int(len(fault_sessions) * .3), 1)
    test_start = max(int(len(fault_sessions) * .5), train_end + 1)
    test_start = min(test_start, len(fault_sessions) - 1)
    reacr_group_split = {s: ('train' if i < train_end else 'validation' if i < test_start else 'test')
                         for i, s in enumerate(fault_sessions)}
    split_disagreement = {s: {'tg': sorted(sessions_by_split[s]), 'reacr': split}
                          for s, split in reacr_group_split.items()
                          if sessions_by_split[s] != {split}}
    sample_summary = {}
    all_samples = []
    for split in ('train', 'test'):
        with (reacr_root / 'data' / name / 'samples' / (split + '_samples.pkl')).open('rb') as handle:
            samples = pickle.load(handle)
        all_samples.extend(samples)
        sample_summary[split] = {
            'count': len(samples), 'feature_shape': list(samples[0][2].shape),
            'edge_keys': sorted(samples[0][1].edata.keys()),
        }
    warmup = Counter()
    steps = 12 if name == 'SN' else 10
    for row in rows.values():
        cutoff = row['window_end'] + 1 + best_offset
        session = session_for(row['window_start'] + best_offset, cutoff, sessions, bucket)
        times = sorted(t for t, _, _ in all_samples
                       if session_for(t, t + bucket, sessions, bucket) == session
                       and session is not None and t + bucket <= cutoff)[-steps:]
        complete = (len(times) == steps and
                    all(b - a == bucket for a, b in zip(times, times[1:])))
        warmup['complete_history' if complete else 'insufficient_history'] += 1
    files = ('model_temporal_svdd_3.py', 'main_temporal_svdd_3.py',
             'temporal_dataset_3.py', 'strict_protocol.py')
    result = {
        'tgsphere_chunk_counts': {k: len(v) for k, v in pools.items()},
        'tgsphere_shapes': shapes, 'tgsphere_window_seconds': dict(lengths),
        'tgsphere_metadata_log_feature_type': tg_meta.get('log_feature_type', 'event_ids (default)'),
        'tgsphere_log_integer_cast_audit': dict(log_stats),
        'reacr_samples': sample_summary,
        'reacr_bucket_seconds': bucket, 'reacr_window_steps': steps,
        'node_order_equal': info.service_names == re_meta['service_names'],
        'time_offset_match_counts': offset_matches,
        'best_tg_to_reacr_offset_seconds': best_offset,
        'sessions_spanning_tg_strict_splits': {k: sorted(v) for k, v in sessions_by_split.items() if len(v) > 1},
        'tg_strict_sessions': {k: sorted(v) for k, v in sessions_by_split.items()},
        'reacr_default_fault_session_split': reacr_group_split,
        'fault_sessions_with_disagreeing_default_splits': split_disagreement,
        'normalization_uses_all_original_normal_sessions': True,
        'causal_history_availability_at_tg_window_close': dict(warmup),
        'local_tgsphere_sha256': {f: hashlib.sha256((tg_root / f).read_bytes()).hexdigest() for f in files},
    }
    return result


def audit_d1_metadata(tg_root, reacr_root):
    """Metadata-level D1 compatibility only; no D1 model replay is claimed."""
    re_path = reacr_root / 'data/D1_weighted'
    re_meta = json.loads((re_path / 'metadata.json').read_text())
    with (re_path / 'graphs_info/node_hash.pkl').open('rb') as handle:
        node_hash = pickle.load(handle)
    with (re_path / 'cases.csv').open() as handle:
        cases = list(csv.DictReader(handle))
    re_nodes = [name for name, idx in sorted(node_hash.items(), key=lambda pair: pair[1])]
    result = {'verification_level': 'metadata, selection manifests and node mapping only',
              'reacr': {'node_count': re_meta['node_count'], 'feature_dim': re_meta['feature_dim'],
                        'bucket_seconds': re_meta['bucket_seconds'], 'case_count': len(cases)},
              'tgsphere_views': {}}
    for view in ('AIOps_D1_formal', 'AIOps_D1_formal_enriched_v2'):
        path = tg_root / 'data_subsets' / view
        meta = json.loads((path / 'metadata.json').read_text())
        selection = json.loads((path / 'selection_manifest.json').read_text())
        fault_rows = [r for r in selection if r['case_id'] is not None]
        offsets = Counter(r['case_timestamp'] - int(cases[r['case_id']]['timestamp']) for r in fault_rows)
        result['tgsphere_views'][view] = {
            'node_num': meta['node_num'], 'metric_num': meta['metric_num'],
            'event_num': meta['event_num'], 'time_steps': meta['time_steps'],
            'window_duration_seconds': dict(Counter(r['end'] - r['start'] for r in selection)),
            'case_window_start_minus_fault_timestamp': dict(Counter(r['start'] - r['case_timestamp'] for r in fault_rows)),
            'case_timestamp_offset_vs_reacr_seconds': dict(offsets),
            'node_order_equal': meta.get('node_names') == re_nodes,
            'fault_case_count': len(fault_rows),
            'requires_label_free_sliding_detection_for_e2e': True,
        }
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--tgsphere-root', type=Path, default=Path('/home/wyq111/shiyan/Eadro/TGSphere-main_TCS_v1'))
    parser.add_argument('--chunk-root', type=Path, default=Path('/home/wyq111/shiyan/Eadro/codes/chunks'))
    parser.add_argument('--reacr-root', type=Path, default=Path('/home/wyq111/shiyan/DeepHunt/REACR-RCA'))
    parser.add_argument('--output', type=Path, default=Path('results/source_audit.json'))
    args = parser.parse_args()
    result = {'scope': 'read-only data audit; no dataset copies or regenerated datasets',
              'datasets': {name: audit_dataset(name, args.tgsphere_root, args.chunk_root, args.reacr_root)
                           for name in ('SN', 'TT')}}
    result['datasets']['D1_weighted'] = audit_d1_metadata(args.tgsphere_root, args.reacr_root)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, ensure_ascii=False) + '\n')
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()
