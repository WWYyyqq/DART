"""Read original SN/TT and AIOps telemetry in place. No output datasets."""
import csv
import gc
import json
import math
import pickle
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from .data import Incident, Session, Telemetry
from .runtime import canonical_dataset, module_at, reacr_modules


def root_candidates(root, nodes):
    if root in nodes:
        return (nodes.index(root),)
    result = tuple(i for i, name in enumerate(nodes) if name.startswith(root + '-'))
    if not result:
        raise ValueError('root label has no candidate: ' + root)
    return result


def source_stamp(path):
    path = Path(path)
    return {'path': str(path.resolve()), 'bytes': path.stat().st_size,
            'mtime_ns': path.stat().st_mtime_ns}


def load_sn_tt(config, name):
    reacr_root = reacr_modules(config)
    from tools import convert_eadro_dynamic as converter
    spec = converter.DATASET_SPECS[name]
    assignments = json.loads(Path(config['paths']['session_split']).read_text())['datasets'][name]['sessions']
    sessions, audits, seen = [], [], set()
    raw_root = Path(config['paths']['eadro_raw']) / (name + ' Dataset')
    for source in converter.discover_sessions(raw_root, name):
        if source.session_id not in assignments:
            raise ValueError('raw session absent from frozen split: ' + source.session_id)
        print(f'[{name}] raw {source.session_id}', flush=True)
        samples, cases, audit = converter.convert_session(source, spec, global_valid_trace_ids=seen)
        # Drop partial boundary buckets rather than making them full observations.
        samples = [r for r in samples if r[0] >= audit.start_time and
                   r[0] + spec.bucket_seconds <= audit.end_time]
        events = [Incident(f'{name}:{source.session_id}:{i}', source.session_id,
                           r['fault_start'], r['fault_end'],
                           root_candidates(r['cmdb_id'], list(spec.services))) for i, r in enumerate(cases)]
        sessions.append(Session(source.session_id, assignments[source.session_id],
                                [r[0] for r in samples], [r[1] for r in samples],
                                torch.stack([r[2] for r in samples]), events))
        audits.append(audit.__dict__)
        gc.collect()
    return Telemetry(name, list(spec.services), spec.bucket_seconds,
                     {'metric': list(range(29)), 'trace': list(range(29, 39)), 'log': list(range(39, 45))},
                     sessions, (28, 38, 44),
                     {'backend': 'raw', 'source_root': str(raw_root),
                      'feature_names': list(converter.FEATURE_NAMES),
                      'session_audits': audits, 'log_encoding': 'floating log1p severity counts; no integer tokens',
                      'time_base': 'epoch seconds; native converter offsets apply only to span/log timestamps',
                      'node_order_source': str(reacr_root / 'tools/convert_eadro_dynamic.py')}).validate()


def d1_annotation_audit(config):
    raw = Path(config['paths']['d1_raw'])
    processed = Path(config['paths']['d1_processed'])
    def read_rows(path):
        with path.open(newline='') as handle:
            return list(csv.DictReader(handle))
    raw_rows = read_rows(raw / 'groundtruth/groundtruth-all.csv')
    processed_rows = read_rows(processed / 'cases.csv')
    fields = ('timestamp', 'level', 'cmdb_id', 'failure_type')
    key = lambda row: tuple(str(row[f]) for f in fields)
    raw_keys, processed_keys = {key(r) for r in raw_rows}, {key(r) for r in processed_rows}
    if not processed_keys.issubset(raw_keys):
        raise ValueError('processed D1 annotations are not a subset of this AIOps source')
    return raw_rows, processed_keys, key, {
        'raw_count': len(raw_rows), 'processed_count': len(processed_rows),
        'matched_exactly': len(raw_keys & processed_keys),
        'raw_only_count': len(raw_keys - processed_keys),
        'raw_only_rows': [r for r in raw_rows if key(r) not in processed_keys],
        'processed_only_count': len(processed_keys - raw_keys),
        'duration_field_present': any('duration' in r or 'fault_end' in r for r in raw_rows),
        'raw_annotation_file': source_stamp(raw / 'groundtruth/groundtruth-all.csv'),
        'processed_annotation_file': source_stamp(processed / 'cases.csv')}


def d1_graph_cache(config):
    """Reuse the existing trace-derived graph cache after checking source identity.

    Native 130D observations are retained only for the explicit processed mode.
    The raw backend replaces them with newly read raw metric/log/trace features.
    """
    root = Path(config['paths']['d1_weighted'])
    meta = json.loads((root / 'metadata.json').read_text())
    if Path(meta['source_raw_dataset']).resolve() != Path(config['paths']['d1_raw']).resolve():
        raise ValueError('weighted graph cache belongs to a different raw dataset')
    if Path(meta['source_processed_dataset']).resolve() != Path(config['paths']['d1_processed']).resolve():
        raise ValueError('weighted graph cache belongs to a different native D1')
    for record in meta['trace_files']:
        if not Path(record['path']).is_file():
            raise FileNotFoundError(record['path'])
    with (root / 'graphs_info/node_hash.pkl').open('rb') as handle:
        node_hash = pickle.load(handle)
    nodes = [name for name, _ in sorted(node_hash.items(), key=lambda kv: kv[1])]
    samples = []
    for split in ('train', 'test'):
        with (root / 'samples' / (split + '_samples.pkl')).open('rb') as handle:
            samples.extend(pickle.load(handle))
    samples.sort(key=lambda r: r[0])
    if len({r[0] for r in samples}) != len(samples):
        raise ValueError('duplicate D1 snapshot timestamps')
    return nodes, samples, meta


def graph_trace_features(graph, bucket_seconds):
    """Trace counts/latencies/errors from observed call edges, excluding deployment.

    P95 is a call-count-weighted mean of edge P95s, not a node-global P95.
    Endpoint count is deliberately named as such rather than as raw span count.
    """
    n = graph.num_nodes()
    sums = np.zeros((n, 8), dtype=np.float64)
    source, target = [x.numpy() for x in graph.edges()]
    attr = graph.edata['edge_attr'].numpy()
    call = attr[:, 5] > .5
    source, target, attr = source[call], target[call], attr[call]
    count = graph.edata['weight'].numpy()[call]
    for col, values in [(0, count), (2, count * np.expm1(attr[:, 2])),
                        (4, count * np.expm1(attr[:, 3])), (6, count * attr[:, 4])]:
        np.add.at(sums[:, col], source, values)
        np.add.at(sums[:, col + 1], target, values)
    for col in (2, 4, 6):
        sums[:, col:col + 2] /= np.maximum(sums[:, :2], 1)
    result = np.zeros((n, 10), dtype=np.float32)
    result[:, :6] = np.log1p(sums[:, :6])
    result[:, 6:8] = sums[:, 6:8]
    result[:, 8] = np.log1p(sums[:, 0] + sums[:, 1])
    result[:, 9] = (sums[:, 0] + sums[:, 1] > 0)
    return result


def read_d1_raw_features(config, day, nodes, times, graphs):
    """Bounded CSV chunks, one day in RAM; no statistics from other splits."""
    tg_preprocess = Path(config['paths']['tgsphere_source']) / 'preprocess'
    # These files define the established 25 container + 14 infrastructure KPIs.
    import sys
    if str(tg_preprocess) not in sys.path:
        sys.path.insert(0, str(tg_preprocess))
    base = module_at('diagnosis_d1_base_definitions', tg_preprocess / 'convert_aiops_subset_streaming.py')
    extra = module_at('diagnosis_d1_extra_definitions', tg_preprocess / 'enrich_aiops_features.py')
    container = [(name, filename) for name, filename in base.METRIC_FILES]
    container += [(name, filename) for name, filename, _ in extra.EXTRA_CONTAINER_METRICS]
    node_metrics = list(extra.NODE_METRICS)
    metric_names = [n for n, _ in container] + [n for n, _ in node_metrics]
    width, count, n = len(metric_names), len(times), len(nodes)
    if width != 39:
        raise ValueError('D1 raw metric schema changed')
    index = {t: i for i, t in enumerate(times)}
    node_index = {name: i for i, name in enumerate(nodes)}
    sums, counts = np.zeros((count, n, width), dtype=np.float64), np.zeros((count, n, width), dtype=np.int32)
    root = Path(config['paths']['d1_raw']) / 'data' / day
    stamps = []
    def consume(frame, columns, node_mode=False):
        ts = (frame['timestamp'].to_numpy(dtype=np.int64) // 60) * 60
        ti = np.array([index.get(int(t), -1) for t in ts])
        if node_mode:
            names = frame['cmdb_id'].astype(str)
            mi = frame['kpi_name'].map(columns).fillna(-1).to_numpy(dtype=np.int64)
        else:
            names = frame['cmdb_id'].astype(str).str.split('.').str[-1]
            mi = np.full(len(frame), columns, dtype=np.int64)
        ni = names.map(node_index).fillna(-1).to_numpy(dtype=np.int64)
        value = pd.to_numeric(frame['value'], errors='coerce').to_numpy(dtype=np.float64)
        keep = (ti >= 0) & (ni >= 0) & (mi >= 0) & np.isfinite(value)
        coords = (ti[keep], ni[keep], mi[keep])
        np.add.at(sums, coords, value[keep])
        np.add.at(counts, coords, 1)
    for j, (_, filename) in enumerate(container):
        path = root / 'metric/container' / filename
        stamps.append(source_stamp(path))
        for frame in pd.read_csv(path, usecols=['timestamp', 'cmdb_id', 'value'], chunksize=100000):
            consume(frame, j)
    lookup = {raw: len(container) + j for j, (_, raw) in enumerate(node_metrics)}
    node_files = sorted((root / 'metric/node').glob('*.csv'))
    if not node_files:
        raise FileNotFoundError(root / 'metric/node')
    for path in node_files:
        stamps.append(source_stamp(path))
        for frame in pd.read_csv(path, usecols=['timestamp', 'cmdb_id', 'kpi_name', 'value'], chunksize=100000):
            consume(frame, lookup, node_mode=True)
    values = sums / np.maximum(counts, 1)
    # Preserve each raw KPI's semantics; do not guess that a field is a counter.
    values = np.sign(values) * np.log1p(np.abs(values))
    metric = np.concatenate([values.astype(np.float32), (counts.sum(axis=2) > 0)[..., None]], axis=2)
    log_counts = np.zeros((count, n, 5), dtype=np.float32)
    path = root / 'log/all/log_filebeat-testbed-log-service.csv'
    stamps.append(source_stamp(path))
    log_rows = 0
    for frame in pd.read_csv(path, usecols=['timestamp', 'cmdb_id', 'value'], chunksize=100000):
        log_rows += len(frame)
        ti = np.array([index.get(int(t // 60 * 60), -1) for t in frame['timestamp'].to_numpy(dtype=np.int64)])
        ni = frame['cmdb_id'].astype(str).str.split('.').str[-1].map(node_index).fillna(-1).to_numpy(dtype=np.int64)
        keep = (ti >= 0) & (ni >= 0)
        np.add.at(log_counts[:, :, 0], (ti[keep], ni[keep]), 1)
        text = frame['value'].fillna('').astype(str).str.lower()
        for j, pattern in enumerate(('error|fatal|critical', 'warn', 'info', 'debug'), start=1):
            mask = keep & text.str.contains(pattern, regex=True).to_numpy()
            np.add.at(log_counts[:, :, j], (ti[mask], ni[mask]), 1)
    logs = np.concatenate([np.log1p(log_counts), (log_counts[:, :, 0] > 0)[..., None]], axis=2)
    trace = np.stack([graph_trace_features(g, 60) for g in graphs])
    features = torch.from_numpy(np.concatenate([metric, trace, logs], axis=2).astype(np.float32))
    return features, {'feature_names': metric_names + ['metric_present'] +
                     ['log1p_out_calls', 'log1p_in_calls', 'log1p_out_mean_latency_ms', 'log1p_in_mean_latency_ms',
                      'log1p_out_weighted_edge_p95_ms', 'log1p_in_weighted_edge_p95_ms', 'out_error_rate', 'in_error_rate',
                      'log1p_call_endpoint_count', 'trace_present'] +
                     ['log1p_log_count', 'log1p_error_count', 'log1p_warn_count', 'log1p_info_count', 'log1p_debug_count', 'log_present'],
                     'raw_files': stamps, 'log_rows': log_rows,
                     'observed_metric_cells': int(np.count_nonzero(counts)),
                     'metric_transform': 'per-bucket observed mean then signed log1p; no inferred counter differencing'}


def load_d1(config, backend=None):
    reacr_modules(config)
    settings = config['datasets']['D1']
    backend = backend or settings['observation_backend']
    nodes, samples, graph_meta = d1_graph_cache(config)
    raw_rows, eligible_keys, row_key, annotation_audit = d1_annotation_audit(config)
    day_split = settings['day_split']
    # The five original day directories use Asia/Shanghai calendar dates.
    groups = {day: [] for day in day_split}
    from datetime import datetime, timezone, timedelta
    tz = timezone(timedelta(hours=8))
    for sample in samples:
        day = datetime.fromtimestamp(sample[0], tz).strftime('%Y-%m-%d')
        if day not in groups:
            raise ValueError('D1 observation day absent from split: ' + day)
        groups[day].append(sample)
    del samples
    sessions, audits = [], []
    for day, rows in sorted(groups.items()):
        if not rows:
            raise ValueError('empty D1 day ' + day)
        print(f'[D1] {backend} {day}', flush=True)
        times, graphs = [r[0] for r in rows], [r[1] for r in rows]
        if backend == 'raw':
            features, audit = read_d1_raw_features(config, day, nodes, times, graphs)
        elif backend == 'processed':
            features = torch.stack([torch.as_tensor(r[2], dtype=torch.float32) for r in rows])
            audit = {'backend': 'native processed observations; historical transformations retained'}
        else:
            raise ValueError('unknown D1 observation backend')
        events = []
        session_id = 'D1:' + day
        for row in raw_rows:
            start = int(row['timestamp'])
            if times[0] <= start < times[-1] + 60:
                events.append(Incident('D1:' + str(start) + ':' + row['cmdb_id'], session_id,
                                       start, start + settings['event_horizon_seconds'],
                                       root_candidates(row['cmdb_id'], nodes),
                                       eligible=row_key(row) in eligible_keys, duration_known=False))
        sessions.append(Session(session_id, day_split[day], times, graphs, features, events))
        audits.append({'day': day, **audit})
        # Discard cached 130D observations in raw mode, retaining shared graphs only.
        groups[day] = []
        del rows
        gc.collect()
    modalities = ({'metric': list(range(40)), 'trace': list(range(40, 50)), 'log': list(range(50, 56))}
                  if backend == 'raw' else
                  {'metric': list(range(53)) + list(range(73, 130)),
                   'trace': list(range(53, 62)), 'log': list(range(62, 73))})
    return Telemetry('D1', nodes, 60, modalities, sessions, (39, 49, 55) if backend == 'raw' else (),
                     {'backend': backend, 'annotation_audit': annotation_audit,
                      'day_audits': audits, 'graph_source': str(Path(config['paths']['d1_weighted'])),
                      'graph_source_policy': 'existing verified V3.1 raw-trace graph cache; not copied',
                      'graph_trace_rows_in_original_conversion': sum(r['rows'] for r in graph_meta['trace_files']),
                      'unknown_duration_policy': f"fixed {settings['event_horizon_seconds']}s evaluation horizon, not observed fault duration"}).validate()


def load_telemetry(config, name, d1_backend=None):
    name = canonical_dataset(name)
    return load_d1(config, d1_backend) if name == 'D1' else load_sn_tt(config, name)
