"""Verify D1 lineage and representative raw Trace buckets without data copies."""
import gc
import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from .raw_sources import d1_annotation_audit, d1_graph_cache, source_stamp
from .runtime import ROOT, read_config, reacr_modules


def verify(config):
    reacr_modules(config)
    from tools.convert_d1_weighted_dynamic import aggregate_trace_csv
    _, _, _, annotations = d1_annotation_audit(config)
    nodes, samples, meta = d1_graph_cache(config)
    samples_by_time = {int(r[0]): r for r in samples}
    prefix_checks = []
    node_hash = {name: i for i, name in enumerate(nodes)}
    for record in meta['trace_files']:
        path = Path(record['path'])
        prefix = pd.read_csv(path, usecols=['timestamp'], nrows=100000)
        first_time = int(prefix['timestamp'].iloc[0]) // 1000 // 60 * 60
        last_time = int(prefix['timestamp'].iloc[-1]) // 1000
        if last_time < first_time + 360:
            raise ValueError('prefix is too short to verify a fully observed first bucket')
        rebuilt, audit = aggregate_trace_csv(path, node_hash, {first_time}, max_rows=100000)
        graph = samples_by_time[first_time][1]
        src, dst = graph.edges()
        mask = graph.edata['edge_attr'][:, 5] > .5
        cached = {(int(s), int(t)): (float(w), attr[:5]) for s, t, w, attr in
                  zip(src[mask], dst[mask], graph.edata['weight'][mask], graph.edata['edge_attr'][mask])}
        if set(cached) != set(rebuilt[first_time]):
            raise ValueError('raw Trace and existing weighted cache have different call edges')
        for edge, stats in rebuilt[first_time].items():
            expected = torch.tensor([np.log1p(stats.call_count), np.log1p(stats.call_count / 60),
                                     np.log1p(stats.mean_latency_ms), np.log1p(stats.p95_latency_ms),
                                     stats.error_rate], dtype=torch.float32)
            count, attr = cached[edge]
            if count != stats.call_count or not torch.allclose(attr, expected, rtol=1e-5, atol=1e-6):
                raise ValueError('raw Trace and existing weighted cache have different edge statistics')
        prefix_checks.append({'raw_trace': source_stamp(path), 'rows_read': audit['rows'],
                              'bucket_checked': first_time, 'observed_call_edges': len(cached),
                              'call_counts_latency_and_errors_match': True,
                              'scope': 'first complete bucket with >=300s parent-resolution context; not a full raw-file hash'})
    del samples, samples_by_time
    gc.collect()
    processed_checks = {}
    for split in ('train', 'test'):
        source = Path(config['paths']['d1_processed']) / 'samples' / (split + '_samples.pkl')
        weighted = Path(config['paths']['d1_weighted']) / 'samples' / (split + '_samples.pkl')
        with source.open('rb') as handle: a = pickle.load(handle)
        with weighted.open('rb') as handle: b = pickle.load(handle)
        same = len(a) == len(b) and all(x[0] == y[0] and torch.equal(torch.as_tensor(x[2]), torch.as_tensor(y[2])) for x, y in zip(a, b))
        if not same:
            raise ValueError('weighted and native D1 observations differ')
        processed_checks[split] = {'sample_count': len(a), 'all_timestamps_and_130d_features_equal': True}
        del a, b
        gc.collect()
    return {'annotations': annotations, 'processed_alignment': processed_checks,
            'raw_trace_prefix_checks': prefix_checks}


if __name__ == '__main__':
    result = verify(read_config())
    path = ROOT / 'results/d1_source_verification.json'
    path.write_text(json.dumps(result, indent=2, ensure_ascii=False) + '\n')
    print(json.dumps(result, indent=2, ensure_ascii=False))
