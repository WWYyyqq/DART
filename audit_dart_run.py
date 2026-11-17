"""Check the saved evidence of a real, calibrated DART end-to-end run."""
import argparse
import csv
import json
import math
from pathlib import Path


def read_json(path):
    return json.loads(path.read_text())


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def audit_dataset(root, name):
    folder = root / name
    status = read_json(folder / 'run_status.json')
    metrics = read_json(folder / 'test_evaluation.json')
    history = read_json(folder / 'training_history.json')
    manifest = read_json(root / (name + '_manifest.json'))
    assert status['status'] == 'complete', (name, status)
    assert status['model']['name'] == metrics['model']['name'] == 'DART'
    assert status['implementation_fingerprint'] == manifest['implementation_fingerprint']
    assert status['checkpoint_reload_verified'] and metrics['checkpoint_reload_verified']
    assert (folder / 'two_stage.pt').stat().st_size > 0
    for stage in ('detection', 'localization'):
        assert len(history[stage]) == status['epochs_per_stage']
        assert all(math.isfinite(row['loss']) for row in history[stage])
    with (folder / 'detection_stream.csv').open(newline='') as handle:
        decisions = list(csv.DictReader(handle))
    threshold = metrics['detection']['threshold']
    expected_alarm_ids = set()
    for decision in decisions:
        score = float(decision['score'])
        assert math.isfinite(score) and float(decision['threshold']) == threshold
        is_alarm = score >= threshold
        assert is_alarm == (decision['alarm'] == 'True')
        if is_alarm:
            expected_alarm_ids.add(decision['sample_id'])
    alarms = read_jsonl(folder / 'alarm_diagnoses.jsonl')
    by_id = {a['sample_id']: a for a in alarms}
    assert len(by_id) == len(alarms)
    assert set(by_id) == expected_alarm_ids
    assert len(alarms) == metrics['e2e']['emitted_alarm_count']
    successful = [a for a in alarms if a['status'] == 'ok']
    assert len(successful) == metrics['e2e']['successful_localization_call_count']
    assert successful, (name, 'calibrated detector never invoked localization successfully')
    for alarm in successful:
        assert len(alarm['history_ends']) == manifest['localization_steps']
        assert max(alarm['history_ends']) <= alarm['diagnosis_at'] == alarm['alarm_at']
        assert len(alarm['top5']) == 5 and len(set(alarm['top5'])) == 5
        assert set(alarm['top5']).issubset(manifest['node_names'])
    test_sessions = {s['session_id'] for s in manifest['sessions'] if s['split'] == 'test'}
    events = {e['case_id']: e for e in manifest['incident_manifest'] if e['eligible'] and e['session_id'] in test_sessions}
    cases = read_jsonl(folder / 'case_results.jsonl')
    assert {c['case_id'] for c in cases} == set(events)
    assert len(cases) == len(events) == metrics['e2e']['eligible_fault_count']
    detected, hits = 0, {str(k): 0 for k in (1, 3, 5)}
    for case in cases:
        event = events[case['case_id']]
        eligible_alarms = [a for a in alarms if a['session_id'] == event['session_id']
                           and event['start'] <= a['alarm_at'] < event['end']]
        assert case['detected'] == bool(eligible_alarms)
        if not eligible_alarms:
            assert case['diagnosis_status'] == 'missed'
            continue
        detected += 1
        first = min(eligible_alarms, key=lambda a: (a['alarm_at'], a['sample_id']))
        assert first['sample_id'] == case['first_alarm_sample_id']
        assert first['status'] == case['diagnosis_status']
        assert math.isclose(case['first_alarm_delay_seconds'], first['alarm_at'] - event['start'], abs_tol=1e-8)
        for k in (1, 3, 5):
            hit = first['status'] == 'ok' and bool(set(first['top5'][:k]).intersection(event['candidate_nodes']))
            assert hit == case['hits'][str(k)]
            hits[str(k)] += hit
    assert detected == metrics['e2e']['detected_fault_count']
    for k, total in hits.items():
        assert math.isclose(total / len(cases), metrics['e2e']['e2e_success'][k], abs_tol=1e-12)
    return {'model': status['model'], 'dataset': name, 'audit_passed': True,
            'epochs_per_stage': status['epochs_per_stage'], 'buckets': sum(s['buckets'] for s in manifest['sessions']),
            'test_faults': len(cases), 'detected_faults': detected, 'first_alarm_topk_hits': hits,
            'scored_windows': len(decisions), 'calibrated_alarms': len(alarms),
            'successful_localization_calls': len(successful),
            'detection_f1': metrics['detection']['f1'], 'e2e_success': metrics['e2e']['e2e_success'],
            'history_failure_count': metrics['e2e']['history_failure_count'],
            'threshold': threshold, 'checkpoint_bytes': (folder / 'two_stage.pt').stat().st_size}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, default=Path(__file__).resolve().parent / 'results/dart_v01_full_run')
    args = parser.parse_args()
    reports = [audit_dataset(args.root, name) for name in ('SN', 'TT', 'D1')]
    summary = {'status': 'complete', 'model': 'DART', 'scope': '3-epoch real-data engineering validation, not converged performance',
               'datasets': reports}
    (args.root / 'audit_summary.json').write_text(json.dumps(summary, indent=2, ensure_ascii=False) + '\n')
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()
