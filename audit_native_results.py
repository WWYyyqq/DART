"""Recompute native-stage metrics from exported predictions and case labels."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

from dart.common import (
    HISTORICAL_CONFIG, canonical_dataset, check_checkpoint, fingerprint, load_torch_checkpoint,
    read_config, save_json, verify_sources,
)


def audit(output, config, datasets=('SN', 'TT', 'D1')):
    verify_sources(config)
    status = json.loads((output / 'run_status.json').read_text())
    if status['status'] != 'complete':
        raise ValueError('Run is incomplete')
    rows = []
    for name in datasets:
        detector = output / name / 'detector'
        localizer = output / name / 'localizer'
        d = json.loads((detector / 'result.json').read_text())
        r = json.loads((localizer / 'result.json').read_text())
        for stage, folder in (('detector', detector), ('localizer', localizer)):
            state = json.loads((folder / 'run_status.json').read_text())
            assert state['status'] == 'complete' and state['checkpoint_reload_equal']
            if stage == 'detector' and d.get('detector_backend') == 'amplitude':
                from dart.amplitude import CHECKPOINT, restore
                assert name == 'D1'
                checkpoint = restore(folder / CHECKPOINT, config)
                assert checkpoint['threshold'] == d['threshold']
            else:
                checkpoint = load_torch_checkpoint(folder / (stage + '.pt'))
                check_checkpoint(checkpoint, config, name, stage)
            if stage == 'localizer':
                assert checkpoint['calibrator_sha256'] == hashlib.sha256((folder / 'sec.pkl').read_bytes()).hexdigest()
        predictions = list(csv.DictReader((detector / 'test_predictions.csv').open()))
        if d.get('detector_backend') == 'amplitude':
            manifest = json.loads((detector / 'split_manifest.json').read_text())
            selection = json.loads((detector / 'selection_record.json').read_text())
            assert selection == d['selection']
            assert selection['split_manifest_sha256'] == manifest['manifest_sha256']
            assert selection['threshold'] == d['threshold']
            heldout = {row['sample_id']: int(row['label'])
                       for row in manifest['records'] if row['split'] == 'test'}
            development = {row['sample_id'] for row in manifest['records']
                           if row['split'] in ('train', 'validation')}
            assert development == set(selection['development_sample_ids'])
            assert not development.intersection(heldout)
            assert len(predictions) == len(heldout)
            assert {row['sample_id']: int(row['label']) for row in predictions} == heldout
        confusion = {'TN': 0, 'FP': 0, 'FN': 0, 'TP': 0}
        for record in predictions:
            y, p = int(record['label']), int(record['prediction'])
            assert p == int(float(record['score']) >= d['threshold'])
            confusion[{(0, 0): 'TN', (0, 1): 'FP', (1, 0): 'FN', (1, 1): 'TP'}[(y, p)]] += 1
        for key, value in confusion.items():
            assert value == d['test_metrics'][key], (name, key)
        f1 = 2 * confusion['TP'] / max(2 * confusion['TP'] + confusion['FP'] + confusion['FN'], 1)
        assert abs(f1 - d['test_metrics']['F1_Score']) < 1e-12
        cases = json.loads((localizer / 'case_split.json').read_text())['test']
        truth = {int(c['case_id']): str(c['cmdb_id']).strip() for c in cases}
        rankings = json.loads((localizer / 'test_rankings.json').read_text())
        assert {int(c['case_id']) for c in rankings} == set(truth)
        assert len(rankings) == len(truth)
        assert not set(r['sec_fit_case_ids']).intersection(truth)
        hits = {k: 0 for k in (1, 3, 5)}
        for record in rankings:
            root = truth[int(record['case_id'])]
            names = record['ranking']
            assert len(names) == len(set(names)) == r['node_num']
            for k in hits:
                hits[k] += int(any(n == root or n.startswith(root + '-') for n in names[:k]))
        for k in hits:
            assert abs(hits[k] / len(rankings) - r['test_metrics']['metrics'][f'A@{k}']) < 1e-6
        rows.append({'dataset': name, 'detector_backend': d.get('detector_backend', 'cabl'),
                     'detection': d['test_metrics'], 'test_detection_windows': len(predictions),
                     'test_cases': len(rankings), 'root_hits': hits, 'localization': r['test_metrics']['metrics'],
                     'detection_epochs': d.get('epochs'),
                     'selected_detection_epoch': d['selection'].get('selected_epoch'),
                     'localization_epochs': r['selection']['trained_epochs'],
                     'selected_localization_epoch_one_based': r['selection']['best_epoch'] + 1,
                     'normal_pretrain_epochs': r['normal_pretrain_epochs']})
    result = {'status': 'passed', 'source_and_recipe_fingerprint': fingerprint(config),
              'audit': 'recomputed binary confusion/threshold and candidate-bag root hits from predictions',
              'checkpoint_reload_equal': True, 'test_cases_absent_from_sec_fit': True,
              'full_e2e_evaluation': False, 'datasets': rows}
    save_json(output / 'audit_summary.json', result)
    return result


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--config', type=Path)
    p.add_argument('--dataset', nargs='+', default=['SN', 'TT', 'D1'])
    args = p.parse_args()
    plan_path = args.output / 'plan.json'
    plan = json.loads(plan_path.read_text()) if plan_path.is_file() else {}
    config = read_config(args.config or plan.get('config') or HISTORICAL_CONFIG)
    result = audit(args.output, config, map(canonical_dataset, args.dataset))
    print(json.dumps(result, ensure_ascii=False, indent=2))
