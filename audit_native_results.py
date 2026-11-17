"""Recompute native-stage metrics from exported predictions and case labels."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

from dart.common import read_config, verify_sources, fingerprint, load_torch_checkpoint, save_json


def audit(output, config):
    verify_sources(config)
    status = json.loads((output / 'run_status.json').read_text())
    if status['status'] != 'complete':
        raise ValueError('Run is incomplete')
    rows = []
    for name in ('SN', 'TT', 'D1'):
        detector = output / name / 'detector'
        localizer = output / name / 'localizer'
        d = json.loads((detector / 'result.json').read_text())
        r = json.loads((localizer / 'result.json').read_text())
        for stage, folder in (('detector', detector), ('localizer', localizer)):
            state = json.loads((folder / 'run_status.json').read_text())
            assert state['status'] == 'complete' and state['checkpoint_reload_equal']
            checkpoint = load_torch_checkpoint(folder / (stage + '.pt'))
            assert checkpoint['config_sha256'] == fingerprint(config)
            assert checkpoint['dataset'] == name and checkpoint['stage'] == stage
            if stage == 'localizer':
                assert checkpoint['calibrator_sha256'] == hashlib.sha256((folder / 'sec.pkl').read_bytes()).hexdigest()
        predictions = list(csv.DictReader((detector / 'test_predictions.csv').open()))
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
        rows.append({'dataset': name, 'detection': d['test_metrics'], 'test_detection_windows': len(predictions),
                     'test_cases': len(rankings), 'root_hits': hits, 'localization': r['test_metrics']['metrics'],
                     'detection_epochs': d['epochs'], 'selected_detection_epoch': d['selection']['selected_epoch'],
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
    args = p.parse_args()
    result = audit(args.output, read_config(args.config))
    print(json.dumps(result, ensure_ascii=False, indent=2))
