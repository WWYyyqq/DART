"""Validation-selected RCA refinement using unchanged REACR networks and SEC.

Uses existing checkpoints in place. Every dataset is locked before any test
inference; seeds 0..4 are fixed, and individual seeds 1..4 are never selected.
This file is outside dart/ so the historical v0.2 checkpoint code lock remains
valid. The refinement has its own manifest and source/checkpoint digests.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch

from dart.common import (ROOT, read_config, verify_sources, fingerprint, save_json,
                         load_torch_checkpoint, check_checkpoint)
from dart.localizer import native, data_config

SEEDS = (0, 1, 2, 3, 4)
POLICIES = ('reacr_seed0', 'reacr_mean5', 'dart_seed0')
WEIGHTS = tuple(round(.1 + .05 * i, 2) for i in range(18))


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def metrics(scores, labels):
    from models.reacr_rca_trainer import compute_topk_metrics
    result = compute_topk_metrics(torch.as_tensor(scores, dtype=torch.float32), labels)
    return {f'A@{k}': float(result[f'A@{k}']) for k in (1, 3, 5)}


def choose(records, baseline):
    """Top-1 first; ties prefer unchanged SEC/weight and native seed0 fidelity."""
    def key(row):
        m = row['validation']
        changes = sum(row['calibration'].get(k) != v for k, v in baseline['calibration'].items())
        return (m['A@1'], m['A@3'], m['A@5'], -changes,
                -abs(row['neural_weight'] - baseline['neural_base_weight']),
                -POLICIES.index(row['policy']))
    return max(records, key=key)


def grid(source):
    # Same SEC structures as the native validation search, not new learners.
    from tools.optimize_reacr_rq1 import candidate_grid
    return candidate_grid()


def data(config, name):
    from utils.public_functions import load_samples, load_init
    from models.reacr_rca_dsbg_dataset import build_case_windows, create_dsbg_dataloader
    recipe = config['datasets'][name]['localizer']
    cfg = data_config(recipe, config['paths']['reacr_source'])
    # Normal samples are not needed: pretrained neural weights already contain
    # normal-dynamics training. Only the case observation stream is loaded.
    import pickle
    with (Path(cfg['path']['sample_dir']) / 'test_samples.pkl').open('rb') as handle:
        samples = pickle.load(handle)
    cases = pd.read_csv(cfg['path']['case_dir'])
    nodes, _, _ = load_init(cfg['path']['graph_dir'])
    args = SimpleNamespace(**recipe['parameters'])
    import reacr_rca_pipeline as source
    train, val, test, split = source.split_cases_for_training(
        cases, args.feedback_sample_ratio, float(cfg['feedback']['sample_num']),
        protocol=args.case_split_protocol, test_start_ratio=args.test_start_ratio,
        group_column=cfg['data_settings'].get('case_group_column'))
    settings = cfg['data_settings']
    kw = {k: settings.get(k) for k in ('case_pre_seconds', 'case_post_seconds', 'max_gap_seconds')}
    kw.update(sample_interval_seconds=settings['sample_interval_seconds'],
              incomplete_policy=settings.get('case_incomplete_policy', 'pad'))
    build = lambda rows: build_case_windows(rows, samples, nodes, args.window_size, **kw)
    loader = lambda windows: create_dsbg_dataloader(windows, args.batch_size, with_labels=True)
    names = [n for n, i in sorted(nodes.items(), key=lambda pair: pair[1])]
    return cfg, (train, val, test), split, build, loader, names


def paths(config, name, baseline):
    recipe = config['datasets'][name]['localizer']
    parent = Path(config['paths']['reacr_source']) / 'res/reacr_rca_full_20260824' / recipe['dataset'] / 'source_hypothesis_losses'
    return {'dart_seed0': baseline / name / 'localizer/localizer.pt',
            **{f'reacr_seed{s}': parent / f'seed{s}/best_model.pt' for s in SEEDS}}


def model(config, name, kind, path, cfg, node_num, device):
    import reacr_rca_pipeline as source
    if kind == 'dart_seed0':
        checkpoint = load_torch_checkpoint(path)
        check_checkpoint(checkpoint, config, name, 'localizer')
        args = SimpleNamespace(**checkpoint['arguments'])
        state = checkpoint['model_state']
    else:
        args = SimpleNamespace(**json.loads(path.with_name('run_config.json').read_text()))
        state = load_torch_checkpoint(path)
        settings = cfg['data_settings']
        if args.window_size != settings['window_size'] or args.case_split_protocol != settings['case_split_protocol']:
            raise ValueError('Imported checkpoint uses a different window/split protocol')
    result = source.build_model(args, cfg['model_param']['in_dim'], node_num, cfg)
    result.load_state_dict(state, strict=True)
    return result.to(device).eval()


def predict(config, name, model_paths, cfg, windows, loader, names, device):
    from models.reacr_rca_trainer import predict_scores
    from models.reacr_rca_statistical_calibrator import standardize_case_scores
    raw, ids, labels = {}, None, None
    for kind, path in model_paths.items():
        m = model(config, name, kind, path, cfg, len(names), device)
        scores, y, case_ids, _ = predict_scores(m, loader(windows), device=torch.device(device))
        if ids is not None:
            assert torch.equal(ids, case_ids) and torch.equal(labels, y)
        ids, labels = case_ids, y
        raw[kind] = scores.numpy()
        del m
    policies = {'dart_seed0': raw['dart_seed0'], 'reacr_seed0': raw['reacr_seed0'],
                'reacr_mean5': np.mean([standardize_case_scores(raw[f'reacr_seed{s}']) for s in SEEDS], axis=0)}
    return policies, ids, labels, raw


def verify_native_validation(path, case_ids, labels, scores, names):
    """Check imported model predictions and labels against the native run."""
    rows = {int(row['case_id']): row for row in csv.DictReader(path.open())}
    assert set(rows) == set(case_ids.tolist()), 'Native validation split differs'
    index = {n: i for i, n in enumerate(names)}
    expected = np.empty_like(scores)
    for i, cid in enumerate(case_ids.tolist()):
        row = rows[cid]
        native_labels = {n for n in row['label_nodes'].split(',') if n}
        actual_labels = {names[j] for j in torch.where(labels[i] > 0)[0].tolist()}
        assert native_labels == actual_labels, 'Native candidate-bag labels differ'
        covered = set()
        for key, value in row.items():
            if key.startswith('Top') and value:
                node, value = value.rsplit(':', 1)
                expected[i, index[node]] = float(value)
                covered.add(node)
        assert len(covered) == len(names)
    # CSV exports six decimals. Inference may differ by GPU reduction rounding.
    error = float(np.max(np.abs(scores - expected)))
    if not np.allclose(scores, expected, rtol=1e-4, atol=2e-5):
        raise ValueError(f'Imported model no longer reproduces native validation scores: {error}')
    return error


def select(config, name, output, baseline, device):
    from models.reacr_rca_statistical_calibrator import StatisticalEvidenceCalibrator, fuse_case_scores
    recipe = config['datasets'][name]['localizer']
    cfg, folds, split, build, loader, names = data(config, name)
    train, val = build(folds[0]), build(folds[1])  # no test window construction
    tx, ty = torch.stack([w.features for w in train]), torch.stack([w.label for w in train])
    vx, vy = torch.stack([w.features for w in val]), torch.stack([w.label for w in val])
    model_paths = paths(config, name, baseline)
    bases, case_ids, labels, raw = predict(config, name, model_paths, cfg, val, loader, names, device)
    parity = {}
    for seed in SEEDS:
        key = f'reacr_seed{seed}'
        parity[key] = verify_native_validation(model_paths[key].with_name('validation_predictions.csv'),
                                                case_ids, labels, raw[key], names)
    records = []
    candidates = grid(None)
    for number, candidate in enumerate(candidates, 1):
        sec = StatisticalEvidenceCalibrator(**candidate).fit(tx, ty)
        statistical = sec.predict(vx)
        for policy in POLICIES:
            for weight in WEIGHTS:
                score = fuse_case_scores(bases[policy], statistical, weight)
                records.append({'calibration': candidate, 'policy': policy, 'neural_weight': weight,
                                'validation': metrics(score, vy)})
        print(f'[{name}] validation SEC {number}/{len(candidates)}', flush=True)
    winner = choose(records, recipe)
    # Save every candidate and the decision before any final test arrays exist.
    audit = {'dataset': name, 'selection_split': 'validation', 'test_inference_during_selection': False,
             'train_case_ids': [int(w.case_id) for w in train], 'validation_case_ids': case_ids.tolist(),
             'split': split, 'selection_objective': 'lexicographic A@1,A@3,A@5; prefer native SEC on ties',
             'policies': list(POLICIES), 'seeds_fixed_before_selection': list(SEEDS),
             'ensemble_rule': 'mean of per-seed case-standardized neural scores; original SEC fusion afterward',
             'source_fingerprint': fingerprint(config), 'refinement_code_sha256': sha(__file__),
             'model_paths': {k: str(v.resolve()) for k, v in model_paths.items()},
             'model_sha256': {k: sha(v) for k, v in model_paths.items()},
             'native_validation_max_score_errors': parity,
             'selected': winner, 'candidate_count': len(records)}
    save_json(output / 'selection_lock.json', audit)
    save_json(output / 'validation_candidates.json', records)
    final_sec = StatisticalEvidenceCalibrator(**winner['calibration']).fit(torch.cat([tx, vx]), torch.cat([ty, vy]))
    final_sec.save(output / 'sec.pkl')
    audit['sec_sha256'] = sha(output / 'sec.pkl')
    audit['sec_fit_case_ids'] = audit['train_case_ids'] + audit['validation_case_ids']
    save_json(output / 'selection_lock.json', audit)
    print(f'[{name}] LOCK {winner}', flush=True)
    return audit


def final_test(config, name, output, baseline, device):
    from models.reacr_rca_statistical_calibrator import StatisticalEvidenceCalibrator, fuse_case_scores
    lock = json.loads((output / 'selection_lock.json').read_text())
    assert lock['source_fingerprint'] == fingerprint(config)
    assert lock['refinement_code_sha256'] == sha(__file__)
    assert lock['sec_sha256'] == sha(output / 'sec.pkl')
    for key, path in lock['model_paths'].items():
        assert lock['model_sha256'][key] == sha(path)
    cfg, folds, split, build, loader, names = data(config, name)
    test = build(folds[2])
    # Test data enter only after every selection_lock.json has been written.
    model_paths = {k: Path(v) for k, v in lock['model_paths'].items()}
    bases, case_ids, labels, _ = predict(config, name, model_paths, cfg, test, loader, names, device)
    assert not set(case_ids.tolist()).intersection(lock['sec_fit_case_ids'])
    winner = lock['selected']
    sec = StatisticalEvidenceCalibrator.load(output / 'sec.pkl')
    x = torch.stack([w.features for w in test])
    scores = fuse_case_scores(bases[winner['policy']], sec.predict(x), winner['neural_weight'])
    current = json.loads((baseline / name / 'localizer/result.json').read_text())['test_metrics']['metrics']
    # The untouched native seed0 recipe is a separately reported reference.
    recipe = config['datasets'][name]['localizer']
    development = build(folds[0]) + build(folds[1])
    native_sec = StatisticalEvidenceCalibrator(**recipe['calibration']).fit(
        torch.stack([w.features for w in development]), torch.stack([w.label for w in development]))
    reference = metrics(fuse_case_scores(bases['reacr_seed0'], native_sec.predict(x), recipe['neural_base_weight']), labels)
    result = {'dataset': name, 'baseline_dart': current, 'restored_native_seed0': reference,
              'selected_validation': winner['validation'], 'selected_policy': winner['policy'],
              'selected_test': metrics(scores, labels), 'test_case_count': len(test),
              'test_used_for_selection': False, 'full_e2e_evaluation': False}
    order = torch.as_tensor(scores, dtype=torch.float32).argsort(dim=1, descending=True)
    rankings = [{'case_id': int(case), 'ranking': [names[i] for i in row.tolist()],
                 'root_candidates': [names[i] for i in torch.where(label > 0)[0].tolist()]}
                for case, row, label in zip(case_ids, order, labels)]
    save_json(output / 'test_rankings.json', rankings)
    save_json(output / 'result.json', result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--phase', choices=('validate', 'test', 'all'), default='all')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--baseline', type=Path, default=ROOT / 'results/dart_v02_full_20261109')
    parser.add_argument('--config', type=Path)
    parser.add_argument('--device', default='cpu')
    args = parser.parse_args()
    torch.set_num_threads(1)
    config = read_config(args.config)
    verify_sources(config)
    source = native(config)
    source.set_random_seed(0)
    if args.phase in ('validate', 'all'):
        if any((args.output / n / 'selection_lock.json').exists() for n in ('SN', 'TT', 'D1')):
            raise FileExistsError('Preserving the selection locks; choose a fresh output')
        save_json(args.output / 'design.json', {'fixed_seeds': list(SEEDS), 'policies': list(POLICIES),
                  'neural_weights': list(WEIGHTS), 'primary_objective': 'validation A@1',
                  'original_core_unchanged': True, 'test_inference_before_all_locks': False})
        for name in ('SN', 'TT', 'D1'):
            select(config, name, args.output / name, args.baseline, args.device)
    if args.phase in ('test', 'all'):
        assert all((args.output / n / 'selection_lock.json').exists() for n in ('SN', 'TT', 'D1'))
        if any((args.output / n / 'result.json').exists() for n in ('SN', 'TT', 'D1')):
            raise FileExistsError('Final test has already been exported; preserving it')
        result = [final_test(config, n, args.output / n, args.baseline, args.device) for n in ('SN', 'TT', 'D1')]
        save_json(args.output / 'summary.json', result)
        print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)


if __name__ == '__main__':
    main()
