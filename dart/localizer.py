"""REACR V3.1 adapter; all model, loss, window and SEC code stays upstream."""
import copy
import hashlib
import inspect
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch
import yaml

from .common import check_checkpoint, fingerprint, save_json, load_torch_checkpoint


def native(config):
    sys.path.insert(0, str(Path(config['paths']['reacr_source'])))
    import reacr_rca_pipeline as source
    return source


def arguments(recipe, device, epochs=None):
    args = SimpleNamespace(**copy.deepcopy(recipe['parameters']))
    args.device = device
    if epochs is not None:
        args.train_epochs = epochs
    return args


def data_config(recipe, root):
    config = yaml.safe_load(Path(recipe['data_config']).read_text(encoding='utf-8-sig'))
    for key in ('case_dir', 'graph_dir', 'sample_dir'):
        config['path'][key] = str((Path(root) / config['path'][key]).resolve())
    return config


def restore(source, config, name, path, device='cpu'):
    from models.reacr_rca_statistical_calibrator import StatisticalEvidenceCalibrator
    checkpoint = load_torch_checkpoint(path)
    check_checkpoint(checkpoint, config, name, 'localizer')
    args = SimpleNamespace(**checkpoint['arguments'])
    model = source.build_model(args, checkpoint['feature_width'], checkpoint['node_num'],
                               config=checkpoint['data_config']).to(device)
    model.load_state_dict(checkpoint['model_state'])
    model.eval()
    sec_path = Path(path).parent / checkpoint['calibrator_file']
    if hashlib.sha256(sec_path.read_bytes()).hexdigest() != checkpoint['calibrator_sha256']:
        raise ValueError('SEC file differs from the one paired with this neural checkpoint')
    calibrator = StatisticalEvidenceCalibrator.load(sec_path)
    if calibrator.feature_dim != 6 * checkpoint['feature_width']:
        raise ValueError('SEC checkpoint has a different feature layout')
    return model, calibrator, checkpoint


def rank_batch(model, calibrator, batch, device, neural_weight):
    """For oracle cases or alarm histories alike: never omit SEC at inference."""
    from models.reacr_rca_statistical_calibrator import fuse_case_scores
    model.eval()
    cpu_x = batch['features'].float().cpu()
    with torch.no_grad():
        neural = model([g.to(device) for g in batch['graphs']], cpu_x.to(device))['rank_output']['final_score']
    scores = fuse_case_scores(neural.cpu().numpy(), calibrator.predict(cpu_x), neural_weight)
    if not np.isfinite(scores).all():
        raise ValueError('Nonfinite REACR fused scores')
    return torch.as_tensor(scores, dtype=torch.float32)


def run(config, name, command, output, device='cpu', epochs=None):
    source = native(config)
    from utils.public_functions import load_samples, load_init
    from models.reacr_rca_dsbg_dataset import build_sliding_windows, build_case_windows, create_dsbg_dataloader
    from models.reacr_rca_trainer import train_dycau
    from models.reacr_rca_statistical_calibrator import (
        StatisticalEvidenceCalibrator, predict_calibrated_scores, evaluate_calibrated_bundle)
    recipe = config['datasets'][name]['localizer']
    args = arguments(recipe, device, 1 if command == 'smoke' else epochs)
    source.set_random_seed(args.seed)
    cfg = data_config(recipe, config['paths']['reacr_source'])
    settings = cfg['data_settings']
    train_samples, case_samples = load_samples(cfg['path']['sample_dir'])
    cases = pd.read_csv(cfg['path']['case_dir'])
    nodes, _, _ = load_init(cfg['path']['graph_dir'])
    train_cases, validation_cases, test_cases, split = source.split_cases_for_training(
        cases, args.feedback_sample_ratio, float(cfg['feedback']['sample_num']),
        protocol=args.case_split_protocol, test_start_ratio=args.test_start_ratio,
        group_column=settings.get('case_group_column'))
    window_kwargs = {k: settings.get(k) for k in ('case_pre_seconds', 'case_post_seconds', 'max_gap_seconds')}
    window_kwargs.update(sample_interval_seconds=settings['sample_interval_seconds'],
                         incomplete_policy=settings.get('case_incomplete_policy', 'pad'))
    summary = {'implementation': 'native REACR V3.1 builder, train_dycau and SEC',
               'feature_width': int(case_samples[0][2].shape[-1]), 'node_num': len(nodes),
               'case_split': split, 'case_window': window_kwargs, 'window_size': args.window_size,
               'duration_label': 'root-cause candidate bag per case; no synthetic fault-end labels',
               'gate_enabled': args.enable_modality_gate, 'normal_pretrain_epochs': args.normal_pretrain_epochs,
               'command': command, 'test_data_used_for_smoke': False}
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    save_json(output / 'case_split.json', {'summary': split,
              'train': train_cases.to_dict('records'), 'validation': validation_cases.to_dict('records'),
              'test': test_cases.to_dict('records')})
    if command == 'prepare':
        save_json(output / 'preparation.json', summary)
        return summary
    limit = 8 if command == 'smoke' else None
    normal_windows = build_sliding_windows(
        train_samples, args.window_size, stride=args.train_stride, max_windows=limit,
        max_gap_seconds=settings.get('max_gap_seconds'),
        incomplete_policy=settings.get('train_incomplete_policy', 'pad'))
    build = lambda rows: build_case_windows(rows, case_samples, nodes, args.window_size,
                                            max_cases=limit, **window_kwargs)
    train_windows, val_windows = build(train_cases), build(validation_cases)
    if not all((normal_windows, train_windows, val_windows)):
        raise ValueError('Native REACR requires nonempty normal/train/validation pools')
    change_flags = [source.window_has_topology_change(w) for w in normal_windows]
    factor = args.normal_topology_change_oversample_factor
    weights = [factor if changed else 1.0 for changed in change_flags] if any(change_flags) and factor > 1 else None
    loader = lambda windows, shuffle=False, weights=None: create_dsbg_dataloader(
        windows, args.batch_size, shuffle=shuffle, with_labels=windows[0].label is not None,
        sample_weights=weights)
    normal_loader = loader(normal_windows, True, weights)
    train_loader, val_loader = loader(train_windows, True), loader(val_windows)
    width, node_num = summary['feature_width'], summary['node_num']
    # Exactly the original model builder, including observation prior and gate.
    model = source.build_model(args, width, node_num, config=cfg)
    train_values = vars(args).copy()
    train_values.update(device=torch.device(device), epochs=args.train_epochs,
                        learning_rate=args.train_learning_rate, weight_decay=args.train_weight_decay,
                        patience=args.train_patience, normal_loader=normal_loader,
                        val_loader=val_loader, test_loader=None)
    keys = inspect.signature(train_dycau).parameters
    model, history, _, neural_validation, meta = train_dycau(
        model, train_loader, **{k: train_values[k] for k in keys
                              if k not in ('model', 'train_loader') and k in train_values})
    # Validation is computed before the final development refit, mirroring the
    # locked high-score REACR protocol. No test cases enter either fit.
    calibrator = StatisticalEvidenceCalibrator(**recipe['calibration']).fit_loader(loader(train_windows))
    validation = evaluate_calibrated_bundle(predict_calibrated_scores(
        model, calibrator, val_loader, torch.device(device), recipe['neural_base_weight']))
    fit_windows = train_windows
    if recipe['calibrator_fit_split'] == 'train_plus_validation_after_lock':
        fit_windows = train_windows + val_windows
        calibrator = StatisticalEvidenceCalibrator(**recipe['calibration']).fit_loader(loader(fit_windows))
    calibrator.save(output / 'sec.pkl')
    checkpoint = {'schema_version': 'dart-native-v2', 'dataset': name, 'stage': 'localizer',
                  'config_sha256': fingerprint(config), 'arguments': vars(args),
                  'data_config': cfg, 'feature_width': width, 'node_num': node_num,
                  'node_names': [node for node, index in sorted(nodes.items(), key=lambda p: p[1])],
                  'model_state': model.state_dict(), 'calibrator_file': 'sec.pkl',
                  'calibrator_sha256': hashlib.sha256((output / 'sec.pkl').read_bytes()).hexdigest(),
                  'neural_base_weight': recipe['neural_base_weight'], 'training_mode': command,
                  'selection': meta}
    torch.save(checkpoint, output / 'localizer.pt')
    restored, restored_sec, _ = restore(source, config, name, output / 'localizer.pt', device)
    batch = next(iter(val_loader))
    before = rank_batch(model, calibrator, batch, device, recipe['neural_base_weight'])
    after = rank_batch(restored, restored_sec, batch, device, recipe['neural_base_weight'])
    torch.testing.assert_close(before, after, rtol=0, atol=0)
    summary.update(neural_validation=neural_validation, calibrated_validation=validation,
                   selection=meta, checkpoint_reload_equal=True, epochs=args.train_epochs,
                   loss_history=history, smoke_subset_per_pool=limit,
                   sec=calibrator.config_dict(), neural_base_weight=recipe['neural_base_weight'],
                   sec_fit_case_ids=[int(w.case_id) for w in fit_windows],
                   checkpoint=str(output / 'localizer.pt'))
    if command == 'train':
        test_windows = build(test_cases)
        bundle = predict_calibrated_scores(restored, restored_sec, loader(test_windows),
                                           torch.device(device), recipe['neural_base_weight'])
        summary['test_metrics'] = evaluate_calibrated_bundle(bundle)
        order = bundle['scores'].argsort(dim=1, descending=True)
        records = [{'case_id': int(case), 'timestamp': int(t),
                    'ranking': [checkpoint['node_names'][i] for i in ranks.tolist()]}
                   for case, t, ranks in zip(bundle['case_ids'], bundle['case_timestamps'], order)]
        save_json(output / 'test_rankings.json', records)
    save_json(output / 'result.json', summary)
    return summary
