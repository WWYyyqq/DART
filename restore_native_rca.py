"""Export the pre-existing native seed0 RCA recipe without parameter search.

This is the restoration control defined before the refinement test. Its SEC
parameters come from configs/dart_native.json, not from new test results.
Neural files remain in the original REACR repository; only SEC and manifests
are written. Use refined_inference.RefinedLocalizer to run diagnosis.
"""
import argparse
from pathlib import Path

import torch

from dart.common import ROOT, read_config, verify_sources, fingerprint, save_json
from dart.localizer import native
from refine_rca import data, sha
import refine_rca


def export(config, name, output):
    from models.reacr_rca_statistical_calibrator import StatisticalEvidenceCalibrator
    recipe = config['datasets'][name]['localizer']
    cfg, folds, split, build, loader, names = data(config, name)
    development = build(folds[0]) + build(folds[1])
    fit_ids = [int(w.case_id) for w in development]
    assert not set(fit_ids).intersection(folds[2]['case_id'].tolist())
    sec = StatisticalEvidenceCalibrator(**recipe['calibration']).fit(
        torch.stack([w.features for w in development]), torch.stack([w.label for w in development]))
    output.mkdir(parents=True, exist_ok=True)
    sec.save(output / 'sec.pkl')
    model = (Path(config['paths']['reacr_source']) / 'res/reacr_rca_full_20260824' /
             recipe['dataset'] / 'source_hypothesis_losses/seed0/best_model.pt')
    lock = {'dataset': name, 'profile': 'native_seed0_restoration',
            'selection_basis': 'pre-existing native locked SEC configuration and fixed seed0; no new search',
            'source_fingerprint': fingerprint(config), 'refinement_code_sha256': sha(refine_rca.__file__),
            'export_code_sha256': sha(__file__), 'source_calibration_record': recipe['calibration_source'],
            'source_calibration_record_sha256': sha(recipe['calibration_source']),
            'model_paths': {'reacr_seed0': str(model.resolve())}, 'model_sha256': {'reacr_seed0': sha(model)},
            'selected': {'policy': 'reacr_seed0', 'calibration': recipe['calibration'],
                         'neural_weight': recipe['neural_base_weight']},
            'sec_sha256': sha(output / 'sec.pkl'), 'sec_fit_case_ids': fit_ids,
            'split': split, 'test_data_used_for_calibration': False, 'full_e2e_evaluation': False}
    save_json(output / 'selection_lock.json', lock)
    return lock


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config', type=Path)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    config = read_config(args.config)
    verify_sources(config)
    native(config)
    torch.set_num_threads(1)
    if any((args.output / n / 'selection_lock.json').exists() for n in ('SN', 'TT', 'D1')):
        raise FileExistsError('Preserving existing native manifests; choose a new output')
    for name in ('SN', 'TT', 'D1'):
        export(config, name, args.output / name)
        print(f'[{name}] exported native seed0 restoration; no neural weights or datasets copied', flush=True)
    save_json(args.output / 'run_status.json', {'status': 'complete', 'profile': 'native_seed0_restoration',
              'datasets': ['SN', 'TT', 'D1'], 'neural_checkpoints_copied': False})


if __name__ == '__main__':
    main()
