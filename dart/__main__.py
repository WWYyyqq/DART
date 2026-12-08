"""Default DART entry: native algorithms; historical diagnosis/ is not imported."""
import argparse
import os
import subprocess
from pathlib import Path

from . import __version__
from .common import ROOT, DEFAULT_CONFIG, read_config, verify_sources, check_recipe, canonical_dataset, save_json


def main():
    p = argparse.ArgumentParser(description='DART anomaly detection and REACR V3.1 localization')
    p.add_argument('--version', action='version', version=f'DART {__version__}')
    p.add_argument('command', choices=('plan', 'prepare', 'smoke', 'train'))
    p.add_argument('--dataset', nargs='+', default=['SN', 'TT', 'D1'])
    p.add_argument('--stage', choices=('both', 'detector', 'localizer'), default='both')
    p.add_argument('--config', type=Path, default=DEFAULT_CONFIG)
    p.add_argument('--output', type=Path, default=ROOT / 'results/dart_unified')
    p.add_argument('--d1-detector', choices=('amplitude', 'cabl'), default='cabl',
                   help='D1 detector profile; CABL is the default, amplitude is a CPU comparison')
    p.add_argument('--epochs', type=int, help='debug override for neural training stages')
    p.add_argument('--device', default='cpu')
    args = p.parse_args()
    if args.epochs is not None and args.epochs < 1:
        p.error('--epochs must be positive')
    config = read_config(args.config)
    verify_sources(config)
    model = dict(config['model'], version=__version__)
    stages = ('detector', 'localizer') if args.stage == 'both' else (args.stage,)
    jobs = []
    for value in args.dataset:
        name = canonical_dataset(value)
        check_recipe(config, name)
        for stage in stages:
            output = (args.output / name / stage).resolve()
            amplitude = stage == 'detector' and name == 'D1' and args.d1_detector == 'amplitude'
            device = 'cpu' if amplitude else args.device
            backend = ('amplitude' if amplitude else 'cabl') if stage == 'detector' else 'reacr'
            cmd = [config['paths']['tgsphere_python' if stage == 'detector' else 'reacr_python'],
                   '-u', '-m', 'dart.worker', stage,
                   'prepare' if args.command == 'plan' else args.command,
                   '--config', str(args.config.resolve()), '--dataset', name, '--output', str(output),
                   '--device', device]
            if amplitude:
                cmd += ['--detector-backend', backend]
            if args.epochs is not None and not amplitude:
                cmd += ['--epochs', str(args.epochs)]
            jobs.append({'dataset': name, 'stage': stage, 'backend': backend,
                         'device': device, 'output': str(output), 'command': cmd})
    for job in jobs:
        output = Path(job['output'])
        # Preserve checkpoints and the configuration needed to audit them.
        if any((output / name).exists() for name in ('detector.pt', 'detector.joblib', 'localizer.pt')):
            raise FileExistsError('Choose a fresh --output; preserving existing checkpoint: ' + str(output))
    plan = {'model': model, 'command': args.command, 'jobs': jobs,
            'config': str(args.config.resolve()),
            'data_copied': False, 'protocol': 'native per-stage baselines; no shared-split E2E score asserted',
            'smoke': 'bounded train/validation subsets; no held-out test inference; not a performance experiment'}
    save_json(args.output / 'plan.json', plan)
    if args.command == 'plan':
        for job in jobs:
            print(job['dataset'], job['stage'], '->', job['output'])
        return
    save_json(args.output / 'run_status.json', {'status': 'running', 'command': args.command,
              'model': model, 'stages': len(jobs), 'full_e2e_evaluation': False})
    for job in jobs:
        output = Path(job['output'])
        output.mkdir(parents=True, exist_ok=True)
        env = dict(os.environ, MPLBACKEND='Agg', PYTHONHASHSEED='42',
                   CUBLAS_WORKSPACE_CONFIG=':4096:8')
        # Streaming to a log avoids retaining a whole training log in memory.
        print(f"[{job['dataset']}] {job['stage']} {args.command}; log: {output / 'worker.log'}", flush=True)
        with (output / 'worker.log').open('w') as log:
            completed = subprocess.run(job['command'], cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
        if completed.returncode:
            save_json(args.output / 'run_status.json', {'status': 'failed', 'command': args.command,
                      'failed_dataset': job['dataset'], 'failed_stage': job['stage'],
                      'log': str(output / 'worker.log'), 'returncode': completed.returncode})
            raise RuntimeError('Native stage failed; inspect ' + str(output / 'worker.log'))
        print(f"[{job['dataset']}] {job['stage']} complete", flush=True)
    save_json(args.output / 'run_status.json', {'status': 'complete', 'command': args.command,
              'model': model, 'stages': len(jobs), 'full_e2e_evaluation': False})


if __name__ == '__main__':
    main()
