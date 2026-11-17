"""Default DART entry: native algorithms; historical diagnosis/ is not imported."""
import argparse
import os
import subprocess
from pathlib import Path

from .common import ROOT, DEFAULT_CONFIG, read_config, verify_sources, check_recipe, canonical_dataset, save_json


def main():
    p = argparse.ArgumentParser(description='DART v0.2: unmodified TGSphere and REACR V3.1 cores')
    p.add_argument('command', choices=('plan', 'prepare', 'smoke', 'train'))
    p.add_argument('--dataset', nargs='+', default=['SN', 'TT', 'D1'])
    p.add_argument('--stage', choices=('both', 'detector', 'localizer'), default='both')
    p.add_argument('--config', type=Path, default=DEFAULT_CONFIG)
    p.add_argument('--output', type=Path, default=ROOT / 'results/dart_native_v02')
    p.add_argument('--epochs', type=int, help='explicit debug override for both stages; native defaults otherwise')
    p.add_argument('--device', default='cpu')
    args = p.parse_args()
    if args.epochs is not None and args.epochs < 1:
        p.error('--epochs must be positive')
    config = read_config(args.config)
    verify_sources(config)
    stages = ('detector', 'localizer') if args.stage == 'both' else (args.stage,)
    jobs = []
    for value in args.dataset:
        name = canonical_dataset(value)
        check_recipe(config, name)
        for stage in stages:
            output = (args.output / name / stage).resolve()
            cmd = [config['paths']['tgsphere_python' if stage == 'detector' else 'reacr_python'],
                   '-u', '-m', 'dart.worker', stage,
                   'prepare' if args.command == 'plan' else args.command,
                   '--config', str(args.config.resolve()), '--dataset', name, '--output', str(output),
                   '--device', args.device]
            if args.epochs is not None:
                cmd += ['--epochs', str(args.epochs)]
            jobs.append({'dataset': name, 'stage': stage, 'output': str(output), 'command': cmd})
    args.output.mkdir(parents=True, exist_ok=True)
    plan = {'model': config['model'], 'command': args.command, 'jobs': jobs,
            'data_copied': False, 'protocol': 'native per-stage baselines; no shared-split E2E score asserted',
            'smoke': 'bounded train/validation subsets; no held-out test inference; not a performance experiment'}
    save_json(args.output / 'plan.json', plan)
    if args.command == 'plan':
        for job in jobs:
            print(job['dataset'], job['stage'], '->', job['output'])
        return
    for job in jobs:
        output = Path(job['output'])
        # Never overwrite completed checkpoints, including smoke runs.
        if (output / 'detector.pt').exists() or (output / 'localizer.pt').exists():
            raise FileExistsError('Choose a fresh --output; preserving existing checkpoint: ' + str(output))
    save_json(args.output / 'run_status.json', {'status': 'running', 'command': args.command,
              'model': config['model'], 'stages': len(jobs), 'full_e2e_evaluation': False})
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
              'model': config['model'], 'stages': len(jobs), 'full_e2e_evaluation': False})


if __name__ == '__main__':
    main()
