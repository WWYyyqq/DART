"""One isolated upstream import namespace per model stage."""
import argparse
import json
from pathlib import Path

from .common import read_config, verify_sources, check_recipe, save_json


def main():
    p = argparse.ArgumentParser()
    p.add_argument('stage', choices=('detector', 'localizer'))
    p.add_argument('command', choices=('prepare', 'smoke', 'train'))
    p.add_argument('--config', required=True, type=Path)
    p.add_argument('--dataset', required=True)
    p.add_argument('--output', required=True, type=Path)
    p.add_argument('--device', default='cpu')
    p.add_argument('--epochs', type=int)
    p.add_argument('--detector-backend', choices=('cabl', 'amplitude'), default='cabl')
    args = p.parse_args()
    amplitude = args.detector_backend == 'amplitude'
    if amplitude and (args.stage != 'detector' or args.dataset != 'D1' or args.device != 'cpu'):
        p.error('The amplitude backend requires the D1 detector on CPU')
    if not amplitude:
        import torch
        torch.set_num_threads(1)
        if args.device.startswith('cuda') and not torch.cuda.is_available():
            raise ValueError('CUDA requested but unavailable; choose --device cpu explicitly')
    config = read_config(args.config)
    verify_sources(config)
    check_recipe(config, args.dataset)
    save_json(args.output / 'run_status.json', {'status': 'running', 'stage': args.stage, 'command': args.command})
    try:
        if amplitude:
            from .amplitude import run
            result = run(config, args.command, args.output)
        else:
            if args.stage == 'detector':
                from .detector import run
            else:
                from .localizer import run
            result = run(config, args.dataset, args.command, args.output, args.device, args.epochs)
    except Exception as exc:
        save_json(args.output / 'run_status.json', {'status': 'failed', 'error': repr(exc)})
        raise
    save_json(args.output / 'run_status.json', {'status': 'complete', 'stage': args.stage,
              'command': args.command, 'checkpoint_reload_equal': result.get('checkpoint_reload_equal')})
    print(json.dumps({'dataset': args.dataset, 'stage': args.stage, 'command': args.command,
                      'status': 'complete', 'checkpoint_reload_equal': result.get('checkpoint_reload_equal')}), flush=True)


if __name__ == '__main__':
    main()
