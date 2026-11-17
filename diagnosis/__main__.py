import argparse
import gc
import json
from pathlib import Path

import torch

from .prepare import write_preparation
from .raw_sources import load_telemetry
from .runtime import ROOT, canonical_dataset, read_config


def main():
    p = argparse.ArgumentParser(description='DART: shared source preprocessing, anomaly recognition and source tracing')
    p.add_argument('command', choices=['prepare', 'smoke', 'train'])
    p.add_argument('--dataset', nargs='+', default=['SN', 'TT', 'D1'])
    p.add_argument('--config', type=Path)
    p.add_argument('--output', type=Path, default=ROOT / 'results/unified_v1')
    p.add_argument('--d1-backend', choices=['raw', 'processed'])
    p.add_argument('--epochs', type=int)
    p.add_argument('--device', default='cpu')
    args = p.parse_args()
    config = read_config(args.config)
    torch.set_num_threads(1)
    torch.manual_seed(config['training']['seed'])
    if args.epochs is not None:
        if args.epochs < 1:
            p.error('--epochs must be positive')
        config['training']['epochs'] = args.epochs
    for value in args.dataset:
        name = canonical_dataset(value)
        data = load_telemetry(config, name, args.d1_backend)
        summary, normalizer = write_preparation(args.output, config, data)
        torch.manual_seed(config['training']['seed'])
        if args.command == 'smoke':
            from .training import smoke_modules
            result = smoke_modules(config, data, normalizer, args.device)
            (args.output / (name + '_module_smoke.json')).write_text(json.dumps(result, indent=2) + '\n')
        elif args.command == 'train':
            from .training import train_two_stages
            try:
                train_two_stages(config, data, normalizer, args.output / name, args.device)
            except Exception as exc:
                path = args.output / name / 'run_status.json'
                status = json.loads(path.read_text()) if path.exists() else {'dataset': name}
                status.update(status='failed', error=type(exc).__name__ + ': ' + str(exc))
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(json.dumps(status, indent=2) + '\n')
                raise
        print(json.dumps({'dataset': name, 'nodes': len(data.nodes),
                          'feature_width': summary['feature_width'], 'windows': summary['windows']}, ensure_ascii=False), flush=True)
        del data, normalizer
        gc.collect()


if __name__ == '__main__':
    main()
