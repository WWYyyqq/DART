"""Small, dependency-free configuration and provenance helpers."""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
# Historical inference entry points use read_config() without a path.
HISTORICAL_CONFIG = ROOT / 'configs/dart_native.json'
UNIFIED_BASELINE_CONFIG = ROOT / 'configs/dart_unified.json'
TUNED_BASELINE_CONFIG = ROOT / 'configs/dart_tuned.json'
DEFAULT_CONFIG = ROOT / 'configs/dart_detection_tuned.json'


def _apply_overrides(target, overrides, location='datasets'):
    for key, value in overrides.items():
        field = f'{location}.{key}'
        detector_option = location.endswith('.detector') and key in ('threshold_normal_source', 'cabl_data')
        if key not in target and not detector_option:
            raise ValueError(f'Unknown recipe field: {field}')
        if isinstance(value, dict):
            if not isinstance(target[key], dict):
                raise ValueError(f'Expected a scalar or list at {field}')
            _apply_overrides(target[key], value, field)
        else:
            target[key] = value


def read_config(path=None):
    path = Path(path or HISTORICAL_CONFIG)
    recipe = json.loads(path.read_text())
    if 'base' in recipe:
        config = json.loads((path.parent / recipe['base']).read_text())
    else:
        config = recipe
    if config.get('schema_version') != 'dart-native-v2':
        raise ValueError('Native DART requires a dart-native-v2 recipe')
    if 'base' in recipe:
        _apply_overrides(config['datasets'], recipe['dataset_overrides'])
    return config


def canonical_dataset(value):
    name = value.upper()
    name = 'D1' if name in ('D3', 'AIOPS', 'D1_WEIGHTED') else name
    if name not in ('SN', 'TT', 'D1'):
        raise ValueError('Unknown dataset: ' + value)
    return name


def save_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + '\n')


def fingerprint(config):
    digest = hashlib.sha256(json.dumps(config, sort_keys=True).encode())
    for path in sorted((ROOT / 'dart').glob('*.py')):
        digest.update(path.name.encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()


def matches_fingerprint(config, saved):
    if saved == fingerprint(config):
        return True
    # Accept audited checkpoint layouts only with their original recipe.
    compatible_runs = {
        '388e65d31db4c8cfce7046291268a1ad259da4cd46114bb220f4321ebc12a41b': (
            '2ab5c233b24b46e877890e30482a3e8413ee7f6076848af689712ceed2d84f72',  # v0.2.0
            '323c75005ddbae16dfa45e8477a3093008476ffe582ed54b2de05366ad0b4361',  # v0.3.0 pre-release
            'cc1346daa5e5833ce320d95390ed35bd4c6ac2d65db110d22e7b2f87df32cdc7',  # v0.3.0
        ),
        '34259bb4d062dd0b576fa96a1a70e8afe4cd6636e66e812f86d73a1eec9daf9c': (
            '74b9f5dbe8d7ec3a919e34d71d5206cdb3329353daae84fd7b7ef1d6712e848d',  # Unified baseline
        ),
        'f82cf31d592bd2814bca581f23f6a3f7af3b82d6b4265bc08f952fab765a4176': (
            '09b0c12f1b8a5596288fcf9de3ea865ce8336cec398049433c4bb382bf4f2b3d',  # First tuning round
        ),
        '103c819b5e53ac103ca5861ef0c8631a0b7b0667665cc335978d93653e11fad7': (
            'a5d2775073245d0898d27b6afa37e0627550bc0d0ee7a7073360c93baa86f36e',  # v0.4.0 pre-release
        ),
    }
    digest = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()
    return saved in compatible_runs.get(digest, ())


def load_torch_checkpoint(path):
    # REACR uses an older torch whose load() predates weights_only.
    import inspect
    import torch
    kwargs = {'weights_only': False} if 'weights_only' in inspect.signature(torch.load).parameters else {}
    return torch.load(path, map_location='cpu', **kwargs)


def verify_sources(config):
    for name, expected in config['source_sha256'].items():
        path = Path(name)
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError('Native source changed; review and relock before running: ' + name)
    version = (Path(config['paths']['reacr_source']) / 'VERSION').read_text().strip()
    if version != '3.1.0-reacr-rca':
        raise ValueError('REACR V3.1 is required')


def check_recipe(config, name):
    recipe = config['datasets'][name]
    detector = recipe['detector']
    if detector.get('threshold_normal_source', 'training') not in ('training', 'validation'):
        raise ValueError(f'{name}: threshold normal source must be training or validation')
    p = detector['parameters']
    required = {'contrastive_mode': 'mean', 'training_objective': 'cabl',
                'use_contrastive': True, 'metric_kernel_sizes': [3, 3],
                'trace_kernel_sizes': [3, 3], 'ggnn_message_norm': 'none',
                'ggnn_zero_degree_residual': False, 'balanced_training_batches': False,
                'use_dynamic_graph': True, 'use_temporal_features': True,
                'use_ggnn': True, 'ggnn_cross_time': True}
    for key, expected in required.items():
        if p.get(key) != expected:
            raise ValueError(f'{name}: native CABL contract violated: {key}={p.get(key)!r}')
    r = recipe['localizer']['parameters']
    if not r['enable_explanation_losses'] or r['normal_pretrain_epochs'] < 1:
        raise ValueError('REACR explanation losses and normal pretraining must be enabled')
    for key in ('root_symptom_loss_weight', 'counterfactual_loss_weight',
                'event_chain_loss_weight', 'invariance_loss_weight', 'normal_auxiliary_loss_weight'):
        if r[key] <= 0:
            raise ValueError('REACR full objective requires ' + key)
    if name in ('SN', 'TT') and r['enable_modality_gate']:
        raise ValueError('Native gate recipe: disabled on SN and TT')
    if r['ranker_mode'] != 'source_hypothesis' or not recipe['localizer']['calibration']:
        raise ValueError('REACR source-hypothesis ranker and SEC are required')


def check_checkpoint(checkpoint, config, dataset, stage):
    if checkpoint['schema_version'] != 'dart-native-v2':
        raise ValueError('Historical v0.1 weights are incompatible with native cores')
    if (checkpoint['dataset'], checkpoint['stage']) != (dataset, stage):
        raise ValueError('Checkpoint dataset/stage mismatch')
    if not matches_fingerprint(config, checkpoint['config_sha256']):
        raise ValueError('Checkpoint recipe/source lock differs from current configuration')
    verify_sources(config)
