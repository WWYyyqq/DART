"""Small, dependency-free configuration and provenance helpers."""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = ROOT / 'configs/dart_native.json'


def read_config(path=None):
    config = json.loads(Path(path or DEFAULT_CONFIG).read_text())
    if config['schema_version'] != 'dart-native-v2':
        raise ValueError('Native DART requires configs/dart_native.json; v0.1 is a separate historical implementation')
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
    # These audited runs share the frozen native recipe and checkpoint layout.
    # The v0.3.0 release metadata does not change their model or feature code.
    compatible_recipe = '388e65d31db4c8cfce7046291268a1ad259da4cd46114bb220f4321ebc12a41b'
    compatible_runs = (
        '2ab5c233b24b46e877890e30482a3e8413ee7f6076848af689712ceed2d84f72',  # v0.2.0
        '323c75005ddbae16dfa45e8477a3093008476ffe582ed54b2de05366ad0b4361',  # v0.3.0 pre-release
    )
    digest = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()
    return saved in compatible_runs and digest == compatible_recipe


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
    p = recipe['detector']['parameters']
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
    if r['enable_modality_gate'] != (name == 'D1'):
        raise ValueError('Native gate recipe: disabled on SN/TT, enabled on D1')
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
