"""Load existing source without copying it or installing another environment."""
import ast
import hashlib
import importlib.util
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def read_config(path=None):
    return json.loads(Path(path or ROOT / 'configs/diagnosis.json').read_text())


def canonical_dataset(name):
    name = name.upper()
    return 'D1' if name in {'D1', 'D3', 'AIOPS', 'D1_WEIGHTED'} else name


def module_at(name, path, skip_plot=False):
    path = Path(path)
    spec = importlib.util.spec_from_file_location(name, str(path))
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    if skip_plot:
        tree = ast.parse(path.read_text(encoding='utf-8-sig'), filename=str(path))
        tree.body = [n for n in tree.body if not (isinstance(n, ast.Import) and
                     any(a.name == 'matplotlib.pyplot' for a in n.names))]
        exec(compile(tree, str(path), 'exec'), module.__dict__)
    else:
        spec.loader.exec_module(module)
    return module


def reacr_modules(config):
    root = Path(config['paths']['reacr_source'])
    version = (root / 'VERSION').read_text().strip()
    if version != '3.1.0-reacr-rca':
        raise ValueError('Expected local REACR 3.1, received ' + version)
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    return root


def implementation_fingerprint(config):
    paths = list((ROOT / 'diagnosis').glob('*.py')) + [ROOT / 'configs/diagnosis.json']
    reacr = Path(config['paths']['reacr_source'])
    paths += list((reacr / 'models').glob('reacr_rca_*.py'))
    paths += [reacr / 'tools/convert_eadro_dynamic.py', reacr / 'tools/convert_d1_weighted_dynamic.py',
              Path(config['paths']['tgsphere_source']) / 'model_temporal_svdd_3.py']
    digest = hashlib.sha256()
    for path in sorted(paths):
        digest.update(str(path).encode())
        digest.update(path.read_bytes())
    digest.update(json.dumps(config, sort_keys=True).encode())
    return digest.hexdigest()
