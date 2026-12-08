"""Load a locked RCA refinement for diagnosis without incident labels."""
import json
from pathlib import Path

import numpy as np
import torch

from dart.common import read_config, verify_sources, matches_fingerprint
from dart.localizer import native, data_config
from refine_rca import model, sha, SEEDS
import refine_rca


class RefinedLocalizer:
    def __init__(self, manifest, device='cpu', config=None):
        self.manifest = Path(manifest)
        self.lock = json.loads(self.manifest.read_text())
        self.config = config or read_config()
        verify_sources(self.config)
        if not matches_fingerprint(self.config, self.lock['source_fingerprint']):
            raise ValueError('RCA manifest recipe/source lock differs from current configuration')
        assert self.lock['refinement_code_sha256'] == sha(refine_rca.__file__)
        native(self.config)
        from utils.public_functions import load_init
        from models.reacr_rca_statistical_calibrator import StatisticalEvidenceCalibrator
        self.device = device
        recipe = self.config['datasets'][self.lock['dataset']]['localizer']
        cfg = data_config(recipe, self.config['paths']['reacr_source'])
        nodes, _, _ = load_init(cfg['path']['graph_dir'])
        self.node_names = [n for n, i in sorted(nodes.items(), key=lambda item: item[1])]
        self.steps = cfg['data_settings']['window_size']
        self.width = cfg['model_param']['in_dim']
        self.policy = self.lock['selected']['policy']
        kinds = [f'reacr_seed{s}' for s in SEEDS] if self.policy == 'reacr_mean5' else [self.policy]
        self.models = []
        for kind in kinds:
            path = Path(self.lock['model_paths'][kind])
            if sha(path) != self.lock['model_sha256'][kind]:
                raise ValueError('Checkpoint differs from selected model: ' + str(path))
            self.models.append(model(self.config, self.lock['dataset'], kind, path, cfg,
                                     len(self.node_names), device))
        sec = self.manifest.parent / 'sec.pkl'
        if sha(sec) != self.lock['sec_sha256']:
            raise ValueError('SEC differs from the locked calibration')
        self.sec = StatisticalEvidenceCalibrator.load(sec)

    def score(self, graphs, features):
        from models.reacr_rca_statistical_calibrator import standardize_case_scores, fuse_case_scores
        if features.ndim != 4 or tuple(features.shape[1:]) != (self.steps, len(self.node_names), self.width):
            raise ValueError('Expected original REACR [batch,window,nodes,features] layout')
        if len(graphs) != self.steps:
            raise ValueError('Graph time axis differs from feature time axis')
        cpu_features = features.detach().float().cpu()
        values = cpu_features.to(self.device)
        moved = [g.to(self.device) for g in graphs]
        neural = []
        with torch.no_grad():
            for network in self.models:
                network.eval()
                neural.append(network(moved, values)['rank_output']['final_score'].cpu().numpy())
        base = (np.mean([standardize_case_scores(x) for x in neural], axis=0)
                if self.policy == 'reacr_mean5' else neural[0])
        scores = fuse_case_scores(base, self.sec.predict(cpu_features), self.lock['selected']['neural_weight'])
        if not np.isfinite(scores).all():
            raise ValueError('Nonfinite fused RCA scores')
        return torch.as_tensor(scores, dtype=torch.float32)

    def rank(self, graphs, features, topk=5):
        order = self.score(graphs, features).argsort(dim=1, descending=True)
        return [[self.node_names[i] for i in row[:topk].tolist()] for row in order]
