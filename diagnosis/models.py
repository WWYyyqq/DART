"""Reuse TGSphere and REACR implementations, with explicit input adaptation."""
from pathlib import Path
import sys

import torch
from torch import nn

from .runtime import module_at, reacr_modules


class TGSphereDetector(nn.Module):
    """Existing graph/GGNN/pooling/SVDD/CABL with per-bucket feature inputs.

    Raw counts are continuous. There is one observation vector per bucket, so
    native within-bucket convolutions become 1x1 convolutions. Across-bucket
    modeling remains the original GGNN and temporal attention.
    """
    def __init__(self, config, data, device='cpu'):
        super().__init__()
        root = Path(config['paths']['tgsphere_source'])
        if str(root) not in sys.path:
            sys.path.insert(0, str(root))
        source = module_at('diagnosis_native_tgsphere', root / 'model_temporal_svdd_3.py', skip_plot=True)
        self.modalities = data.modalities
        self.native = source.EnhancedTemporalSVDDModel(
            event_num=len(data.modalities['log']), metric_num=len(data.modalities['metric']),
            node_num=len(data.nodes), device=torch.device(device),
            log_feature_type='hawkes_continuous', use_temporal_attention=True,
            ggnn_message_norm='mean', ggnn_zero_degree_residual=True,
            contrastive_mode='sample_joint')
        # Generalize the native trace channel count; all modalities retain their
        # actual dimension instead of truncating trace statistics to two fields.
        for name, channels in [('metric_encoder', len(data.modalities['metric'])),
                               ('trace_encoder', len(data.modalities['trace']))]:
            encoder = getattr(self.native.graph_model, name)
            first = True
            for i, layer in enumerate(encoder):
                if isinstance(layer, nn.Conv1d):
                    encoder[i] = nn.Conv1d(channels if first else layer.in_channels,
                                           layer.out_channels, kernel_size=1)
                    first = False
        self.to(device)

    def adapted_graphs(self, graphs, features):
        batch, steps, nodes, width = features.shape
        if len(graphs) != steps:
            raise ValueError('detector graph/feature time mismatch')
        result = []
        for t, graph in enumerate(graphs):
            x = features[:, t].reshape(batch * nodes, width)
            g = graph.local_var()
            g.ndata['logs'] = x[:, self.modalities['log']]
            g.ndata['metrics'] = x[:, self.modalities['metric']].unsqueeze(1)
            g.ndata['traces'] = x[:, self.modalities['trace']].unsqueeze(1)
            result.append(g)
        return result

    def forward(self, graphs, features):
        return self.native(self.adapted_graphs(graphs, features))

    def score(self, graphs, features):
        embeddings = self(graphs, features)
        return (embeddings - self.native.center).square().sum(dim=1).clamp_min(0).sqrt()

    def cabl_loss(self, graphs, features, labels, config):
        embeddings = self(graphs, features)
        return self.native.loss_function(
            embeddings, labels, use_contrastive=True,
            contrastive_weight=config['training']['cabl_weight'],
            margin=config['training']['cabl_margin'])


def build_localizer(config, data, device='cpu'):
    reacr_modules(config)
    from models.reacr_rca_dynamic_backbone import DynamicSpatialTemporalBackbone
    from models.reacr_rca_anomaly_head import MultiHeadAnomalyHead
    from models.reacr_rca_causal_head import RunInspiredCausalHead
    from models.reacr_rca_causal_ranker import CausalPropagationRanker
    from models.reacr_rca_modality_gate import ModalityReliabilityGate
    from models.reacr_rca_trainer import DyCauRCAModel
    width = data.sessions[0].features.shape[-1]
    steps = config['datasets'][data.name]['localization_steps']
    edge_dim = data.sessions[0].graphs[0].edata['edge_attr'].shape[-1]
    gate = ModalityReliabilityGate(
        {k: len(v) for k, v in data.modalities.items()}, modality_indices=data.modalities,
        output_dim=width, fusion_mode='raw_residual', residual_alpha=.2)
    return DyCauRCAModel(
        DynamicSpatialTemporalBackbone(width, edge_feature_dim=edge_dim),
        MultiHeadAnomalyHead(64, width),
        RunInspiredCausalHead(len(data.nodes), steps, max_lag=3,
                             topology_mode='undirected', topology_weight_gamma=.25),
        CausalPropagationRanker(steps, ranker_mode='source_hypothesis'),
        modality_gate=gate,
        # Historical hand-tuned observation/statistical priors require new
        # validation on the shared split, so the new baseline uses neural ranks.
        observation_prior=None).to(device)


def localizer_loss(config, output, labels, normal_output):
    from models.reacr_rca_trainer import (PairwiseRankingLoss, root_symptom_loss,
                                          counterfactual_loss, normal_dynamics_auxiliary_loss)
    rank = output['rank_output']
    ranking = PairwiseRankingLoss()(rank['final_score'], labels)
    roles = root_symptom_loss(rank, labels)
    explanation = counterfactual_loss(rank, labels)
    auxiliary, _, _ = normal_dynamics_auxiliary_loss(normal_output)
    loss = (ranking + config['training']['explanation_loss_weight'] * (roles + explanation)
            + config['training']['normal_auxiliary_weight'] * auxiliary)
    return loss, {'ranking': float(ranking.detach()), 'roles': float(roles.detach()),
                  'source_explanation': float(explanation.detach()), 'normal_dynamics': float(auxiliary.detach())}
