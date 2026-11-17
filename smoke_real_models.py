"""Use the original local models and data in place; save JSON summaries only.

Random weights and synthetic threshold probes verify interfaces, never accuracy.
No checkpoint, graph cache, tensor dump or dataset is written.
"""
import argparse
import ast
import gc
import importlib.util
import json
import pickle
import sys
from pathlib import Path

import dgl
import numpy as np
import torch
import yaml

from audit_sources import session_for
from fusion_pipeline import Bucket, Decision, causal_history, route_alarms


def module_from_path(name, path, skip_unused_plot_import=False):
    spec = importlib.util.spec_from_file_location(name, str(path))
    module = importlib.util.module_from_spec(spec)
    if skip_unused_plot_import:
        # The existing RCA environment has no matplotlib. Remove just this
        # unused visualization import in memory; model classes stay unchanged.
        tree = ast.parse(path.read_text(encoding='utf-8-sig'), filename=str(path))
        tree.body = [node for node in tree.body if not (
            isinstance(node, ast.Import) and
            any(a.name == 'matplotlib.pyplot' for a in node.names))]
        exec(compile(tree, str(path), 'exec'), module.__dict__)
    else:
        spec.loader.exec_module(module)
    return module


def run_dataset(name, tg_root, chunk_root, reacr_root):
    sys.path.insert(0, str(tg_root))
    tg_model_module = module_from_path('tg_local_model', tg_root / 'model_temporal_svdd_3.py',
                                       skip_unused_plot_import=True)
    tg_data_module = module_from_path('tg_local_dataset', tg_root / 'temporal_dataset_3.py')
    sys.path.insert(0, str(reacr_root))
    from models.reacr_rca_dynamic_backbone import DynamicSpatialTemporalBackbone
    from models.reacr_rca_anomaly_head import MultiHeadAnomalyHead
    from models.reacr_rca_causal_head import RunInspiredCausalHead
    from models.reacr_rca_causal_ranker import CausalPropagationRanker
    from models.reacr_rca_trainer import DyCauRCAModel, PairwiseRankingLoss

    tg_meta = json.loads((chunk_root / name / 'metadata.json').read_text())
    re_meta = json.loads((reacr_root / 'data' / name / 'metadata.json').read_text())
    config = yaml.safe_load((reacr_root / 'config' / (name + '.yaml')).read_text(encoding='utf-8-sig'))
    bucket_seconds, nodes = re_meta['bucket_seconds'], re_meta['node_num']
    steps = config['data_settings']['window_size']
    bucket_payloads = []
    for split in ('train', 'test'):
        with (reacr_root / 'data' / name / 'samples' / (split + '_samples.pkl')).open('rb') as handle:
            samples = pickle.load(handle)
        for t, graph, features in samples:
            session = session_for(t, t + bucket_seconds, re_meta['session_audit'], bucket_seconds)
            if session is None:
                raise ValueError('unmapped REACR bucket')
            bucket_payloads.append(Bucket(session, t, t + bucket_seconds, (graph, features)))

    # Select two interface examples with enough history; no labels reach routing.
    selected = {}
    decisions = []
    wanted = {False, True}
    for split in ('train', 'test'):
        with (chunk_root / name / ('chunk_' + split + '.pkl')).open('rb') as handle:
            original_chunks = pickle.load(handle)
        for key, chunk in sorted(original_chunks.items(), key=lambda kv: kv[1]['window_end']):
            anomaly = chunk['culprit'] != -1
            if anomaly not in wanted:
                continue
            start = chunk['window_start'] - 28800
            end = chunk['window_end'] + 1 - 28800
            session = session_for(start, end, re_meta['session_audit'], bucket_seconds)
            history = causal_history(bucket_payloads, session, end, steps, bucket_seconds) if session else []
            if anomaly and history:
                signatures = {tuple(zip(*[v.tolist() for v in b.payload[0].edges()])) for b in history}
                if len(signatures) < 2:
                    continue
            if session and history:
                selected[key] = chunk
                decisions.append(Decision(key, session, start, end, end, 0))
                wanted.remove(anomaly)
            if not wanted:
                break
        del original_chunks
        gc.collect()
        if not wanted:
            break
    if len(selected) != 2:
        raise RuntimeError('need two real examples with complete historical coverage')

    # Preserve continuous log semantics explicitly; tiny Hawkes values remain
    # an upstream data-quality issue documented by the audit.
    dataset = tg_data_module.TemporalChunkDataset(
        selected, node_num=nodes, edges=tg_meta['edges'], time_steps=3,
        is_train=False, normal_only=False, augmentation=False,
        log_feature_type='hawkes_continuous')
    by_id = {key: dataset.graph_sequences[i] for i, key in enumerate(dataset.chunk_ids)}
    tg_model = tg_model_module.EnhancedTemporalSVDDModel(
        event_num=tg_meta['event_num'], metric_num=tg_meta['metric_num'],
        node_num=nodes, device=torch.device('cpu'), dropout=0,
        log_feature_type='hawkes_continuous', use_temporal_attention=True)
    tg_model.eval()
    tg_sequences = [dgl.batch([by_id[d.sample_id][t] for d in decisions]) for t in range(3)]
    tg_embeddings = tg_model(tg_sequences)
    labels = torch.tensor([int(selected[d.sample_id]['culprit'] != -1) for d in decisions])
    tg_loss, tg_loss_details = tg_model.loss_function(tg_embeddings, labels, use_contrastive=True)
    tg_loss.backward()
    tg_grad = float(tg_model.graph_model.metric_encoder[0].weight.grad.norm())
    tg_scores = tg_model.predict(tg_sequences).tolist()
    scored_decisions = [Decision(d.sample_id, d.session_id, d.start, d.end, d.available_at, float(score))
                        for d, score in zip(decisions, tg_scores)]

    model = DyCauRCAModel(
        DynamicSpatialTemporalBackbone(45, dropout=0, edge_feature_dim=5),
        MultiHeadAnomalyHead(64, 45),
        RunInspiredCausalHead(nodes, steps, max_lag=3, topology_mode='undirected', topology_weight_gamma=.25),
        CausalPropagationRanker(steps, dropout=0, ranker_mode='source_hypothesis'),
        observation_prior=config['model_param'].get('observation_prior'))
    model.eval()
    details = []
    def rank(window):
        graphs = [dgl.batch([b.payload[0]]) for b in window]
        features = torch.stack([b.payload[1] for b in window]).unsqueeze(0)
        with torch.no_grad():
            output = model(graphs, features)
        score = output['rank_output']['final_score'][0]
        tensors = [output['anomaly_output']['anomaly_score'], output['causal_output']['causal_matrix'], score]
        if not all(torch.isfinite(t).all().item() for t in tensors):
            raise ValueError('nonfinite original-model output')
        details.append({
            'feature_shape': list(features.shape),
            'node_anomaly_shape': list(output['anomaly_output']['anomaly_score'].shape),
            'relation_shape': list(output['causal_output']['causal_matrix'].shape),
            'lag_weights_shape': list(output['causal_output']['lag_weights'].shape),
            'rank_shape': list(score.shape),
            'topology_dynamic_nonzeros': int(torch.count_nonzero(output['backbone_output']['topology_output']['dynamic_features'])),
            'all_outputs_finite': True,
        })
        order = torch.argsort(score, descending=True).tolist()
        return [re_meta['service_names'][i] for i in order]

    # Thresholds below/above both scores exercise both branches deterministically.
    # These are explicit interface probes, not learned operational thresholds.
    lower = min(tg_scores) - 1.0
    upper = max(tg_scores) + 1.0
    routed = route_alarms(scored_decisions, bucket_payloads, lower, rank, steps, bucket_seconds)
    calls_before = len(details)
    suppressed = route_alarms(scored_decisions, bucket_payloads, upper, rank, steps, bucket_seconds)
    assert not suppressed and len(details) == calls_before
    assert len(routed) == 2 and all(d.status == 'ok' for d in routed)
    assert all(max(d.bucket_ends) <= d.alarm_at for d in routed)

    # A separate backward probe verifies trainability of local REACR modules.
    fault_decision = next(d for d in decisions if selected[d.sample_id]['culprit'] != -1)
    window = causal_history(bucket_payloads, fault_decision.session_id,
                            fault_decision.available_at, steps, bucket_seconds)
    output = model([dgl.batch([b.payload[0]]) for b in window],
                   torch.stack([b.payload[1] for b in window]).unsqueeze(0))
    label = torch.zeros(1, nodes)
    label[0, selected[fault_decision.sample_id]['culprit']] = 1
    # Use the neural rank for training; the configured observation prior is
    # retained for inference and reported in the summary.
    neural_score = output['rank_output'].get('model_score_before_observation_prior',
                                             output['rank_output']['final_score'])
    loss = PairwiseRankingLoss(margin=1)(neural_score, label)
    auxiliary = output['anomaly_output']['reconstruction_loss'] + output['anomaly_output']['forecast_loss']
    (loss + .01 * auxiliary).backward()
    re_grad = float(model.backbone.topology_encoder.dynamic_projection.weight.grad.norm())
    if not (isinstance(re_grad, float) and np.isfinite(re_grad) and re_grad > 0
            and np.isfinite(tg_grad) and tg_grad > 0):
        raise ValueError(f'expected finite nonzero gradients: TG={tg_grad}, RCA={re_grad}, details={details}')
    return {
        'purpose': 'random-weight interface and gradient smoke only; no performance estimate',
        'dataset_read_mode': 'original paths, no dataset copies',
        'tgsphere_log_feature_type': 'hawkes_continuous (explicit interface choice; Hawkes data not repaired)',
        'tgsphere_embedding_shape': list(tg_embeddings.shape),
        'tgsphere_scores': tg_scores, 'tgsphere_cabl_loss': tg_loss_details,
        'tgsphere_metric_encoder_grad_norm': tg_grad,
        'reacr_topology_dynamic_grad_norm': re_grad,
        'observation_prior_enabled': config['model_param']['observation_prior']['enabled'],
        'probe_thresholds': {'route_all': lower, 'route_none': upper},
        'routed_count': len(routed), 'suppressed_count': len(suppressed),
        'diagnoses': [{'sample_id': d.sample_id, 'alarm_at': d.alarm_at,
                       'diagnosis_at': d.diagnosis_at, 'status': d.status,
                       'history_ends': d.bucket_ends} for d in routed],
        'reacr_output_shapes': details,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--tgsphere-root', type=Path, default=Path('/home/wyq111/shiyan/Eadro/TGSphere-main_TCS_v1'))
    parser.add_argument('--chunk-root', type=Path, default=Path('/home/wyq111/shiyan/Eadro/codes/chunks'))
    parser.add_argument('--reacr-root', type=Path, default=Path('/home/wyq111/shiyan/DeepHunt/REACR-RCA'))
    parser.add_argument('--output', type=Path, default=Path('results/model_smoke.json'))
    args = parser.parse_args()
    torch.manual_seed(20261109)
    torch.set_num_threads(1)
    result = {'environment': {'torch': torch.__version__, 'dgl': dgl.__version__,
                              'python': sys.version.split()[0], 'device': 'cpu',
                              'unused_matplotlib_import_skipped_in_memory': True},
              'datasets': {name: run_dataset(name, args.tgsphere_root, args.chunk_root, args.reacr_root)
                           for name in ('SN', 'TT')}}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
