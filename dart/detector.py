"""Thin adapter: native chunks, model, CABL, training and threshold functions.

Run in its own process: TGSphere's `utils.py` and REACR's `utils` package have
the same import name. No graph features or network layers are replaced here.
"""
import inspect
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from .common import check_checkpoint, fingerprint, save_json, load_torch_checkpoint


def native(config):
    root = Path(config['paths']['tgsphere_source'])
    sys.path.insert(0, str(root))
    import main_temporal_svdd_strict as source
    return source


def arguments(source, recipe, device, epochs=None):
    data = recipe.get('cabl_data', recipe['data'])
    previous = sys.argv
    try:
        sys.argv = ['dart-tgsphere', '--data', data]
        defaults = source.parse_args()
    finally:
        sys.argv = previous
    # Only options supported by the original parser are imported from the
    # frozen native run. Metrics/provenance entries are never model inputs.
    for key, value in recipe['parameters'].items():
        if hasattr(defaults, key):
            setattr(defaults, key, value)
    defaults.data = data
    defaults.dataset_name = recipe['dataset_name']
    defaults.gpu = device.startswith('cuda')
    if epochs is not None:
        defaults.epochs = epochs
    return defaults


def build_model(source, args, metadata, device):
    values = vars(args).copy()
    values.update(event_num=metadata['event_num'], metric_num=metadata.get('metric_num', 7),
                  node_num=metadata['node_num'], device=torch.device(device),
                  chunk_lenth=metadata.get('chunk_lenth', 60),
                  log_feature_type=metadata.get('log_feature_type', 'event_ids'))
    keys = inspect.signature(source.TemporalSVDDModel.__init__).parameters
    return source.TemporalSVDDModel(**{k: values[k] for k in keys if k != 'self' and k in values}).to(device)


def restore(source, config, name, path, device='cpu'):
    checkpoint = load_torch_checkpoint(path)
    check_checkpoint(checkpoint, config, name, 'detector')
    args = SimpleNamespace(**checkpoint['arguments'])
    model = build_model(source, args, checkpoint['metadata'], device)
    model.load_state_dict(checkpoint['model_state'])
    model.eval()
    return model, checkpoint


def _take(chunks, limit):
    return chunks if limit is None else dict(list(chunks.items())[:limit])


def run(config, name, command, output, device='cpu', epochs=None):
    source = native(config)
    from strict_protocol import (build_split_manifest, merge_source_chunks, select_chunks,
                                 sample_cabl_anomalies, assert_cabl_is_train_only, manifest_summary)
    recipe = config['datasets'][name]['detector']
    threshold_normal_source = recipe.get('threshold_normal_source', 'training')
    args = arguments(source, recipe, device, 1 if command == 'smoke' else epochs)
    source.seed_everything(args.random_seed)
    source.dgl.seed(args.random_seed)
    source.dgl.random.seed(args.random_seed)
    metadata = source.read_json(str(Path(args.data) / 'metadata.json'))
    original_train, original_test = source.load_chunks(args.data)
    manifest = build_split_manifest(original_train, original_test, args.dataset_name, args.split_seed)
    all_chunks, _ = merge_source_chunks(original_train, original_test)
    del original_train, original_test
    if metadata.get('log_feature_type') != 'hawkes_continuous':
        raise ValueError('Expected the original continuous-Hawkes preprocessing, not bucket log counts')
    normal = select_chunks(all_chunks, manifest, 'train', label=0)
    anomaly_pool = select_chunks(all_chunks, manifest, 'train', label=1)
    anomalies, sampled = sample_cabl_anomalies(anomaly_pool, len(normal), args.anomaly_ratio, args.random_seed)
    assert_cabl_is_train_only(sampled, manifest)
    summary = {'implementation': 'native TGSphere; no feature/layer replacement',
               'data_path': args.data, 'split_summary': manifest_summary(manifest),
               'node_num': metadata['node_num'], 'metric_num': metadata.get('metric_num', 7),
               'native_constructor_chunk_length': metadata.get('chunk_lenth', 60),
               'observed_window_lengths_seconds': sorted({row['window_end'] - row['window_start'] + 1
                                                          for row in manifest['records']}),
               'contrastive_mode': args.contrastive_mode, 'sampled_training_anomaly_ids': sampled,
               'threshold_percentile': args.threshold_percentile,
               'threshold_normal_source': threshold_normal_source,
               'test_data_used_for_smoke': False, 'command': command}
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    save_json(output / 'split_manifest.json', manifest)
    if command == 'prepare':
        save_json(output / 'preparation.json', summary)
        return summary
    limit = 8 if command == 'smoke' else None
    normal = _take(normal, limit)
    anomalies = _take(anomalies, limit)
    make = lambda chunks, train=False, only=None: source.make_temporal_dataset(
        chunks, metadata, args, is_train=train, normal_only=only)
    normal_aug = make(normal, True, True)
    anomaly_aug = make(anomalies, True, False)
    normal_eval = make(normal)
    # Reject fallback to repeated static vectors. This is what v0.1 lost.
    for dataset in (normal_aug, anomaly_aug, normal_eval):
        if not dataset.has_temporal_features or not dataset.has_dynamic_graph:
            raise ValueError('Native temporal features and observed dependency graphs are required')
    mixed = source.MixedTrainingDataset(normal_aug, anomaly_aug)
    train_loader = source.make_loader(mixed, args, shuffle=True, balanced=args.balanced_training_batches)
    normal_loader = source.make_loader(normal_eval, args)
    val_anomaly = make(_take(select_chunks(all_chunks, manifest, 'validation', label=1), limit))
    val_anomaly_loader = source.make_loader(val_anomaly, args)
    normal_references = {'training': normal_loader}
    if 'validation' in (args.selection_normal_source, threshold_normal_source):
        val_normal = make(_take(select_chunks(all_chunks, manifest, 'validation', label=0), limit))
        normal_references['validation'] = source.make_loader(val_normal, args)
    reference_loader = normal_references[args.selection_normal_source]
    # Match the original re-seeding immediately before construction.
    source.seed_everything(args.initialization_seed)
    source.dgl.seed(args.initialization_seed)
    source.dgl.random.seed(args.initialization_seed)
    model = build_model(source, args, metadata, device)
    source.initialize_center(model, normal_loader)
    graphs, _ = next(iter(normal_loader))
    summary['native_input_shapes'] = {key: list(value.shape) for key, value in graphs[0].ndata.items()
                                      if key in ('logs', 'metrics', 'traces')}
    summary['conv_kernels'] = [list(layer.kernel_size) for layer in model.graph_model.modules()
                               if isinstance(layer, torch.nn.Conv1d)]
    selection = source.train_validation_selected_model(model, train_loader, reference_loader,
                                                        val_anomaly_loader, args, str(output))
    if threshold_normal_source == 'validation':
        reference_scores, labels = source.collect_scores(model, normal_references['validation'])
        if not len(reference_scores) or np.any(labels != 0):
            raise ValueError('Validation threshold requires normal validation windows')
        threshold = float(np.percentile(reference_scores, args.threshold_percentile))
    else:
        threshold, _ = source.training_normal_threshold(model, normal_loader, args.threshold_percentile)
    model.set_threshold(threshold)
    checkpoint = {'schema_version': 'dart-native-v2', 'dataset': name, 'stage': 'detector',
                  'config_sha256': fingerprint(config), 'arguments': vars(args),
                  'metadata': metadata, 'model_state': model.state_dict(), 'threshold': threshold,
                  'threshold_normal_source': threshold_normal_source, 'training_mode': command, 'selection': selection}
    path = output / 'detector.pt'
    torch.save(checkpoint, path)
    restored, _ = restore(source, config, name, path, device)
    with torch.no_grad():
        moved = [g.to(device) for g in graphs]
        model.eval()
        torch.testing.assert_close(model.predict(moved), restored.predict(moved), rtol=0, atol=0)
    summary.update(selection=selection, threshold=threshold, checkpoint_reload_equal=True,
                   epochs=args.epochs, smoke_subset_per_pool=limit, checkpoint=str(path))
    if command == 'train':
        # Construct test inputs only after selection and threshold are frozen.
        test_chunks = select_chunks(all_chunks, manifest, 'test')
        test = make(test_chunks)
        metrics, scores, labels, predictions = source.evaluate_fixed_threshold(
            restored, source.make_loader(test, args), threshold)
        source.write_predictions(str(output / 'test_predictions.csv'), test.chunk_ids,
                                 labels, scores, predictions, test_chunks)
        summary['test_metrics'] = metrics
    save_json(output / 'result.json', summary)
    return summary
