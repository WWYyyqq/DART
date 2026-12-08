"""D1 amplitude detector based on the locked TGSphere Extra Trees experiment.

The classifier uses the original per-window telemetry, independently of the
neural detector and the root-cause labels consumed by REACR.
"""

import os
import tempfile

import joblib
import numpy as np
from sklearn import metrics
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.model_selection import StratifiedGroupKFold, cross_val_predict

from .common import check_checkpoint, fingerprint, save_json

CHECKPOINT = 'detector.joblib'
SEEDS = (42, 43, 44, 45, 46)
SELECTION_SEED = 20260814
MODEL_PARAMS = dict(n_estimators=500, min_samples_leaf=2, max_features=0.7,
                    class_weight='balanced')


def _statistics(values):
    stats = [
        values.mean(), values.std(), values.min(), values.max(),
        np.median(values), np.quantile(values, .90), np.quantile(values, .95),
        np.quantile(values, .99), np.mean(values != 0),
    ]
    for step in values:
        stats.extend([
            step.mean(), step.std(), step.min(), step.max(),
            np.quantile(step, .90), np.quantile(step, .99), np.mean(step != 0),
        ])
    return stats


def amplitude_features(chunk):
    """Use the same feature order as the TGSphere D1 amplitude experiment."""
    logs = np.asarray(chunk['temporal_logs'], dtype=np.float32)
    metrics_ = np.asarray(chunk['temporal_metrics'], dtype=np.float32)
    traces = np.asarray(chunk['temporal_traces'], dtype=np.float32)
    graphs = np.asarray(chunk['dependency_graphs'], dtype=np.float32)
    stats = _statistics(logs)
    for channel in range(logs.shape[-1]):
        stats.extend(_statistics(logs[:, :, [channel]]))
    stats.extend(_statistics(metrics_))
    for channel in range(metrics_.shape[2]):
        stats.extend(_statistics(metrics_[:, :, channel, :]))
    stats.extend(_statistics(traces))
    for channel in range(traces.shape[-1]):
        stats.extend(_statistics(traces[:, :, :, channel]))
    stats.extend(_statistics(graphs))
    return np.nan_to_num(np.asarray(stats, dtype=np.float32))


def _matrix(chunks):
    return np.stack([amplitude_features(chunk) for chunk in chunks])


def _choose_threshold(labels, scores):
    def validation_key(threshold):
        predictions = scores >= threshold
        return (metrics.f1_score(labels, predictions, zero_division=0),
                metrics.recall_score(labels, predictions, zero_division=0),
                metrics.precision_score(labels, predictions, zero_division=0),
                -float(threshold))

    return float(max(np.unique(scores), key=validation_key))


def _test_metrics(labels, scores, threshold):
    if np.unique(labels).size != 2:
        raise ValueError('D1 metrics require normal and anomalous windows')
    predictions = scores >= threshold
    tn, fp, fn, tp = metrics.confusion_matrix(labels, predictions, labels=[0, 1]).ravel()
    precision, recall, _ = metrics.precision_recall_curve(labels, scores)
    return {
        'Accuracy': metrics.accuracy_score(labels, predictions),
        'Precision': metrics.precision_score(labels, predictions, zero_division=0),
        'Recall': metrics.recall_score(labels, predictions, zero_division=0),
        'F1_Score': metrics.f1_score(labels, predictions, zero_division=0),
        'Specificity': float(tn / (tn + fp)),
        'ROC_AUC': metrics.roc_auc_score(labels, scores),
        'PR_AUC': metrics.auc(recall, precision),
        'AP': metrics.average_precision_score(labels, scores),
        'Threshold': threshold,
        'TN': int(tn), 'FP': int(fp), 'FN': int(fn), 'TP': int(tp),
    }


def _build_model(seed):
    return ExtraTreesClassifier(**MODEL_PARAMS, random_state=seed, n_jobs=1)


def restore(path, config):
    """Read a trusted DART amplitude checkpoint from a completed run."""
    state = joblib.load(path)
    check_checkpoint(state, config, 'D1', 'detector')
    if state.get('backend') != 'amplitude' or state['seeds'] not in (SEEDS, SEEDS[:1]):
        raise ValueError('Invalid D1 amplitude checkpoint')
    if (len(state['models']) != len(state['seeds'])
            or any(model.n_features_in_ != state['feature_count'] for model in state['models'])
            or not np.isfinite(state['threshold']) or not 0 <= state['threshold'] <= 1):
        raise ValueError('Inconsistent D1 amplitude models or threshold')
    return state


def _member_scores(state, features):
    if features.shape[1] != state['feature_count']:
        raise ValueError('Window features do not match the fitted D1 amplitude layout')
    return np.stack([model.predict_proba(features)[:, 1] for model in state['models']])


def predict_scores(state, chunks):
    """Score original preprocessed D1 windows without requiring labels."""
    return _member_scores(state, _matrix(chunks)).mean(axis=0)


def run(config, command, output):
    from .detector import native

    source = native(config)
    from strict_protocol import build_split_manifest, manifest_summary, merge_source_chunks

    recipe = config['datasets']['D1']['detector']
    metadata = source.read_json(os.path.join(recipe['data'], 'metadata.json'))
    if metadata.get('log_feature_type') != 'hawkes_continuous':
        raise ValueError('Expected the original continuous-Hawkes D1 data')
    original_train, original_test = source.load_chunks(recipe['data'])
    manifest = build_split_manifest(original_train, original_test, recipe['dataset_name'],
                                    recipe['parameters']['split_seed'])
    chunks, _ = merge_source_chunks(original_train, original_test)
    del original_train, original_test
    save_json(output / 'split_manifest.json', manifest)

    summary = {
        'implementation': 'TGSphere D1 amplitude statistics and Extra Trees',
        'detector_backend': 'amplitude',
        'device': 'cpu',
        'data_path': recipe['data'],
        'split_summary': manifest_summary(manifest),
        'split_manifest_sha256': manifest['manifest_sha256'],
        'command': command,
    }
    if command == 'prepare':
        save_json(output / 'preparation.json', summary)
        return summary

    records = sorted(manifest['records'], key=lambda row: row['sample_id'])
    if command == 'smoke':
        train_rows = [row for row in records if row['split'] == 'train']
        development = [row for row in train_rows if row['label'] == 0][:8]
        development += [row for row in train_rows if row['label'] == 1][:8]
    else:
        development = [row for row in records if row['split'] in ('train', 'validation')]
    features = _matrix(chunks[row['sample_id']] for row in development)
    labels = np.array([row['label'] for row in development])
    if np.unique(labels).size != 2:
        raise ValueError('D1 amplitude fitting requires normal and anomalous windows')

    seeds = SEEDS
    if command == 'smoke':
        threshold = .5
        seeds = SEEDS[:1]
        summary['selection'] = {'method': 'fixed threshold for smoke test'}
    else:
        groups = np.array([row['group_id'] for row in development])
        cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SELECTION_SEED)
        oof = cross_val_predict(_build_model(SELECTION_SEED), features, labels, groups=groups,
                                cv=cv, method='predict_proba', n_jobs=1)[:, 1]
        threshold = _choose_threshold(labels, oof)
        selection = {
            'method': 'five-fold stratified grouped out-of-fold on train and validation',
            'model_parameters': MODEL_PARAMS,
            'selection_seed': SELECTION_SEED,
            'member_seeds': seeds,
            'development_samples': len(labels),
            'development_anomalies': int(labels.sum()),
            'development_groups': len(np.unique(groups)),
            'development_sample_ids': [row['sample_id'] for row in development],
            'split_manifest_sha256': manifest['manifest_sha256'],
            'feature_count': features.shape[1],
            'threshold': threshold,
            'oof_metrics': _test_metrics(labels, oof, threshold),
        }
        save_json(output / 'selection_record.json', selection)
        summary['selection'] = selection

    state = {
        'schema_version': 'dart-native-v2', 'dataset': 'D1', 'stage': 'detector',
        'backend': 'amplitude', 'config_sha256': fingerprint(config),
        'feature_count': features.shape[1], 'seeds': seeds, 'threshold': threshold,
        'models': [_build_model(seed).fit(features, labels) for seed in seeds],
    }
    path = output / CHECKPOINT
    with tempfile.TemporaryDirectory(dir=output) as scratch:
        temporary = os.path.join(scratch, CHECKPOINT)
        joblib.dump(state, temporary)
        os.link(temporary, path)
    restored = restore(path, config)
    np.testing.assert_array_equal(_member_scores(state, features[:8]),
                                  _member_scores(restored, features[:8]))
    summary.update(threshold=threshold, feature_count=features.shape[1],
                   checkpoint_reload_equal=True, checkpoint=str(path))

    if command == 'train':
        test = [row for row in records if row['split'] == 'test']
        sample_ids = [row['sample_id'] for row in test]
        test_features = _matrix(chunks[sample_id] for sample_id in sample_ids)
        test_labels = np.array([row['label'] for row in test])
        member_scores = _member_scores(restored, test_features)
        scores = member_scores.mean(axis=0)
        summary['test_metrics'] = _test_metrics(test_labels, scores, threshold)
        summary['member_test_metrics'] = [
            dict(seed=seed, **_test_metrics(test_labels, member, threshold))
            for seed, member in zip(seeds, member_scores)
        ]
        source.write_predictions(str(output / 'test_predictions.csv'), sample_ids, test_labels,
                                 scores, (scores >= threshold).astype(int), chunks)
    save_json(output / 'result.json', summary)
    return summary
