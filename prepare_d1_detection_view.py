"""Recreate the train-fitted D1 amplitude feature view for CABL."""

import argparse
import pickle
from pathlib import Path

import numpy as np
from sklearn.ensemble import ExtraTreesClassifier

from dart.amplitude import amplitude_features
from dart.common import TUNED_BASELINE_CONFIG, read_config, save_json, verify_sources
from dart.detector import native


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=TUNED_BASELINE_CONFIG)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--anomaly-ratio', type=float, default=0.605)
    args = parser.parse_args()
    out, ratio = args.output, args.anomaly_ratio
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f'Choose an empty output directory: {out}')
    config = read_config(args.config)
    verify_sources(config)
    recipe = config['datasets']['D1']['detector']
    p = recipe['parameters']
    source = native(config)
    from strict_protocol import build_split_manifest, merge_source_chunks, sample_cabl_anomalies, select_chunks

    raw_left, raw_right = source.load_chunks(recipe['data'])
    manifest = build_split_manifest(raw_left, raw_right, recipe['dataset_name'], p['split_seed'])
    chunks, _ = merge_source_chunks(raw_left, raw_right)
    normal = select_chunks(chunks, manifest, 'train', label=0)
    anomaly_pool = select_chunks(chunks, manifest, 'train', label=1)
    anomaly, _ = sample_cabl_anomalies(anomaly_pool, len(normal), ratio, p['random_seed'])
    if not normal or not anomaly:
        raise ValueError('The D1 view requires both normal and anomalous training windows')
    data = list(normal.values()) + list(anomaly.values())
    X = np.stack([amplitude_features(x) for x in data])
    y = np.r_[np.zeros(len(normal), dtype=int), np.ones(len(anomaly), dtype=int)]
    variance = X.std(axis=0)
    correlation = np.corrcoef(X[:, variance > 0], rowvar=False)
    active = np.flatnonzero(variance > 0)
    ranker = ExtraTreesClassifier(n_estimators=200, min_samples_leaf=2, random_state=p['random_seed'])
    ranker.fit(X, y)
    importance = ranker.feature_importances_
    indices = []
    for location in np.argsort(-importance[active], kind='stable'):
        if all(abs(correlation[location, kept]) < .985 for kept in indices):
            indices.append(int(location))
        if len(indices) >= 64:
            break
    keep = active[indices]
    normal_X = X[:len(normal), keep]
    lower, center, upper = np.quantile(normal_X, [.1, .5, .9], axis=0)
    spread = upper - lower
    pooled_spread = np.quantile(X[:, keep], .9, axis=0) - np.quantile(X[:, keep], .1, axis=0)
    scale = np.maximum(spread, .05 * np.maximum(pooled_spread, 1e-7))
    meta = source.read_json(str(Path(recipe['data']) / 'metadata.json'))
    meta['metric_num'] += len(keep)
    meta['metric_names'] = [*meta['metric_names'], *[f'window_amplitude_{i}' for i in keep]]
    out.mkdir(parents=True, exist_ok=True)

    def view(row):
        data = row.copy()
        delta = (amplitude_features(row)[keep] - center) / scale
        features = np.asarray(np.sign(delta) * np.minimum(np.log1p(np.abs(delta)), 8) / 2, np.float32)
        dynamic = np.asarray(row['temporal_metrics'], dtype=np.float32)
        static = np.asarray(row['metrics'], dtype=np.float32)
        data['temporal_metrics'] = np.concatenate(
            [dynamic, np.broadcast_to(features.reshape(1, 1, -1, 1),
                                      (dynamic.shape[0], dynamic.shape[1], len(keep), dynamic.shape[-1]))], axis=2)
        data['metrics'] = np.concatenate(
            [static, np.broadcast_to(features.reshape(1, -1, 1),
                                     (static.shape[0], len(keep), static.shape[-1]))], axis=1)
        return data

    for file, records in [('chunk_train.pkl', raw_left), ('chunk_test.pkl', raw_right)]:
        transformed = {key: view(row) for key, row in records.items()}
        with (out / file).open('wb') as handle:
            pickle.dump(transformed, handle, protocol=pickle.HIGHEST_PROTOCOL)
        del transformed
    save_json(out / 'metadata.json', meta)
    save_json(out / 'fit_manifest.json', dict(train_sample_ids=[*normal, *anomaly],
                                              selected_features=keep.tolist(),
                                              train_split_manifest_sha256=manifest['manifest_sha256']))
    print(out, 'appended', len(keep), 'amplitude features')


if __name__ == '__main__':
    main()
