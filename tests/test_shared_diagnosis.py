import copy
import json
import tempfile
import unittest
from pathlib import Path

import dgl
import numpy as np
import torch

from diagnosis.data import Incident, Session, Telemetry, Normalizer, WindowDataset, label_window
from diagnosis.raw_sources import graph_trace_features, root_candidates
from diagnosis.runtime import canonical_dataset, read_config
from diagnosis.training import smoke_modules, train_two_stages, finite_loss, load_checkpoint


def fixture():
    sessions = []
    for j, split in enumerate(('train', 'validation', 'test')):
        times = list(range(j * 1000, j * 1000 + 400, 10))
        graphs = []
        features = []
        for i, t in enumerate(times):
            g = dgl.graph(([0], [1]), num_nodes=3)
            g.edata['weight'] = torch.tensor([float(i % 3 + 1)])
            g.edata['edge_attr'] = torch.tensor([[.7, .1, .5, .6, 0]])
            graphs.append(g)
            x = torch.tensor([[i % 5 / 10, .1, .2], [.1, i % 3 / 10, .1], [.2, .1, .3]])
            if 15 <= i < 25:
                x[0] += 3
            features.append(x)
        name = 'session' + str(j)
        event = Incident('event' + str(j), name, times[15], times[25], (0,))
        sessions.append(Session(name, split, times, graphs, torch.stack(features), [event]))
    return Telemetry('SN', ['a', 'b', 'c'], 10,
                     {'metric': [0], 'trace': [1], 'log': [2]}, sessions).validate()


class SharedDataTests(unittest.TestCase):
    def test_normalization_never_reads_validation_or_test(self):
        data = fixture()
        before = Normalizer.fit(data)
        data.sessions[-1].features[:] = 1e6
        data.sessions[1].features[:] = -1e6
        after = Normalizer.fit(data)
        self.assertTrue(torch.equal(before.mean, after.mean))
        self.assertTrue(torch.equal(before.scale, after.scale))
        self.assertEqual(before.training_buckets, 30)

    def test_windows_share_graph_objects_and_do_not_cross_sessions(self):
        data = fixture()
        windows = WindowDataset(data, Normalizer.fit(data), 3, 'train', labels=None)
        row = windows[0]
        self.assertIs(row['graphs'][0], data.sessions[0].graphs[0])
        self.assertEqual(row['end'], 30)
        self.assertEqual(row['session_id'], 'session0')
        self.assertEqual(len(windows), 38)

    def test_excluded_annotations_are_not_normals(self):
        data = fixture()
        s = data.sessions[0]
        s.incidents[0].eligible = False
        self.assertEqual(label_window(s, 150, 160), (None, ()))
        normalizer = Normalizer.fit(data)
        self.assertEqual(normalizer.training_buckets, 30)

    def test_endpoint_label_and_clean_training_context(self):
        data = fixture(); norm = Normalizer.fit(data)
        eval_windows = WindowDataset(data, norm, 3, 'train', labels=(0,))
        clean = WindowDataset(data, norm, 3, 'train', labels=(0,), clean_normal=True)
        # Recovery buckets remain in evaluation; clean SVDD normals exclude
        # windows that still contain fault observations in their history.
        self.assertGreater(len(eval_windows), len(clean))

    def test_candidate_bag_boundary_and_exact_match(self):
        nodes = ['payment-0', 'payment-1', 'payment2-0']
        self.assertEqual(root_candidates('payment', nodes), (0, 1))
        self.assertEqual(root_candidates('payment-1', nodes), (1,))

    def test_d3_alias_is_d1(self):
        self.assertEqual(canonical_dataset('d3'), 'D1')

    def test_trace_aggregation_excludes_deployment_and_self(self):
        g = dgl.graph(([0, 0, 1], [1, 2, 1]), num_nodes=3)
        g.edata['weight'] = torch.tensor([4., 100., 100.])
        g.edata['edge_attr'] = torch.tensor([
            [np.log1p(4), 0, np.log1p(10), np.log1p(20), .25, 1, 0, 0],
            [0, 0, 0, 0, 0, 0, 1, 0], [0, 0, 0, 0, 0, 0, 0, 1]], dtype=torch.float32)
        x = graph_trace_features(g, 60)
        self.assertAlmostEqual(float(x[0, 0]), np.log1p(4), places=5)
        self.assertAlmostEqual(float(x[1, 1]), np.log1p(4), places=5)
        self.assertAlmostEqual(float(x[0, 6]), .25, places=5)
        self.assertEqual(float(x[2, 9]), 0)

    def test_duplicate_session_or_missing_bucket_is_rejected(self):
        data = fixture(); data.sessions[1].session_id = 'session0'
        with self.assertRaises(ValueError): data.validate()
        data = fixture(); data.sessions[0].times[3] += 1
        with self.assertRaises(ValueError): data.validate()


class ModelIntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_two_native_models_optimize_without_mutating_observed_graphs(self):
        torch.manual_seed(42)
        data = fixture(); cfg = read_config()
        before = dict(data.sessions[0].graphs[0].ndata)
        result = smoke_modules(cfg, data, Normalizer.fit(data))
        self.assertGreater(result['detector_gradient_norm'], 0)
        self.assertGreater(result['localizer_gradient_norm'], 0)
        self.assertTrue(result['history_completed_before_alarm'])
        self.assertEqual(dict(data.sessions[0].graphs[0].ndata), before)

    def test_full_training_checkpoint_and_final_test_replay(self):
        torch.manual_seed(123)
        cfg = read_config(); cfg['training']['epochs'] = 1
        data = fixture(); norm = Normalizer.fit(data)
        with tempfile.TemporaryDirectory() as directory:
            train_two_stages(cfg, data, norm, directory)
            result = json.loads((Path(directory) / 'test_evaluation.json').read_text())
            checkpoint = torch.load(Path(directory) / 'two_stage.pt', map_location='cpu')
            self.assertEqual(result['e2e']['eligible_fault_count'], 1)
            self.assertIn('threshold', checkpoint)
            self.assertEqual(checkpoint['normalizer']['training_buckets'], 30)
            self.assertEqual(checkpoint['model']['name'], 'DART')
            self.assertTrue(result['checkpoint_reload_verified'])
            self.assertTrue(result['e2e']['history_completed_before_diagnosis'])
            self.assertEqual(json.loads((Path(directory) / 'run_status.json').read_text())['status'], 'complete')
            records = [json.loads(line) for line in (Path(directory) / 'case_results.jsonl').read_text().splitlines()]
            self.assertEqual(len(records), 1)
            rows = (Path(directory) / 'detection_stream.csv').read_text().splitlines()
            self.assertGreater(len(rows), 2)
            restored_detector, _, restored_norm, threshold = load_checkpoint(Path(directory) / 'two_stage.pt', data)
            self.assertEqual(threshold, checkpoint['threshold'])
            self.assertTrue(torch.equal(restored_norm.mean, norm.mean))
            selection = json.loads((Path(directory) / 'cabl_selection.json').read_text())
            self.assertTrue(all(x.startswith('session0:') for x in selection['anomaly_sample_ids']))

    def test_nonfinite_loss_is_rejected_before_optimizer_update(self):
        with self.assertRaises(ValueError):
            finite_loss(torch.tensor(float('inf')), 'detector')


if __name__ == '__main__':
    unittest.main()
