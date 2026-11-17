"""Selection tests: Top-1 priority and no replacement of original networks."""
import copy
import unittest

from refine_rca import choose, SEEDS, POLICIES


class SelectionTests(unittest.TestCase):
    def test_top1_precedes_combined_top3_top5(self):
        baseline = {'calibration': {'min_samples_leaf': 2}, 'neural_base_weight': .25}
        a = {'calibration': baseline['calibration'], 'neural_weight': .25, 'policy': 'reacr_seed0',
             'validation': {'A@1': .8, 'A@3': .8, 'A@5': .8}}
        b = copy.deepcopy(a)
        b['validation'] = {'A@1': .7, 'A@3': 1., 'A@5': 1.}
        self.assertIs(choose([a, b], baseline), a)

    def test_ties_prefer_original_sec_and_native_seed_zero(self):
        baseline = {'calibration': {'min_samples_leaf': 2}, 'neural_base_weight': .25}
        a = {'calibration': {'min_samples_leaf': 2}, 'neural_weight': .25, 'policy': 'reacr_seed0',
             'validation': {'A@1': .8, 'A@3': .9, 'A@5': 1.}}
        b = copy.deepcopy(a); b['calibration']['min_samples_leaf'] = 1
        c = copy.deepcopy(a); c['policy'] = 'reacr_mean5'
        self.assertIs(choose([c, b, a], baseline), a)

    def test_fixed_ensemble_has_no_best_test_seed_option(self):
        self.assertEqual(SEEDS, (0, 1, 2, 3, 4))
        self.assertNotIn('reacr_seed1', POLICIES)
        self.assertNotIn('reacr_seed4', POLICIES)


if __name__ == '__main__':
    unittest.main()
