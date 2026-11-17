"""Temporal-leakage and denominator checks for the newly introduced interface."""
import unittest
from fusion_pipeline import Bucket, Decision, Fault, causal_history, evaluate_first_alarm, route_alarms


class RoutingTests(unittest.TestCase):
    def setUp(self):
        self.buckets = [Bucket('a', t, t + 10, t) for t in range(0, 100, 10)]

    def test_bucket_start_is_not_availability(self):
        history = causal_history(self.buckets, 'a', 35, 3, 10)
        self.assertEqual([b.end for b in history], [10, 20, 30])

    def test_no_cross_session_and_no_padding(self):
        other = [Bucket('b', -30, -20), Bucket('b', -20, -10)]
        self.assertEqual(causal_history(self.buckets + other, 'a', 20, 3, 10), [])

    def test_missing_bucket_and_stale_history_rejected(self):
        self.assertEqual(causal_history([self.buckets[i] for i in (0, 1, 3)], 'a', 40, 3, 10), [])
        self.assertEqual(causal_history(self.buckets[:3], 'a', 45, 3, 10), [])
        self.assertEqual(causal_history(self.buckets[:3], 'a', 40, 3, 10), [])

    def test_threshold_routes_and_wait_is_charged(self):
        calls = []
        def rank(window):
            calls.append([b.end for b in window])
            return ['root', 'response']
        decisions = [Decision('low', 'a', 0, 30, 30, .1),
                     Decision('high', 'a', 5, 35, 35, .9)]
        result = route_alarms(decisions, self.buckets, .5, rank, 3, 10, wait_steps=1)
        self.assertEqual(calls, [[20, 30, 40]])
        self.assertEqual(result[0].alarm_at, 35)
        self.assertEqual(result[0].diagnosis_at, 40)

    def test_missed_and_failed_diagnosis_stay_in_denominator(self):
        decisions = [Decision('early', 'a', 0, 10, 10, 1),
                     Decision('ok', 'a', 10, 40, 40, 1),
                     Decision('false', 'a', 60, 90, 90, 1)]
        result = route_alarms(decisions, self.buckets, .5, lambda _: ['r', 'x'], 3, 10)
        faults = [Fault('1', 'a', 5, 20, ('r',)), Fault('2', 'a', 35, 50, ('r',)),
                  Fault('3', 'a', 55, 65, ('r',))]
        metrics = evaluate_first_alarm(faults, result)
        self.assertEqual(metrics['detection_recall'], 2 / 3)
        self.assertEqual(metrics['e2e_success']['1'], 1 / 3)
        self.assertEqual(metrics['conditional_topk_among_detected']['1'], 1 / 2)
        self.assertEqual(metrics['unmatched_alarm_count'], 1)

    def test_runtime_never_receives_faults_and_counts_bag_any_hit(self):
        result = route_alarms([Decision('d', 'a', 10, 40, 40, .5)], self.buckets,
                              .5, lambda _: ['replica2', 'symptom'], 3, 10)
        metrics = evaluate_first_alarm([Fault('f', 'a', 30, 50, ('replica1', 'replica2'))], result)
        self.assertEqual(metrics['e2e_success']['1'], 1)

    def test_decision_cannot_use_unfinished_detector_window(self):
        with self.assertRaises(ValueError):
            route_alarms([Decision('bad', 'a', 0, 40, 30, 1)], self.buckets,
                         .5, lambda _: ['r'], 3, 10)

    def test_cooldown_does_not_hide_other_sessions(self):
        buckets = self.buckets + [Bucket('b', t, t + 10) for t in range(0, 50, 10)]
        decisions = [Decision('1', 'a', 0, 30, 30, 1), Decision('2', 'a', 10, 40, 40, 1),
                     Decision('3', 'b', 0, 30, 30, 1)]
        result = route_alarms(decisions, buckets, .5, lambda _: ['r'], 3, 10, cooldown_seconds=30)
        self.assertEqual({d.sample_id for d in result}, {'1', '3'})


if __name__ == '__main__':
    unittest.main()
