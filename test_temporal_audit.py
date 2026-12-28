import unittest
from dataclasses import replace

from temporal_audit import audit, evaluate, experiment, partition, walk, windows


class TimingTests(unittest.TestCase):
    def setUp(self):
        self.series = walk(steps=200)
        self.train, self.pending, self.test = partition(list(windows(self.series)), 120)

    def test_cutoff_is_exclusive_for_fitting(self):
        self.assertEqual([r.anchor for r in self.pending], list(range(115, 120)))
        self.assertLess(max(r.label_end for r in self.train), 120)
        self.assertEqual(self.test[0].anchor, 120)

    def test_rejects_one_future_feature(self):
        example = replace(self.test[0], available=121)
        with self.assertRaises(ValueError):
            evaluate(self.train, [example, *self.test[1:]])

    def test_rejects_pending_training_label(self):
        with self.assertRaises(ValueError):
            evaluate(self.train + self.pending, self.test)

    def test_future_mutation_leaves_current_features_unchanged(self):
        changed = self.series[:121] + [x + 10 for x in self.series[121:]]
        for centered in (False, True):
            a = {r.anchor: r.feature for r in windows(self.series, centered=centered)}
            b = {r.anchor: r.feature for r in windows(changed, centered=centered)}
            self.assertEqual(a[120] != b[120], centered)
            self.assertTrue(all(a[i] == b[i] for i in a if i <= 116))

    def test_missing_history_fails(self):
        with self.assertRaises(ValueError):
            partition(list(windows(self.series)), 10)
        with self.assertRaises(ValueError):
            list(windows([0, 1]))

    def test_seed_reproduces_the_diagnostic(self):
        self.assertEqual(experiment(), experiment())
        self.assertNotEqual(experiment(7), experiment(8))
        self.assertFalse(any(audit(self.train, self.test).values()))
        self.assertEqual(experiment()["excluded"], 5)


if __name__ == "__main__":
    unittest.main()
