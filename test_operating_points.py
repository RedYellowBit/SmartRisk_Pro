import unittest

import numpy as np

from operating_points import choose, partition, report


class OperatingPoints(unittest.TestCase):
    def test_splits_are_disjoint_and_exhaustive(self):
        parts = partition(np.tile([0, 0, 0, 1], 7500))
        self.assertEqual(list(map(len, parts)), [19200, 4800, 6000])
        np.testing.assert_array_equal(np.sort(np.concatenate(parts)), np.arange(30000))

    def test_highest_tie_includes_equal_probability(self):
        self.assertEqual(choose([0, 1], np.array([.05, .23])), .23)

    def test_cutoff_does_not_change_ranking_or_calibration(self):
        y, p = [0, 1, 0, 1], np.array([.1, .2, .3, .7])
        high, low = [report(y, p, t) for t in (.5, .2)]
        self.assertEqual(high[:2], (1., .5))
        self.assertEqual(low[:2], (2/3, 1.))
        self.assertEqual(high[2:], low[2:])
