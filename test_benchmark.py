import unittest

import numpy as np
import pandas as pd

from benchmark_credit import FEATURES, metrics, paired_brier, reliance


class BenchmarkTests(unittest.TestCase):
    def test_paired_rows_and_direction(self):
        y = np.array([0, 1, 0, 1])
        self.assertEqual(paired_brier(y, 1-y, y, 50),
                         dict(difference=-1., interval95=[-1., -1.]))
        self.assertEqual(metrics(y, y)["ece10"], 0)
        with self.assertRaises(ValueError):
            metrics(y, np.array([0, 1, -1, 1]))

    def test_only_relevant_group_changes_loss(self):
        class Fake:
            def predict_proba(self, x):
                p = x["PAY_0"].to_numpy()
                return np.column_stack((1-p, p))

        y = np.arange(20) % 2
        x = pd.DataFrame(0, columns=FEATURES, index=range(20))
        x["PAY_0"] = y
        original = x.copy()
        result = reliance(Fake(), x, y, 0)
        self.assertGreater(result.pop("repayment_status"), 0)
        self.assertTrue(all(v == 0 for v in result.values()))
        pd.testing.assert_frame_equal(x, original)
