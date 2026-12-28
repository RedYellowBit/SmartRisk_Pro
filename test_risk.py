import unittest
from unittest.mock import Mock

import numpy as np

from benchmark_credit import metrics, FEATURES, TARGET
from domain.value_objects import ExposureAtDefault, ProbabilityOfDefault, LossGivenDefault, ExpectedLoss
from domain.services.capital_calculator import BaselIIICalculator as Capital
from models.credit_risk_model import CreditRiskModel


class RiskTests(unittest.TestCase):
    def test_undrawn_loss(self):
        loss = ExpectedLoss(ProbabilityOfDefault(.1), LossGivenDefault(.4, .6),
                            ExposureAtDefault(100, 40, .5))
        self.assertAlmostEqual(loss.calculate(), 4.8)
        self.assertAlmostEqual(loss.calculate(True), 7.2)

    def test_zero_downturn(self):
        self.assertEqual(LossGivenDefault(.4, 0).get_stressed(), 0)

    def test_limits(self):
        self.assertEqual(ProbabilityOfDefault(.8).stressed(2).value, 1)
        for args in [(-1,), (1, -1), (1, 2, 1.2), (float("nan"),)]:
            with self.assertRaises(ValueError):
                ExposureAtDefault(*args)

    def test_capital(self):
        self.assertAlmostEqual(Capital.calculate_maturity_adjustment(.01, 1), 1)
        self.assertAlmostEqual(Capital.calculate_correlation(.04, "retail_revolving"), .04)
        self.assertGreater(Capital.calculate_correlation(.001), Capital.calculate_correlation(.2))

    def test_calibration_bins(self):
        result = metrics([0, 1], np.array([0., 1.]))
        self.assertEqual(result["ece10"], 0)
        self.assertEqual(result["brier"], 0)
        self.assertFalse(set(FEATURES) & {TARGET, "ID", "SEX", "MARRIAGE", "EDUCATION", "AGE"})

    def test_fold_scalers_and_registry_roundtrip(self):
        registry = Mock()
        model = CreditRiskModel(registry)
        frame = model.generate_dummy_data(500)
        model.train(frame)
        for fold in model.calibrated_model.calibrated_classifiers_:
            self.assertLess(fold.estimator[0].n_samples_seen_, 350)
        registry.load_model.return_value = registry.save_model.call_args.args
        loaded = CreditRiskModel(registry)
        loaded.load_version(model.version)
        np.testing.assert_allclose(model.predict_pd(frame), loaded.predict_pd(frame))
