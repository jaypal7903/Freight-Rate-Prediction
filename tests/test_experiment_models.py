import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from src.experiment_models import RatePrior, dollars, target_values
from src.model_experiments import development_inputs
from src.validation import dollar_metrics


class ModelExperimentTests(unittest.TestCase):
    def test_development_loader_excludes_holdout_before_feature_conversion(self):
        with tempfile.TemporaryDirectory() as folder:
            source = Path(folder) / "input.csv"
            source.write_text("load_id,date,distance,posted_rate\n"
                              "A,2025-08-31,120,400\nB,2025-09-01,555,999\n", encoding="utf-8")
            data = development_inputs(source)
        self.assertEqual(data.load_id.tolist(), ["A"])
        self.assertNotIn("posted_rate", data)
        self.assertEqual(data.distance.iloc[0], 120)

    def test_target_conversions_preserve_alignment_and_dollars(self):
        rows = pd.DataFrame({"distance": [10.0, 20.0], "equipment": ["Dry Van", "Reefer"]}, index=[8, 21])
        rates = pd.Series([21.0, 54.0], index=rows.index)
        prior = RatePrior(rows, rates)
        for formulation in ("direct", "log", "rpm", "residual"):
            prediction = dollars(formulation, target_values(formulation, rates, rows, prior), rows, prior)
            np.testing.assert_allclose(prediction, rates)
            self.assertTrue(prediction.index.equals(rates.index))
        self.assertAlmostEqual(dollars("log", np.log(rates), rows, prior, smear=1.1).iloc[0], 23.1)
        unseen = rows.assign(equipment="new")
        self.assertAlmostEqual(prior.predict(unseen).iloc[0], 24.0)

    def test_dollar_metrics_and_signed_error(self):
        metrics = dollar_metrics(pd.Series([100.0, 200.0]), pd.Series([90.0, 230.0]))
        self.assertEqual(metrics["mae"], 20.0)
        self.assertAlmostEqual(metrics["rmse"], np.sqrt(500))
        self.assertAlmostEqual(metrics["r2"], .8)
        self.assertEqual(metrics["mean_signed_error"], 10.0)
        self.assertAlmostEqual(metrics["mape_pct"], 12.5)
        self.assertAlmostEqual(metrics["wape_pct"], 40 / 3)
