import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

from src.submission import DECEMBER, load_bundle, validate_outputs, validation_predictions


class SubmissionContractTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.template = pd.DataFrame({
            "load_id": [f"TE-{number:06d}" for number in range(1, 12_001)],
            "predicted_rate": np.nan,
        })
        cls.original_december = pd.read_csv(DECEMBER, dtype=str)
        cls.december = cls.original_december.assign(predicted_rate=100.0)

    def test_validation_alignment_uses_ids_and_preserves_template_order(self):
        shuffled = self.template.iloc[::-1].reset_index(drop=True)
        rates = pd.Series(np.arange(1, 12_001, dtype=float), index=shuffled.index)
        result = validation_predictions(self.template, shuffled, rates)
        self.assertEqual(result.load_id.tolist(), self.template.load_id.tolist())
        self.assertEqual(result.predicted_rate.iloc[[0, -1]].tolist(), [12_000.0, 1.0])
        validate_outputs(result, self.december, self.template, self.original_december)

    def test_rejects_duplicate_ids_nonfinite_rates_and_modified_december(self):
        validation = self.template.assign(predicted_rate=100.0)
        invalid = validation.copy()
        invalid.loc[1, "load_id"] = invalid.loc[0, "load_id"]
        with self.assertRaisesRegex(ValueError, "IDs"):
            validate_outputs(invalid, self.december, self.template, self.original_december)
        for value in (0, -1, np.inf, np.nan):
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "strictly positive"):
                validate_outputs(validation, self.december.assign(predicted_rate=value),
                                 self.template, self.original_december)
        changed = self.december.assign(distance="361")
        with self.assertRaisesRegex(ValueError, "preserve"):
            validate_outputs(validation, changed, self.template, self.original_december)

    def test_bundle_requires_all_fingerprints_before_deserialization(self):
        with tempfile.TemporaryDirectory() as directory:
            bundle = Path(directory)
            config = bundle / "config.json"
            config.write_text("{}", encoding="utf-8")
            (bundle / "metadata.json").write_text(json.dumps({
                "frozen_config_sha256": hashlib.sha256(config.read_bytes()).hexdigest(),
                "file_sha256": {},
            }), encoding="utf-8")
            with patch("src.submission.FROZEN", config), patch("src.submission.joblib.load") as deserialize:
                with self.assertRaisesRegex(ValueError, "must record hashes"):
                    load_bundle(bundle, {})
                deserialize.assert_not_called()
