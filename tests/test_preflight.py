import tempfile
import unittest
from pathlib import Path

from src.preflight import ROOT, inspect_bundle


class PreflightTests(unittest.TestCase):
    def test_supplied_bundle(self):
        summary = inspect_bundle()
        self.assertEqual(summary["verified_source_files"], 8)
        self.assertEqual(summary["development"]["rows"], 48_000)
        self.assertEqual(summary["validation"]["rows"], 12_000)
        self.assertLess(summary["development"]["last_date"], summary["validation"]["first_date"])
        self.assertEqual(summary["december_rows"], 31)

    def test_scorer_requirements_preserved(self):
        original = ROOT / "other" / "requirements.txt"
        self.assertEqual(original.read_text().splitlines(),
                         ["matplotlib>=3.8,<4", "numpy>=1.26,<3", "pandas>=2.0,<3"])

    def test_changed_source_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            bundle = Path(directory)
            (bundle / "december-chart-inputs.csv").write_text("changed", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "differs from the recorded copy"):
                inspect_bundle(bundle)
