import tempfile
import unittest
from pathlib import Path

from src.eda import development_labels


class EdaScopeTests(unittest.TestCase):
    def test_target_loader_reads_only_eligible_ids_before_cutoff(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "fixture.csv"
            source.write_text(
                "load_id,date,posted_rate\n"
                "A,2025-08-31,1250\n"
                "B,2025-09-01,9999\n"
                "C,2025-08-31,7777\n",
                encoding="utf-8",
            )
            self.assertEqual(development_labels(source, {"A"}).to_dict(), {"A": 1250})
            with self.assertRaisesRegex(ValueError, "eligible development IDs differ"):
                development_labels(source, {"A", "B"})
