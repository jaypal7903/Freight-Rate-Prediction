"""Load source features and explicitly scoped labels."""

import csv
from datetime import date

import pandas as pd

from src.preflight import ROOT


DEVELOPMENT = ROOT / "other" / "train-test.csv"
VALIDATION = ROOT / "other" / "validation.csv"
DECEMBER = ROOT / "other" / "december-chart-inputs.csv"
DECEMBER_COLUMNS = ("pickup", "delivery", "distance", "equipment", "weight", "date")
HOLDOUT_START = date(2025, 9, 1)


def load_features(path):
    frame = pd.read_csv(path, usecols=lambda column: column not in {"posted_rate", "predicted_rate"},
                        dtype={"load_id": str})
    frame["date"] = pd.to_datetime(frame["date"], format="%Y-%m-%d", errors="raise")
    if frame.date.isna().any():
        raise ValueError(f"Missing dates in {path}")
    return frame


def load_labels(rows, *, allow_locked_holdout=False, path=DEVELOPMENT):
    """Read targets for the requested load IDs, with the holdout closed by default."""
    if rows.load_id.isna().any() or not rows.load_id.is_unique:
        raise ValueError("Requested label IDs must be present and unique")
    requested = dict(zip(rows.load_id, pd.to_datetime(rows.date).dt.date))
    if not allow_locked_holdout and any(day >= HOLDOUT_START for day in requested.values()):
        raise ValueError("September–October labels are locked")
    labels = {}
    with path.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            load_id = row["load_id"]
            if load_id not in requested:
                continue
            if load_id in labels or date.fromisoformat(row["date"]) != requested[load_id]:
                raise ValueError(f"Duplicate ID or date mismatch for {load_id}")
            labels[load_id] = float(row["posted_rate"])
    if labels.keys() != requested.keys():
        raise ValueError("Missing requested labels")
    return rows.load_id.map(labels).rename("posted_rate")
