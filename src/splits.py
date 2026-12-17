"""Explicit chronological windows and a deterministic city stress test."""

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class Window:
    name: str
    train_end: str
    evaluation_end: str

    def partition(self, features):
        dates = pd.to_datetime(features["date"], errors="raise")
        if dates.isna().any():
            raise ValueError("Split dates cannot be missing")
        start = pd.Timestamp("2025-01-01")
        boundary = pd.Timestamp(self.train_end)
        end = pd.Timestamp(self.evaluation_end)
        train = features.loc[dates.ge(start) & dates.lt(boundary)]
        evaluation = features.loc[dates.ge(boundary) & dates.lt(end)]
        if train.empty or evaluation.empty:
            raise ValueError(f"Empty partition for {self.name}")
        return train, evaluation


DEVELOPMENT_FOLDS = (
    Window("may_june", "2025-05-01", "2025-07-01"),
    Window("july_august", "2025-07-01", "2025-09-01"),
)
LOCKED_HOLDOUT = Window("locked_september_october", "2025-09-01", "2025-11-01")


def city_cold_start(train, evaluation, *, count=8, min_train_touches=100, seed=42):
    """Choose cities from training support alone and withhold them in both roles."""
    touches = pd.concat([train.pickup, train.delivery]).value_counts()
    candidates = sorted(touches[touches.ge(min_train_touches)].index)
    if not 0 < count <= len(candidates):
        raise ValueError("Insufficient eligible training cities for the requested stress test")
    cities = tuple(sorted(np.random.default_rng(seed).choice(candidates, size=count, replace=False).tolist()))
    withheld_train = train.pickup.isin(cities) | train.delivery.isin(cities)
    cold_evaluation = evaluation.pickup.isin(cities) | evaluation.delivery.isin(cities)
    return train.loc[~withheld_train], evaluation.loc[cold_evaluation], cities
