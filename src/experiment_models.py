"""Fixed-budget estimators and reversible freight target formulations."""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from src.feature_study import CATEGORIES, GROUPS, fixed_estimator


SEED = 42
THREADS = 3
CORE = ("distance", "nonlinear_distance", "equipment", "weight", "city")
GEO = ("coordinates", "coordinate_differences", "geographic_distance")
CALENDAR = ("weekday", "cyclical_calendar", "holiday")
FEATURES = {
    "A": CORE, "B": CORE + GEO, "C": CORE + GEO + CALENDAR,
    "D": CORE + GEO + CALENDAR + ("market_index",),
    "E": CORE + GEO + CALENDAR + ("quote_signal",),
    "F": CORE + GEO + CALENDAR + ("market_index", "quote_signal"),
}


@dataclass(frozen=True)
class Experiment:
    name: str
    model: str
    group: str = "A"
    target: str = "direct"
    loss: str = "RMSE"
    depth: int = 6
    folds: tuple = ("may_june", "july_august")
    half_life_days: int | None = None

    def columns(self):
        baseline_columns = {"median": [], "rpm": ["distance"], "equipment_rpm": ["distance", "equipment"]}
        if self.model in baseline_columns:
            return baseline_columns[self.model]
        return [column for group in FEATURES[self.group]
                for column in GROUPS.get(group, [group, f"{group}_missing"])]

    def parameters(self):
        if self.model == "ridge":
            return {"alpha": 10, "solver": "lsqr"}
        if self.model == "catboost":
            return dict(iterations=260, depth=self.depth, learning_rate=.10, loss_function=self.loss,
                        eval_metric="MAE", l2_leaf_reg=5, random_seed=SEED, thread_count=THREADS,
                        allow_writing_files=False, verbose=False, early_stopping_rounds=30)
        if self.model == "xgboost":
            return dict(n_estimators=300, max_depth=5, learning_rate=.085, objective="reg:squarederror",
                        eval_metric="mae", reg_lambda=5, min_child_weight=10, tree_method="hist",
                        enable_categorical=True, n_jobs=THREADS, random_state=SEED, early_stopping_rounds=30)
        return {}


COLD = ("may_june", "july_august", "city_stress")
EXPERIMENTS = [
    Experiment("median_rate", "median", folds=COLD),
    Experiment("median_rpm", "rpm", folds=COLD),
    Experiment("equipment_median_rpm", "equipment_rpm", folds=COLD),
    Experiment("ridge_core", "ridge", folds=COLD),
    Experiment("cat_core_squared", "catboost", folds=COLD),
    Experiment("cat_geo_squared", "catboost", group="B", folds=COLD),
    Experiment("cat_geo_calendar_squared", "catboost", group="C", folds=(*COLD, "random_diagnostic")),
    Experiment("cat_market_diagnostic", "catboost", group="D"),
    Experiment("cat_quote_diagnostic", "catboost", group="E", folds=(*COLD[:2], "random_diagnostic")),
    Experiment("cat_both_signals_diagnostic", "catboost", group="F"),
    Experiment("cat_core_absolute", "catboost", loss="MAE", folds=COLD),
    Experiment("cat_core_huber", "catboost", loss="Huber:delta=200", folds=COLD),
    Experiment("cat_core_log", "catboost", target="log", folds=COLD),
    Experiment("cat_core_rpm", "catboost", target="rpm", folds=COLD),
    Experiment("cat_core_residual", "catboost", target="residual", folds=COLD),
    Experiment("xgb_core_squared", "xgboost", folds=COLD),
]


class RatePrior:
    def __init__(self, rows, labels):
        self.median = labels.median()
        rpm = labels / rows.distance.where(rows.distance.gt(0))
        self.rpm = rpm.median()
        self.by_equipment = rpm.groupby(rows.equipment).median()

    def predict(self, rows, model="equipment_rpm"):
        if model == "median":
            return pd.Series(self.median, index=rows.index)
        rpm = rows.equipment.map(self.by_equipment).fillna(self.rpm) if model == "equipment_rpm" else self.rpm
        return (rows.distance.where(rows.distance.gt(0)) * rpm).fillna(self.median)


def target_values(formulation, labels, rows, prior):
    if formulation == "log":
        return np.log(labels)
    if formulation == "rpm":
        return labels / rows.distance
    if formulation == "residual":
        return labels - prior.predict(rows)
    return labels


def dollars(formulation, values, rows, prior, smear=1.0):
    predictions = pd.Series(values, index=rows.index)
    if formulation == "log":
        predictions = np.exp(predictions) * smear
    elif formulation == "rpm":
        predictions = predictions * rows.distance
    elif formulation == "residual":
        predictions = predictions + prior.predict(rows)
    return predictions.clip(lower=.01)


def format_features(frame, config, training=None):
    selected = frame.loc[:, config.columns()].copy()
    if config.model == "xgboost":
        for name in (name for name in selected if name in CATEGORIES):
            levels = sorted(selected[name].unique()) if training is None else training[name].cat.categories
            selected[name] = pd.Categorical(selected[name], categories=levels)
    return selected


def fit_model(config, train, labels, evaluation, evaluation_labels, fixed_rounds=None, weights=None):
    parameters = config.parameters()
    if config.model == "ridge":
        return fixed_estimator(config.columns()).fit(train, labels)
    evaluation_set = [(evaluation, evaluation_labels)]
    if fixed_rounds is not None:
        parameters.pop("early_stopping_rounds")
        iterations = "iterations" if config.model == "catboost" else "n_estimators"
        parameters[iterations] = fixed_rounds
        evaluation_set = None
    if config.model == "catboost":
        from catboost import CatBoostRegressor

        categories = [name for name in train if name in CATEGORIES]
        return CatBoostRegressor(cat_features=categories, **parameters).fit(
            train, labels, eval_set=evaluation_set, use_best_model=evaluation_set is not None,
            sample_weight=weights)
    from xgboost import XGBRegressor

    return XGBRegressor(**parameters).fit(train, labels, eval_set=evaluation_set, verbose=False)
