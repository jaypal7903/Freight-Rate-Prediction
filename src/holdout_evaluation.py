"""Fit the frozen candidate and open the internal holdout exactly once."""

import hashlib
import json
from datetime import datetime, timezone
from time import perf_counter

import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from threadpoolctl import threadpool_limits

from src.data import DECEMBER_COLUMNS, DEVELOPMENT, load_features, load_labels
from src.experiment_models import RatePrior
from src.model_experiments import package_versions
from src.preflight import ROOT, inspect_bundle
from src.preprocessing import FeatureConfig, FreightPreprocessor
from src.splits import LOCKED_HOLDOUT
from src.validation import dollar_metrics, slice_metrics


ARTIFACTS = ROOT / "artifacts"


def prediction_dollars(estimator, prepared, rows, columns, prior):
    rpm = pd.Series(estimator.predict(prepared.loc[:, columns]), index=rows.index)
    dollars = rpm * rows.distance
    usable = np.isfinite(dollars) & rows.distance.gt(0) & np.isfinite(rows.distance)
    fallback = prior.predict(rows.assign(distance=rows.distance.where(np.isfinite(rows.distance))))
    return dollars.where(usable, fallback).clip(lower=.01), ~usable


def summarize(actual, prediction, training_labels):
    residual = prediction - actual
    thresholds = {f"p{q}": float(training_labels.quantile(q / 100)) for q in (95, 99)}
    scopes = {
        "below_training_p95": actual.lt(thresholds["p95"]),
        "training_p95_to_p99": actual.ge(thresholds["p95"]) & actual.lt(thresholds["p99"]),
        "at_or_above_training_p95": actual.ge(thresholds["p95"]),
        "at_or_above_training_p99": actual.ge(thresholds["p99"]),
    }
    return {
        "training_target_threshold_usd": thresholds,
        "target_slices": {key: dollar_metrics(actual[mask], prediction[mask]) for key, mask in scopes.items()
                          if mask.any()},
        "bias": {
            "underpredicted_rows": int(residual.lt(0).sum()),
            "overpredicted_rows": int(residual.gt(0).sum()),
            "exact_rows": int(residual.eq(0).sum()),
            "mean_underprediction_signed_usd": float(residual[residual.lt(0)].mean()),
            "mean_overprediction_signed_usd": float(residual[residual.gt(0)].mean()),
            "signed_residual_percentiles": {f"p{q}": float(residual.quantile(q / 100))
                                            for q in (0, 1, 5, 25, 50, 75, 95, 99, 100)},
        },
    }


def main():
    config_bytes = (ARTIFACTS / "final_config.json").read_bytes()
    config = json.loads(config_bytes)
    digest = hashlib.sha256(config_bytes).hexdigest()
    lock = ARTIFACTS / "holdout_opened.json"
    for path in (lock, ARTIFACTS / "holdout_metrics.json", ARTIFACTS / "holdout_predictions.csv"):
        if path.exists():
            raise SystemExit(f"Holdout evaluation already initialized: {path.name}")
    if config["packages"] != package_versions():
        raise ValueError("Environment does not match the frozen package versions")
    evidence = (ARTIFACTS / "experiment_configurations.json").read_bytes()
    if config["development_evidence_sha256"] != hashlib.sha256(evidence).hexdigest():
        raise ValueError("Development evidence does not match the frozen fingerprint")
    if config["model_family"] != "CatBoostRegressor" or config["ensemble"] is not None:
        raise ValueError("Unexpected frozen model family or ensemble")
    inspect_bundle()
    train, evaluation = LOCKED_HOLDOUT.partition(load_features(DEVELOPMENT))
    for frame, key in ((train, "training_dates"), (evaluation, "holdout_dates")):
        observed_dates = [frame.date.min().date().isoformat(), frame.date.max().date().isoformat()]
        if observed_dates != config[key]:
            raise ValueError(f"Date coverage differs from frozen {key}")
    steps = FreightPreprocessor(FeatureConfig(**config["cleaning"]))
    columns = config["features"]
    train_labels = load_labels(train)
    if not (np.isfinite(train_labels) & train_labels.gt(0)).all():
        raise ValueError("Expected finite positive training rates")
    if not (np.isfinite(train.distance) & train.distance.gt(0)).all():
        raise ValueError("Expected finite positive training distances for the RPM target")
    with threadpool_limits(limits=config["parameters"]["thread_count"]):
        start = perf_counter()
        training_features = steps.fit(train).transform(train).loc[:, columns]
        prior = RatePrior(train, train_labels)
        model = CatBoostRegressor(cat_features=config["categorical_features"], **config["parameters"])
        model.fit(training_features, train_labels / train.distance)
        fit_seconds = perf_counter() - start
        if model.tree_count_ != config["parameters"]["iterations"]:
            raise ValueError("Fitted tree count differs from the frozen budget")

        start = perf_counter()
        features = steps.transform(evaluation)
        predictions, fallback = prediction_dollars(model, features, evaluation, columns, prior)
        inference_seconds = perf_counter() - start
        reduced_rows = evaluation.loc[:, list(DECEMBER_COLUMNS)]
        reduced, _ = prediction_dollars(model, steps.transform(reduced_rows), reduced_rows, columns, prior)
        pd.testing.assert_series_equal(predictions, reduced)
        importance = dict(zip(columns, model.get_feature_importance().tolist()))
    baselines = {name: prior.predict(evaluation, name) for name in config["baselines"]}
    if not (np.isfinite(predictions) & predictions.gt(0)).all():
        raise ValueError("Predictions must be finite and positive before opening the holdout")

    opened = datetime.now(timezone.utc).isoformat()
    with lock.open("x", encoding="utf-8") as stream:
        json.dump({"opened_at_utc": opened, "frozen_config_sha256": digest,
                   "training_rows": len(train), "evaluation_rows": len(evaluation)}, stream, indent=2)
    actual = load_labels(evaluation, allow_locked_holdout=True)
    output = evaluation[["load_id", "date", "distance", "equipment", "weight"]].assign(
        actual_rate=actual, predicted_rate=predictions, residual=predictions - actual,
        december_schema_predicted_rate=reduced, fallback_used=fallback,
        **{f"baseline_{name}": value for name, value in baselines.items()},
    )
    output.to_csv(ARTIFACTS / "holdout_predictions.csv", index=False)
    metrics = {
        "frozen_config_sha256": digest, "opened_at_utc": opened, "train_rows": len(train),
        "holdout_rows": len(evaluation), "tree_count": model.tree_count_,
        "fit_seconds": fit_seconds, "inference_seconds": inference_seconds,
        "fallback_rows": int(fallback.sum()), "champion": dollar_metrics(actual, predictions),
        "december_schema": dollar_metrics(actual, reduced), "december_max_absolute_prediction_change": 0.0,
        "baselines": {name: dollar_metrics(actual, values) for name, values in baselines.items()},
        "slices": slice_metrics(evaluation, features, actual, predictions),
        "feature_importance_prediction_values_change": importance,
        **summarize(actual, predictions, train_labels),
    }
    with (ARTIFACTS / "holdout_metrics.json").open("x", encoding="utf-8") as stream:
        json.dump(metrics, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(json.dumps(metrics["champion"], indent=2))


if __name__ == "__main__":
    main()
