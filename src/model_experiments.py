"""Run and checkpoint development-only freight experiments."""

import argparse
import csv
import hashlib
import importlib.metadata
import json
from dataclasses import asdict, replace
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from threadpoolctl import threadpool_limits

from src.data import DECEMBER_COLUMNS, DEVELOPMENT, HOLDOUT_START, load_labels
from src.experiment_models import (
    EXPERIMENTS, SEED, THREADS, RatePrior, dollars, fit_model, format_features, target_values,
)
from src.preflight import ROOT
from src.preprocessing import FeatureConfig, FreightPreprocessor
from src.splits import DEVELOPMENT_FOLDS, city_cold_start
from src.validation import dollar_metrics, slice_metrics


ARTIFACTS = ROOT / "artifacts"


def development_inputs(path=DEVELOPMENT):
    """Materialize only pre-holdout features."""
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        columns = [column for column in reader.fieldnames if column != "posted_rate"]
        eligible = ({name: row[name] for name in columns} for row in reader
                    if row["date"] < HOLDOUT_START.isoformat())
        frame = pd.DataFrame.from_records(eligible, columns=columns)
    frame["date"] = pd.to_datetime(frame.date, format="%Y-%m-%d", errors="raise")
    for name in set(frame) - {"date", "load_id", "pickup", "delivery", "equipment"}:
        frame[name] = pd.to_numeric(frame[name], errors="coerce")
    return frame


def run_fold(config, train, evaluation, train_labels, evaluation_labels, fixed_rounds=None):
    fit_start = perf_counter()
    prior = RatePrior(train, train_labels)
    baseline = config.model in {"median", "rpm", "equipment_rpm"}
    baseline_fit_seconds = perf_counter() - fit_start
    preprocessor = FreightPreprocessor(FeatureConfig(
        include_market_index=config.group in {"D", "F"}, include_quote_signal=config.group in {"E", "F"}
    )).fit(train)
    x_train = format_features(preprocessor.transform(train), config)
    all_eval = preprocessor.transform(evaluation)
    x_eval = format_features(all_eval, config, x_train)
    smear = 1.0
    iteration = None
    if not baseline:
        y_train = target_values(config.target, train_labels, train, prior)
        y_eval = target_values(config.target, evaluation_labels, evaluation, prior)
        weights = None
        if config.half_life_days:
            weights = np.exp2(-(train.date.max() - train.date).dt.days.to_numpy() / config.half_life_days)
        estimator = fit_model(config, x_train, y_train, x_eval, y_eval, fixed_rounds, weights)
        if config.target == "log":
            smear = float(np.exp(y_train - estimator.predict(x_train)).mean())
        if fixed_rounds is not None:
            iteration = fixed_rounds
        elif config.model == "catboost":
            iteration = estimator.get_best_iteration() + 1
        elif config.model == "xgboost":
            iteration = estimator.best_iteration + 1
    fit_seconds = baseline_fit_seconds if baseline else perf_counter() - fit_start

    def infer(matrix):
        start = perf_counter()
        if baseline:
            output = prior.predict(matrix, config.model)
        else:
            features = format_features(preprocessor.transform(matrix), config, x_train)
            output = dollars(config.target, estimator.predict(features), matrix, prior, smear)
        return output, perf_counter() - start

    prediction, infer_time = infer(evaluation)
    reduced, reduced_time = infer(evaluation.loc[:, list(DECEMBER_COLUMNS)])
    extreme = evaluation_labels.ge(train_labels.quantile(.99))
    result = {
        "train_rows": len(train), "fit_seconds": fit_seconds, "inference_seconds": infer_time,
        "december_inference_seconds": reduced_time, "best_iteration": iteration, "smearing_factor": smear,
        "iteration_policy": "fixed" if fixed_rounds is not None else ("early_stopping" if iteration else "not_applicable"),
        "metrics": dollar_metrics(evaluation_labels, prediction),
        "december_metrics": dollar_metrics(evaluation_labels, reduced),
        "december_max_absolute_prediction_change": float((prediction - reduced).abs().max()),
        "slices": slice_metrics(evaluation, all_eval, evaluation_labels, prediction),
    }
    result["slices"]["target_tail"] = {
        name: dollar_metrics(evaluation_labels.loc[mask], prediction.loc[mask])
        for name, mask in [("at_or_above_training_p99", extreme), ("below_training_p99", ~extreme)] if mask.any()
    }
    return result


def partitions(frame):
    folds = {window.name: window.partition(frame) for window in DEVELOPMENT_FOLDS}
    city_train, city_eval, cities = city_cold_start(*folds["july_august"])
    folds["city_stress"] = city_train, city_eval
    folds["random_diagnostic"] = train_test_split(frame, test_size=.25, random_state=SEED)
    return folds, cities


def write_checkpoint(study, output_dir):
    rows = []
    for name, record in study["experiments"].items():
        for fold, result in record["results"].items():
            entries = [("overall", "", result.get("metrics", {}))]
            if result["status"] == "complete":
                entries.append(("december_schema", "", result["december_metrics"]))
                entries.extend((group, key, metrics) for group, slices in result["slices"].items()
                               for key, metrics in slices.items())
            for scope, key, metrics in entries:
                rows.append({
                    "experiment": name, "fold": fold, "scope": scope, "slice": key,
                    "status": result["status"], "model": record["model"], "feature_group": record["group"],
                    "target": record["target"], "loss": record["loss"], "seed": SEED,
                    "selection_eligible": record["selection_eligible"] and fold in {"may_june", "july_august"},
                    "train_rows": result.get("train_rows"), "fit_seconds": result.get("fit_seconds"),
                    "inference_seconds": result.get("december_inference_seconds" if scope == "december_schema"
                                                    else "inference_seconds"),
                    "best_iteration": result.get("best_iteration"), "error": result.get("error"),
                    **metrics,
                })
        chronological = [record["results"].get(window.name, {}) for window in DEVELOPMENT_FOLDS]
        if all(item.get("status") == "complete" for item in chronological):
            scores = pd.DataFrame([item["metrics"] for item in chronological]).drop(columns="rows")
            record["chronological_summary"] = {"mean": scores.mean().to_dict(), "sd_population": scores.std(ddof=0).to_dict()}
            record["finding"] = (
                f"Chronological MAE {scores.mae.iloc[0]:.2f} and {scores.mae.iloc[1]:.2f} USD, "
                f"mean {scores.mae.mean():.2f} USD."
            )
            rows.extend({
                "experiment": name, "fold": "chronological_both", "scope": scope, "status": "complete",
                "model": record["model"], "feature_group": record["group"], "target": record["target"],
                "loss": record["loss"], "seed": SEED, "selection_eligible": record["selection_eligible"],
                **metrics,
            } for scope, metrics in record["chronological_summary"].items())
    outputs = {
        "experiment_configurations.json": json.dumps(study, indent=2, allow_nan=False),
        "experiment_results.csv": pd.DataFrame(rows).to_csv(index=False),
    }
    for name, payload in outputs.items():
        path = output_dir / name
        pending = path.with_suffix(path.suffix + ".tmp")
        pending.write_text(payload, encoding="utf-8")
        pending.replace(path)


def package_versions():
    versions = {}
    for name in ("numpy", "pandas", "scipy", "scikit-learn", "catboost", "xgboost"):
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    return versions


def experiment_definition(config):
    return json.loads(json.dumps({
        **asdict(config), "features": config.columns(), "parameters": config.parameters(),
        "selection_eligible": config.group not in {"D", "E", "F"},
    }))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ARTIFACTS,
                        help="Write fresh results outside the archived assessment evidence.")
    parser.add_argument("--resume", action="store_true", help="Keep completed runs and retry unfinished runs.")
    parser.add_argument("--tune", choices=[item.name for item in EXPERIMENTS
                                           if item.model == "catboost" and item.group == "A"],
                        help="Add two depth probes around a promising core CatBoost recipe.")
    parser.add_argument("--recency", action="store_true", help="Also test a 90-day half-life on the chosen recipe.")
    args = parser.parse_args()
    if args.recency and not args.tune:
        parser.error("--recency requires --tune")
    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    snapshot = output_dir / "experiment_configurations.json"
    if snapshot.exists() and not args.resume:
        parser.error("Results already exist. Use a new --output-dir for a fresh experiment.")
    if args.resume and not snapshot.is_file():
        parser.error("No checkpoint exists in --output-dir")
    source_sha256 = hashlib.sha256(DEVELOPMENT.read_bytes()).hexdigest()
    code_hashes = {path.name: hashlib.sha256(path.read_bytes()).hexdigest()
                   for path in sorted(Path(__file__).parent.glob("*.py"))}
    study = json.loads(snapshot.read_text(encoding="utf-8")) if args.resume else {
        "seed": SEED, "threads": THREADS, "packages": package_versions(),
        "development_source_sha256": source_sha256, "code_hashes": code_hashes,
        "experiments": {}, "attempt_log": [],
        "cleaning": "Fold-only weight median, invalid weight flags, training-only mapped coordinates, native missing signals.",
        "selection_scope": "Chronological development folds only. Optional signals and random split are quarantined diagnostics.",
    }
    if (study.get("development_source_sha256") != source_sha256 or study.get("code_hashes") != code_hashes
            or study["packages"] != package_versions()
            or study["seed"] != SEED or study["threads"] != THREADS):
        raise ValueError("Resume requires matching code, data, package versions, seed, and threads")
    folds, cities = partitions(development_inputs())
    study["city_stress_cities"] = cities
    labels = {key: (load_labels(train), load_labels(evaluation)) for key, (train, evaluation) in folds.items()}
    configurations = list(EXPERIMENTS)
    if args.tune:
        base = next(item for item in EXPERIMENTS if item.name == args.tune)
        configurations.extend(replace(base, name=f"{base.name}_depth{depth}", depth=depth) for depth in (4, 8))
        if args.recency:
            configurations.append(replace(base, name=f"{base.name}_recency90", half_life_days=90))
    with threadpool_limits(limits=THREADS):
        for config in configurations:
            definition = experiment_definition(config)
            record = study["experiments"].setdefault(config.name, {
                **definition, "results": {}, "cleaning": study["cleaning"],
            })
            if any(record.get(key) != value for key, value in definition.items()):
                raise ValueError(f"Resume recipe changed for {config.name}; use a fresh output directory")
            for key in config.folds:
                previous = record["results"].get(key, {}).get("status")
                if previous == "complete":
                    continue
                if previous == "running":
                    study["attempt_log"].append({"experiment": config.name, "fold": key,
                                                 "status": "interrupted", "error": "Prior process stopped before checkpoint"})
                started = perf_counter()
                print(f"Running {config.name} / {key}", flush=True)
                record["results"][key] = {"status": "running"}
                write_checkpoint(study, output_dir)
                try:
                    fixed_rounds = None
                    if config.model in {"xgboost", "catboost"}:
                        if key == "city_stress":
                            fixed_rounds = record["results"]["may_june"].get("best_iteration")
                            if fixed_rounds is None:
                                raise ValueError("Missing earlier development iteration count for the stress test")
                        elif key == "random_diagnostic":
                            fixed_rounds = config.parameters()["iterations"]
                    result = run_fold(config, *folds[key], *labels[key], fixed_rounds=fixed_rounds)
                except (Exception, KeyboardInterrupt) as error:
                    status = "interrupted" if isinstance(error, KeyboardInterrupt) else "failed"
                    attempt = {"status": status, "error": f"{type(error).__name__}: {error}",
                               "elapsed_seconds": perf_counter() - started}
                    record["results"][key] = attempt
                    study["attempt_log"].append({"experiment": config.name, "fold": key, **attempt})
                    write_checkpoint(study, output_dir)
                    if isinstance(error, KeyboardInterrupt):
                        raise
                    print(attempt["error"], flush=True)
                else:
                    record["results"][key] = {"status": "complete", **result}
                    write_checkpoint(study, output_dir)
    print("Wrote experiment_results.csv and experiment_configurations.json", flush=True)
    if any(study["experiments"][config.name]["results"][key]["status"] != "complete"
           for config in configurations for key in config.folds):
        raise SystemExit("One or more requested runs failed. See attempt_log in the configuration JSON.")


if __name__ == "__main__":
    main()
