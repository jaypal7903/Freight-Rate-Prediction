"""Refit the frozen model, generate scorer inputs, and verify local artifacts."""

import argparse
import hashlib
import json
import tempfile
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from threadpoolctl import threadpool_limits

from src.data import DECEMBER, DECEMBER_COLUMNS, DEVELOPMENT, VALIDATION, load_features, load_labels
from src.experiment_models import RatePrior
from src.holdout_evaluation import prediction_dollars
from src.model_experiments import package_versions
from src.preflight import ROOT, inspect_bundle
from src.preprocessing import FeatureConfig, FreightPreprocessor
from src.validation import dollar_metrics


ARTIFACTS = ROOT / "artifacts"
FROZEN = ARTIFACTS / "final_config.json"
DEFAULT_BUNDLE = ARTIFACTS / "final_model"
TEMPLATE = ROOT / "other" / "validation-predictions-template.csv"
VALIDATION_OUTPUT = ROOT / "validation_predictions.csv"
DECEMBER_OUTPUT = ROOT / "data" / "december_chart_inputs.csv"
PROBE_SIZE = 64
BUNDLE_FILES = {"model.cbm", "preprocessing.joblib", "feature_schema.json"}


def fingerprint(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def approved_configuration():
    config = read_json(FROZEN)
    marker = read_json(ARTIFACTS / "holdout_opened.json")
    if fingerprint(FROZEN) != marker["frozen_config_sha256"]:
        raise ValueError("Frozen config does not match the independent evaluation")
    if config["packages"] != package_versions():
        raise ValueError("Install the package versions recorded in final_config.json")
    return config


def output_rates(model, steps, prior, rows, columns, *, source):
    prepared = steps.transform(rows)
    rates, fallback = prediction_dollars(model, prepared, rows, columns, prior)
    if not (np.isfinite(rates) & rates.gt(0)).all():
        raise ValueError(f"{source}: nonfinite or nonpositive values remained after approved conversion")
    if fallback.any():
        invalid_miles = ~(np.isfinite(rows.distance) & rows.distance.gt(0))
        raise ValueError(
            f"{source}: approved fallback triggered for {int(fallback.sum())} rows "
            f"({int(invalid_miles.sum())} invalid distances, "
            f"{int((fallback & ~invalid_miles).sum())} invalid model outputs). Investigate before export."
        )
    floor_count = int(rates.eq(.01).sum())
    if floor_count:
        raise ValueError(f"{source}: {floor_count} predictions hit the approved USD 0.01 floor. Investigate before export.")
    return rates


def load_bundle(bundle, config):
    metadata = read_json(bundle / "metadata.json")
    if metadata["frozen_config_sha256"] != fingerprint(FROZEN):
        raise ValueError("Bundle was trained using a different configuration")
    recorded_hashes = metadata["file_sha256"]
    if set(recorded_hashes) != BUNDLE_FILES:
        raise ValueError("Bundle must record hashes for the model, preprocessing state, and feature schema")
    for name, expected in recorded_hashes.items():
        if fingerprint(bundle / name) != expected:
            raise ValueError(f"Bundle hash mismatch for {name}")
    schema = read_json(bundle / "feature_schema.json")
    if schema["features"] != config["features"] or schema["categorical_features"] != config["categorical_features"]:
        raise ValueError("Bundle does not match the approved feature schema")
    if schema["required_raw_columns"] != list(DECEMBER_COLUMNS):
        raise ValueError("Bundle does not match the approved raw input schema")
    model = CatBoostRegressor()
    model.load_model(str(bundle / "model.cbm"))
    if model.tree_count_ != config["parameters"]["iterations"] or model.feature_names_ != config["features"]:
        raise ValueError("Serialized model does not match the frozen tree count and features")
    state = joblib.load(bundle / "preprocessing.joblib")
    return model, state["preprocessor"], state["fallback_prior"], metadata


def train_bundle(bundle):
    inspect_bundle()
    config = approved_configuration()
    if bundle.exists():
        raise FileExistsError(f"Bundle already exists: {bundle}. Use a new --bundle path to refit.")
    rows = load_features(DEVELOPMENT)
    date_range = [rows.date.min().date().isoformat(), rows.date.max().date().isoformat()]
    if len(rows) != 48_000 or date_range != [config["training_dates"][0], config["holdout_dates"][1]]:
        raise ValueError("Final training requires all 48,000 January–October development rows")
    targets = load_labels(rows, allow_locked_holdout=True)
    if not (np.isfinite(targets) & targets.gt(0) & np.isfinite(rows.distance) & rows.distance.gt(0)).all():
        raise ValueError("RPM training requires finite positive targets and distances")
    columns = config["features"]
    with threadpool_limits(limits=config["parameters"]["thread_count"]):
        steps = FreightPreprocessor(FeatureConfig(**config["cleaning"])).fit(rows)
        prior = RatePrior(rows, targets)
        matrix = steps.transform(rows).loc[:, columns]
        model = CatBoostRegressor(cat_features=config["categorical_features"], **config["parameters"])
        model.fit(matrix, targets / rows.distance)
        probe = rows.iloc[:PROBE_SIZE]
        before = output_rates(model, steps, prior, probe, columns, source="serialization probe")
        bundle.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=bundle.parent) as temp:
            staging = Path(temp) / "bundle"
            staging.mkdir()
            model.save_model(str(staging / "model.cbm"))
            joblib.dump({"preprocessor": steps, "fallback_prior": prior}, staging / "preprocessing.joblib")
            write_json(staging / "feature_schema.json", {
                "features": columns, "categorical_features": config["categorical_features"],
                "transformed_dtypes": matrix.dtypes.astype(str).to_dict(),
                "required_raw_columns": list(DECEMBER_COLUMNS),
            })
            write_json(staging / "metadata.json", {
                "model_family": config["model_family"], "experiment": config["experiment"],
                "trained_at_utc": datetime.now(timezone.utc).isoformat(), "rows": len(rows),
                "training_dates": date_range, "training_source": str(DEVELOPMENT.relative_to(ROOT)),
                "training_source_sha256": fingerprint(DEVELOPMENT), "parameters": config["parameters"],
                "target": config["target"], "fallback": config["fallback"], "packages": package_versions(),
                "frozen_config_sha256": fingerprint(FROZEN), "probe_rows": len(probe),
                "probe_predictions": before.tolist(),
                "file_sha256": {name: fingerprint(staging / name)
                                for name in sorted(BUNDLE_FILES)},
            })
            loaded, loaded_steps, loaded_prior, _ = load_bundle(staging, config)
            after = output_rates(loaded, loaded_steps, loaded_prior, probe, columns, source="reloaded probe")
            np.testing.assert_array_equal(before.to_numpy(), after.to_numpy())
            staging.rename(bundle)
    print(f"Trained {model.tree_count_} trees on {len(rows):,} labeled rows. Saved {bundle}.")
    print(f"Serialization probe: {len(probe)} predictions matched exactly.")


def ids(frame):
    if frame.load_id.isna().any() or not frame.load_id.is_unique:
        raise ValueError("Submission IDs must be present and unique")
    return set(frame.load_id)


def check_rates(frame):
    rates = pd.to_numeric(frame.predicted_rate, errors="coerce")
    if not (np.isfinite(rates) & rates.gt(0)).all():
        raise ValueError("Submission rates must be finite, numeric and strictly positive")


def validation_predictions(template, rows, rates):
    expected = {f"TE-{number:06d}" for number in range(1, 12_001)}
    if list(template) != ["load_id", "predicted_rate"] or ids(template) != expected or ids(rows) != expected:
        raise ValueError("Template and validation IDs must match all 12,000 expected IDs")
    if not rows.index.equals(rates.index):
        raise ValueError("Predictions must align with validation input rows")
    by_id = pd.Series(rates.to_numpy(), index=rows.load_id)
    return template.assign(predicted_rate=template.load_id.map(by_id))


def validate_outputs(validation, december, template, original_december):
    expected = {f"TE-{number:06d}" for number in range(1, 12_001)}
    if list(validation) != ["load_id", "predicted_rate"] or len(validation) != 12_000 or ids(validation) != expected:
        raise ValueError("Unexpected validation output schema or ID coverage")
    if validation.load_id.tolist() != template.load_id.tolist():
        raise ValueError("Validation output is not in template row order")
    fixed = list(DECEMBER_COLUMNS)
    if list(december) != [*fixed, "predicted_rate"] or len(december) != 31:
        raise ValueError("Unexpected December output schema or row count")
    if not december[fixed].equals(original_december[fixed]):
        raise ValueError("December rows must preserve the original fixed inputs and row order")
    for column, value in zip(fixed[:-1], ["Lexington", "Fort Wayne", "360", "Dry Van", "32000"]):
        if not december[column].astype(str).eq(value).all():
            raise ValueError(f"Unexpected December fixed field: {column}")
    dates = pd.date_range("2025-12-01", periods=31).strftime("%Y-%m-%d").tolist()
    if december.date.tolist() != dates:
        raise ValueError("December output dates must cover December 1–31 in order")
    check_rates(validation)
    check_rates(december)


def predict_submission(bundle, *, check_only=False):
    inspect_bundle()
    config = approved_configuration()
    model, steps, prior, metadata = load_bundle(bundle, config)
    cols = config["features"]
    template = pd.read_csv(TEMPLATE, dtype={"load_id": str})
    original_december = pd.read_csv(DECEMBER, dtype=str)
    rows, december_rows = load_features(VALIDATION), load_features(DECEMBER)
    with threadpool_limits(limits=config["parameters"]["thread_count"]):
        probe = load_features(DEVELOPMENT).iloc[:metadata["probe_rows"]]
        probe_rates = output_rates(model, steps, prior, probe, cols, source="saved serialization probe")
        np.testing.assert_array_equal(probe_rates.to_numpy(), metadata["probe_predictions"])
        final_prediction = output_rates(model, steps, prior, rows, cols, source="final validation")
        december_prediction = output_rates(model, steps, prior, december_rows, cols, source="December")
    validation = validation_predictions(template, rows, final_prediction)
    december = original_december.assign(predicted_rate=december_prediction)
    validate_outputs(validation, december, template, original_december)
    if not check_only:
        for path, frame in [(VALIDATION_OUTPUT, validation), (DECEMBER_OUTPUT, december)]:
            path.parent.mkdir(parents=True, exist_ok=True)
            staged = path.with_suffix(".csv.tmp")
            frame.to_csv(staged, index=False)
            staged.replace(path)
    saved_validation = pd.read_csv(VALIDATION_OUTPUT, dtype={"load_id": str}, float_precision="round_trip")
    saved_december = pd.read_csv(DECEMBER_OUTPUT, dtype=str)
    validate_outputs(saved_validation, saved_december, template, original_december)
    np.testing.assert_array_equal(saved_validation.predicted_rate.to_numpy(), validation.predicted_rate.to_numpy())
    np.testing.assert_array_equal(saved_december.predicted_rate.map(float).to_numpy(), december.predicted_rate.to_numpy())
    print(f"Verified {len(validation):,} template-ordered rates and {len(december)} December rates. Fallbacks: 0.")
    print(f"Validation range: USD {final_prediction.min():,.2f}–{final_prediction.max():,.2f}.")
    print(f"December unique predictions: {december_prediction.nunique()}; range USD "
          f"{december_prediction.min():,.2f}–{december_prediction.max():,.2f}.")


def evaluate_saved_holdout():
    """Reproduce reported metrics using saved independent predictions, without reopening labels."""
    config = approved_configuration()
    path = ARTIFACTS / "holdout_predictions.csv"
    rows = pd.read_csv(path, float_precision="round_trip")
    stored = read_json(ARTIFACTS / "holdout_metrics.json")
    if stored["frozen_config_sha256"] != fingerprint(FROZEN):
        raise ValueError("Recorded evaluation configuration mismatch")
    source = load_features(DEVELOPMENT)
    start, end = config["holdout_dates"]
    expected_rows = source.loc[source.date.between(start, end)]
    if rows.load_id.tolist() != expected_rows.load_id.tolist():
        raise ValueError("Saved evaluation row IDs or order differ from the locked partition")
    if rows.date.tolist() != expected_rows.date.dt.strftime("%Y-%m-%d").tolist():
        raise ValueError("Saved evaluation dates differ from the locked partition")
    np.testing.assert_allclose(rows.residual, rows.predicted_rate - rows.actual_rate, rtol=1e-12, atol=1e-12)
    evaluations = {"champion": rows.predicted_rate, "december_schema": rows.december_schema_predicted_rate}
    comparisons = {name: rows[f"baseline_{name}"] for name in config["baselines"]}
    for label, values in (evaluations | comparisons).items():
        expected = stored[label] if label in evaluations else stored["baselines"][label]
        measured = dollar_metrics(rows.actual_rate, values)
        if measured.keys() != expected.keys():
            raise ValueError(f"Recorded metric keys differ for {label}")
        for key, value in measured.items():
            np.testing.assert_allclose(value, expected[key], rtol=1e-12, atol=1e-12, err_msg=f"{label}.{key}")
    print(json.dumps({name: stored["champion"][name] for name in
                      [config["metrics"]["primary"], *config["metrics"]["secondary"]]}, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["train", "predict", "verify", "evaluate"])
    parser.add_argument("--bundle", type=Path, default=DEFAULT_BUNDLE,
                        help="Use only a trusted local bundle. Its preprocessing state is loaded with Joblib.")
    arguments = parser.parse_args()
    if arguments.command == "train":
        train_bundle(arguments.bundle)
    elif arguments.command == "evaluate":
        evaluate_saved_holdout()
    else:
        predict_submission(arguments.bundle, check_only=arguments.command == "verify")


if __name__ == "__main__":
    main()
