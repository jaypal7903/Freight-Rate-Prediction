"""Small fixed-estimator ablation on development folds only. No tuning."""

import json

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.data import DECEMBER, DECEMBER_COLUMNS, DEVELOPMENT, VALIDATION, load_features, load_labels
from src.features import COORDINATES
from src.preflight import ROOT, inspect_bundle
from src.preprocessing import FeatureConfig, FreightPreprocessor
from src.splits import DEVELOPMENT_FOLDS, LOCKED_HOLDOUT, city_cold_start
from src.validation import dollar_metrics, slice_metrics


GROUPS = {
    "distance": ["distance"],
    "nonlinear_distance": ["log_distance", "sqrt_distance"],
    "equipment": ["equipment"],
    "weight": ["weight", "weight_distance", "weight_missing", "weight_nonpositive"],
    "city": ["pickup", "delivery"],
    "lane": ["lane"],
    "coordinates": list(COORDINATES),
    "coordinate_differences": ["delta_lat", "delta_lon"],
    "geographic_distance": ["haversine_miles", "road_to_haversine"],
    "weekday": ["day_of_week", "is_weekend"],
    "cyclical_calendar": ["day_of_week_sin", "day_of_week_cos", "annual_sin", "annual_cos"],
    "holiday": ["is_us_federal_holiday_observed"],
}
CATEGORIES = {"equipment", "pickup", "delivery", "lane", "day_of_week"}


def fixed_estimator(columns):
    categories = [name for name in columns if name in CATEGORIES]
    numeric = [name for name in columns if name not in CATEGORIES]
    transformation = ColumnTransformer([
        ("numeric", make_pipeline(SimpleImputer(strategy="median", keep_empty_features=True),
                                  StandardScaler()), numeric),
        ("categorical", OneHotEncoder(handle_unknown="ignore"), categories),
    ])
    return make_pipeline(transformation, Ridge(alpha=10, solver="lsqr"))


def predictions(estimator, features):
    return pd.Series(estimator.predict(features), index=features.index)


def evaluate(train, evaluation, *, include_slices):
    preprocessor = FreightPreprocessor().fit(train)
    x_train = preprocessor.transform(train)
    x_eval = preprocessor.transform(evaluation)
    x_reduced = preprocessor.transform(evaluation.loc[:, list(DECEMBER_COLUMNS)])
    pd.testing.assert_frame_equal(x_eval, x_reduced)
    y_train, y_eval = load_labels(train), load_labels(evaluation)

    scores = {}
    columns = [column for names in GROUPS.values() for column in names]
    variants = {"distance_only": GROUPS["distance"], "all_safe_groups": columns}
    variants.update({f"without_{name}": [column for column in columns if column not in excluded]
                     for name, excluded in GROUPS.items() if name != "distance"})
    for name, selected in variants.items():
        model = fixed_estimator(selected).fit(x_train, y_train)
        predicted = predictions(model, x_reduced)
        scores[name] = dollar_metrics(y_eval, predicted)
        if name == "all_safe_groups":
            default_pred = predicted
            pd.testing.assert_series_equal(predicted, predictions(model, x_eval))
            if include_slices:
                scores[name]["slices"] = slice_metrics(evaluation, x_eval, y_eval, predicted)
    absolute = FreightPreprocessor(FeatureConfig(negative_weight_policy="absolute")).fit(train)
    absolute_model = fixed_estimator(columns).fit(absolute.transform(train), y_train)
    absolute_pred = predictions(absolute_model, absolute.transform(evaluation))
    negative = evaluation.weight.lt(0)
    return {
        "train_rows": len(train), "evaluation_rows": len(evaluation),
        "train_from_to": [str(train.date.min().date()), str(train.date.max().date())],
        "evaluation_from_to": [str(evaluation.date.min().date()), str(evaluation.date.max().date())],
        "december_feature_and_prediction_parity_rows": len(evaluation),
        "scores": scores,
        "absolute_weight": dollar_metrics(y_eval, absolute_pred),
        "negative_weight_slice": {
            "missing_policy": dollar_metrics(y_eval[negative], default_pred[negative]),
            "absolute_policy": dollar_metrics(y_eval[negative], absolute_pred[negative]),
        } if negative.any() else {"rows": 0},
    }


def main():
    inspect_bundle()
    development = load_features(DEVELOPMENT)
    folds = {}
    for window in DEVELOPMENT_FOLDS:
        train, evaluation = window.partition(development)
        folds[window.name] = evaluate(train, evaluation, include_slices=True)
    train, evaluation = DEVELOPMENT_FOLDS[-1].partition(development)
    cold_train, cold_evaluation, cities = city_cold_start(train, evaluation)
    cold = evaluate(cold_train, cold_evaluation, include_slices=False)
    cold["withheld_cities"] = cities
    cold["removed_training_rows"] = len(train) - len(cold_train)

    locked_train, locked_evaluation = LOCKED_HOLDOUT.partition(development)
    default = FreightPreprocessor().fit(train)
    december = default.transform(load_features(DECEMBER))
    validation = default.transform(load_features(VALIDATION))
    optional = FreightPreprocessor(FeatureConfig(include_market_index=True, include_quote_signal=True)).fit(train)
    optional_full = optional.transform(evaluation)
    optional_reduced = optional.transform(evaluation.loc[:, list(DECEMBER_COLUMNS)])
    result = {
        "estimator": "Fixed Ridge alpha=10, LSQR, one-hot categorical inputs, fold-local median and scaling",
        "development": folds,
        "cold_start": cold,
        "locked_partition_features_only": {"train_rows": len(locked_train), "evaluation_rows": len(locked_evaluation)},
        "inference_checks": {
            "december_rows": len(december), "validation_rows": len(validation),
            "december_coordinate_endpoints_complete": int(december[list(COORDINATES)].notna().all(axis=1).sum()),
            "optional_missing_full": {name: int(optional_full[name].isna().sum())
                                      for name in ("market_index", "quote_signal")},
            "optional_missing_reduced": {name: int(optional_reduced[name].isna().sum())
                                         for name in ("market_index", "quote_signal")},
        },
    }
    output = ROOT / "artifacts" / "feature_study.json"
    output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"Wrote {output.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
