"""Alignment-safe dollar metrics for chronological experiments."""

import numpy as np
import pandas as pd


def dollar_metrics(actual, predicted):
    if not actual.index.equals(predicted.index) or actual.empty:
        raise ValueError("Metrics require identical nonempty row indices")
    if not np.isfinite(actual).all() or not np.isfinite(predicted).all():
        raise ValueError("Metrics require finite actual and predicted values")
    residual = predicted - actual
    absolute = residual.abs()
    denominator = actual.abs().sum()
    total_variation = (actual - actual.mean()).pow(2).sum()
    return {
        "rows": len(actual), "mae": float(absolute.mean()),
        "rmse": float(np.sqrt(residual.pow(2).mean())),
        "median_ae": float(absolute.median()),
        "mape_pct": float(100 * (absolute / actual.abs()).mean()) if actual.ne(0).all() else None,
        "wape_pct": float(100 * absolute.sum() / denominator) if denominator else None,
        "r2": float(1 - residual.pow(2).sum() / total_variation) if total_variation else None,
        "mean_signed_error": float(residual.mean()),
    }


def slice_metrics(rows, features, actual, predicted):
    slices = {
        "month": rows.date.dt.strftime("%Y-%m"),
        "equipment": rows.equipment,
        "haul": pd.cut(rows.distance, [0, 250, 500, 1000, 2000, np.inf], right=False),
        "city_support": (features.pickup.eq("__UNKNOWN__") | features.delivery.eq("__UNKNOWN__"))
        .map({True: "unseen", False: "seen"}),
        "lane_support": features.lane.eq("__UNKNOWN__").map({True: "unseen", False: "seen"}),
        "weight_status": pd.Series(np.select(
            [rows.weight.isna(), rows.weight.le(0).fillna(False)], ["missing", "nonpositive"],
            default="positive"), index=rows.index),
    }
    if "market_index" in rows:
        slices["market_index_status"] = rows.market_index.isna().map({True: "missing", False: "present"})
    return {
        name: {str(key): dollar_metrics(actual.loc[items.index], predicted.loc[items.index])
               for key, items in series.groupby(series, observed=True)}
        for name, series in slices.items()
    }
