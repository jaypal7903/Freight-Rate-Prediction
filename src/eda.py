"""Reproduce the EDA profile and figures from the immutable assessment inputs."""

import csv
import json
from datetime import date

import matplotlib
import numpy as np
import pandas as pd

from src.preflight import ROOT, inspect_bundle

matplotlib.use("Agg")
import matplotlib.pyplot as plt


CUTOFF = date(2025, 9, 1)
SOURCE = ROOT / "other"
FIGURES = ROOT / "reports" / "figures"
PROFILE = ROOT / "artifacts" / "data_profile.json"
NUMERIC = ["distance", "weight", "market_index", "quote_signal"]
HAUL_EDGES = [0, 250, 500, 1000, 1500, 2000, np.inf]
HAUL_NAMES = ["<250", "250–499", "500–999", "1,000–1,499", "1,500–1,999", "2,000+"]


def development_labels(path, eligible_ids):
    """Parse posted_rate only after verifying that a row predates the holdout."""
    records = {}
    with path.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            if row["load_id"] in eligible_ids and date.fromisoformat(row["date"]) < CUTOFF:
                records[row["load_id"]] = row["posted_rate"]
    if set(records) != eligible_ids:
        raise ValueError("Target rows and eligible development IDs differ")
    return pd.to_numeric(pd.Series(records), errors="coerce")


def read_features(path):
    frame = pd.read_csv(path, usecols=lambda column: column != "posted_rate")
    frame["date"] = pd.to_datetime(frame["date"], format="%Y-%m-%d", errors="coerce")
    return frame


def describe(series):
    clean = series.dropna()
    return {
        "n": len(clean),
        "mean": clean.mean(), "sd": clean.std(),
        **{key: clean.quantile(q) for key, q in
           zip(["min", "p01", "p10", "p25", "median", "p75", "p90", "p99", "max"],
               [0, .01, .1, .25, .5, .75, .9, .99, 1])},
    }


def audit(frame):
    numeric = frame.select_dtypes("number")
    missing_patterns = frame.isna().apply(
        lambda row: "+".join(row.index[row]) or "complete", axis=1
    ).value_counts()
    result = {
        "feature_shape_including_id": list(frame.shape),
        "dtypes": frame.dtypes.astype(str).to_dict(),
        "missing": frame.isna().sum().to_dict(),
        "missing_patterns": missing_patterns.to_dict(),
        "duplicate_id_rows": int(frame.load_id.duplicated(keep=False).sum()),
        "duplicate_feature_rows": int(frame.drop(columns="load_id").duplicated(keep=False).sum()),
        "nonfinite_present": (numeric.notna() & ~np.isfinite(numeric)).sum().to_dict(),
        "negative_weight": int(frame.weight.lt(0).sum()),
        "zero_weight": int(frame.weight.eq(0).sum()),
        "weight_above_80000_screen": int(frame.weight.gt(80000).sum()),
        "nonpositive_distance": int(frame.distance.le(0).sum()),
        "same_city_rows": int(frame.pickup.eq(frame.delivery).sum()),
        "coordinate_out_of_bounds": {
            column: int(frame[column].abs().gt(limit).sum())
            for column, limit in [("pickup_lat", 90), ("pickup_lon", 180),
                                  ("delivery_lat", 90), ("delivery_lon", 180)]
        },
        "first_date": str(frame.date.min().date()),
        "last_date": str(frame.date.max().date()),
        "unique_dates": int(frame.date.nunique()),
        "invalid_or_missing_date": int(frame.date.isna().sum()),
        "days_missing_inside_observed_range": int(
            (frame.date.max() - frame.date.min()).days + 1 - frame.date.nunique()
        ),
        "equipment_share": frame.equipment.value_counts(normalize=True).to_dict(),
        "numeric": {column: describe(frame[column]) for column in NUMERIC},
    }
    return result


def geo_audit(frame):
    endpoints = pd.concat([
        frame[[side, f"{side}_lat", f"{side}_lon"]].set_axis(["city", "lat", "lon"], axis=1)
        for side in ("pickup", "delivery")
    ], ignore_index=True)
    points = endpoints.drop_duplicates()
    per_city = points.groupby("city").size()
    per_point = points.groupby(["lat", "lon"]).size()
    # Exact equality diagnoses internal encoding consistency. No geocoding is used.
    lat1, lon1, lat2, lon2 = np.radians(
        frame[["pickup_lat", "pickup_lon", "delivery_lat", "delivery_lon"]].to_numpy()
    ).T
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    great_circle = 3958.76 * 2 * np.arcsin(np.sqrt(np.clip(a, 0, 1)))
    return {
        "cities": int(per_city.size),
        "cities_with_multiple_exact_pairs": per_city[per_city.gt(1)].to_dict(),
        "coordinate_pairs_shared_by_cities": int(per_point.gt(1).sum()),
        "rows_distance_below_95pct_of_great_circle": int((frame.distance < .95 * great_circle).sum()),
        "rows_with_zero_great_circle_distance": int((great_circle == 0).sum()),
    }


def support(reference, comparison):
    known_cities = set(reference.pickup) | set(reference.delivery)
    known_lanes = set(zip(reference.pickup, reference.delivery))
    pickup = ~comparison.pickup.isin(reference.pickup)
    delivery = ~comparison.delivery.isin(reference.delivery)
    absent = ~comparison.pickup.isin(known_cities) | ~comparison.delivery.isin(known_cities)
    unseen_lane = pd.Series(
        [(a, b) not in known_lanes for a, b in zip(comparison.pickup, comparison.delivery)],
        index=comparison.index,
    )
    return {
        "rows": len(comparison),
        "absent_cities_either_role": sorted((set(comparison.pickup) | set(comparison.delivery)) - known_cities),
        "unseen_pickup_role": comparison.loc[pickup, "pickup"].value_counts().to_dict(),
        "unseen_delivery_role": comparison.loc[delivery, "delivery"].value_counts().to_dict(),
        "rows_either_role_unseen": int((pickup | delivery).sum()),
        "rows_either_city_absent": int(absent.sum()),
        "rows_unseen_directional_lane": int(unseen_lane.sum()),
        "distinct_directional_lanes": int(comparison[["pickup", "delivery"]].drop_duplicates().shape[0]),
        "distinct_unseen_directional_lanes": int(
            comparison.loc[unseen_lane, ["pickup", "delivery"]].drop_duplicates().shape[0]
        ),
        "rows_unseen_lane_with_both_cities_known": int((unseen_lane & ~absent).sum()),
    }


def target_summary(frame):
    frame = frame.copy()
    frame["haul"] = pd.cut(frame.distance, HAUL_EDGES, labels=HAUL_NAMES, right=False)
    frame["valid_weight"] = frame.weight.where(frame.weight.gt(0))
    frame["weight_band"] = pd.cut(frame.valid_weight, [0, 20000, 30000, 40000, np.inf], right=False)
    frame["week"] = frame.date.dt.to_period("W-SUN").astype(str).str[:10]
    measure = ["posted_rate", "rate_per_mile"]

    def grouped(keys):
        return (frame.groupby(keys, observed=True).agg(
            n=("posted_rate", "size"), miles=("distance", "median"),
            rate=("posted_rate", "median"), rpm=("rate_per_mile", "median"),
            rate_p25=("posted_rate", lambda x: x.quantile(.25)),
            rate_p75=("posted_rate", lambda x: x.quantile(.75)),
            rpm_p25=("rate_per_mile", lambda x: x.quantile(.25)),
            rpm_p75=("rate_per_mile", lambda x: x.quantile(.75)),
        ).reset_index())

    monthly_correlation = {}
    for month, rows in frame.groupby("month"):
        monthly_correlation[month] = {
            "rows": len(rows),
            **{target: {
                "pairs": int(rows[["quote_signal", target]].dropna().shape[0]),
                **{method: rows.quote_signal.corr(rows[target], method=method)
                   for method in ("pearson", "spearman")},
            } for target in measure},
        }

    lanes = grouped(["pickup", "delivery"])
    reverse = lanes.rename(columns={"pickup": "delivery", "delivery": "pickup",
                                   "n": "reverse_n", "rpm": "reverse_rpm", "miles": "reverse_miles"})
    paired = lanes.merge(reverse[["pickup", "delivery", "reverse_n", "reverse_rpm", "reverse_miles"]],
                         on=["pickup", "delivery"])
    paired = paired.loc[(paired.pickup < paired.delivery) & paired.n.ge(30) & paired.reverse_n.ge(30)].copy()
    paired["absolute_rpm_gap"] = (paired.rpm - paired.reverse_rpm).abs()
    result = {
        "target": describe(frame.posted_rate),
        "rate_per_mile": describe(frame.rate_per_mile),
        "relationships": frame[["distance", "valid_weight", "quote_signal", *measure]]
        .corr(method="spearman").to_dict(),
        "quote_signal_by_month": monthly_correlation,
        "lanes_with_30_each_direction": len(paired),
        "largest_directional_gaps": paired.nlargest(10, "absolute_rpm_gap").to_dict("records"),
        "top_volume_lanes": lanes.nlargest(15, "n").to_dict("records"),
    }
    for label, keys in {
        "haul": "haul", "equipment": "equipment", "equipment_by_haul": ["equipment", "haul"],
        "weight": "weight_band", "weight_by_haul": ["haul", "weight_band"],
        "origin": "pickup", "destination": "delivery", "month": "month", "week": "week",
        "weekday": frame.date.dt.day_name().rename("weekday"),
    }.items():
        table = grouped(keys)
        for column in table.select_dtypes("category"):
            table[column] = table[column].astype(str)
        result[label] = table.to_dict("records")
    for column in measure:
        cutoff = frame[column].quantile(.99)
        tail = frame.loc[frame[column].gt(cutoff)]
        result["high_rpm" if column == "rate_per_mile" else "high_rate"] = {
            "strictly_above_p99": len(tail), "median_distance": tail.distance.median(),
            "haul_counts": tail.haul.value_counts().to_dict(),
        }
    return result


def monthly_features(frame):
    return {
        month: {
            "rows": len(rows),
            "numeric": {column: describe(rows[column]) for column in NUMERIC},
            "equipment_share": rows.equipment.value_counts(normalize=True).to_dict(),
            "nonpositive_weight": int(rows.weight.le(0).sum()),
            "distinct_pickups": int(rows.pickup.nunique()),
            "distinct_deliveries": int(rows.delivery.nunique()),
            "distinct_lanes": int(rows[["pickup", "delivery"]].drop_duplicates().shape[0]),
        }
        for month, rows in frame.groupby("month")
    }


def json_default(value):
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(f"Unexpected profile value {type(value)}")


def build_profile():
    inspect_bundle()
    labeled = SOURCE / "train-test.csv"
    full = read_features(labeled)
    final = read_features(SOURCE / "validation.csv")
    december = pd.read_csv(SOURCE / "december-chart-inputs.csv")
    headers = {path.name: pd.read_csv(path, nrows=0).columns.tolist()
               for path in [labeled, SOURCE / "validation.csv", SOURCE / "december-chart-inputs.csv"]}
    if full.columns.tolist() != final.columns.tolist() or "posted_rate" in headers["validation.csv"]:
        raise ValueError("Unexpected development/submission schema")
    audits = {key: audit(value) for key, value in [("full_development", full), ("final_validation", final)]}
    for frame in (full, final):
        frame["month"] = frame.date.dt.strftime("%Y-%m")
    eligible = full.loc[full.date.lt(pd.Timestamp(CUTOFF))].copy()
    eligible["posted_rate"] = eligible.load_id.map(development_labels(labeled, set(eligible.load_id)))
    valid_rates = eligible.posted_rate.gt(0) & np.isfinite(eligible.posted_rate)
    valid_distances = eligible.distance.gt(0) & np.isfinite(eligible.distance)
    analyzed = eligible.loc[valid_rates & valid_distances].copy()
    analyzed["rate_per_mile"] = analyzed.posted_rate / analyzed.distance
    comparison_features = set(final) - {"load_id", "month"}
    return {
        "scope": {"holdout_start": CUTOFF.isoformat(), "eligible_target_rows": len(eligible),
                  "locked_rows": int(full.date.ge(pd.Timestamp(CUTOFF)).sum()),
                  "invalid_or_missing_eligible_targets": int((~valid_rates).sum()),
                  "eligible_non_numeric_or_missing_targets": int(eligible.posted_rate.isna().sum()),
                  "eligible_zero_targets": int(eligible.posted_rate.eq(0).sum()),
                  "eligible_negative_targets": int(eligible.posted_rate.lt(0).sum()),
                  "eligible_invalid_distances": int((~valid_distances).sum()),
                  "target_rows_analyzed": len(analyzed)},
        "headers": headers,
        "raw_shapes": {name: [len(frame), len(headers[name])] for name, frame in
                       [(labeled.name, full), ("validation.csv", final), ("december-chart-inputs.csv", december)]},
        "quality": audits,
        "shared_id_count": len(set(full.load_id) & set(final.load_id)),
        "geography": {"full_development": geo_audit(full), "final_validation": geo_audit(final),
                      "combined": geo_audit(pd.concat([full, final], ignore_index=True))},
        "support": {
            "final_vs_full_development": support(full, final),
            "final_vs_jan_aug": support(eligible, final),
            "holdout_vs_jan_aug": support(eligible, full.loc[full.date.ge(pd.Timestamp(CUTOFF))]),
        },
        "december": {
            "features": [column for column in december if column != "predicted_rate"],
            "missing_validation_features": sorted(comparison_features - set(december)),
            "placeholder_count": int(december.predicted_rate.isna().sum()),
            "fixed_inputs": december.drop(columns=["date", "predicted_rate"]).iloc[0].to_dict(),
            "distinct_fixed_rows": len(december.drop(columns=["date", "predicted_rate"]).drop_duplicates()),
            "jan_aug_matching_lane": int((eligible.pickup.eq("Lexington") & eligible.delivery.eq("Fort Wayne")).sum()),
            "jan_aug_matching_lane_equipment": int(
                (eligible.pickup.eq("Lexington") & eligible.delivery.eq("Fort Wayne") & eligible.equipment.eq("Dry Van")).sum()
            ),
        },
        "monthly_features": monthly_features(pd.concat([full, final], ignore_index=True)),
        "jan_aug_target_analysis": target_summary(analyzed),
    }


def plot_profile(profile):
    FIGURES.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 10, "axes.spines.top": False,
        "axes.spines.right": False, "axes.axisbelow": True, "axes.labelcolor": "#172B39",
        "text.color": "#172B39", "xtick.color": "#354C5B", "ytick.color": "#354C5B",
        "axes.edgecolor": "#A0B0B8", "grid.color": "#DEE6EA",
    })
    blue, orange, teal = "#005E91", "#AE4C18", "#087B72"
    targets = profile["jan_aug_target_analysis"]

    def save(figure, name, title, subtitle):
        figure.suptitle(title, x=.015, y=.98, ha="left", fontweight="bold", fontsize=16)
        figure.text(.015, .90, subtitle, fontsize=9, color="#354C5B")
        figure.tight_layout(rect=(0, 0, 1, .88))
        for extension in ("png", "svg"):
            figure.savefig(FIGURES / f"{name}.{extension}", dpi=230, facecolor="white")
        plt.close(figure)

    figure, axes = plt.subplots(1, 2, figsize=(11.5, 4.8))
    haul = pd.DataFrame(targets["haul"])
    x = np.arange(len(haul))
    for axis, metric, label in zip(axes, ["rate", "rpm"], ["Posted rate (USD)", "Rate per mile (USD)"]):
        axis.fill_between(x, haul[f"{metric}_p25"], haul[f"{metric}_p75"], color=blue, alpha=.16, label="Middle 50%")
        axis.plot(x, haul[metric], color=blue, marker="o", label="Median")
        axis.set_xticks(x, haul.haul, rotation=25, ha="right")
        axis.set_xlabel("Distance band (miles)")
        axis.set_ylabel(label)
        axis.grid(axis="y")
    axes[0].legend(frameon=False)
    save(figure, "pricing_by_distance", "Total rate rises with distance as rate per mile falls",
         "January–August 2025 labeled development loads  |  Observed medians and interquartile ranges")

    figure, axis = plt.subplots(figsize=(10, 4.7))
    correlations = targets["quote_signal_by_month"]
    labels = [pd.Timestamp(month).strftime("%b") for month in correlations]
    for metric, color, label in [("posted_rate", blue, "Posted rate"), ("rate_per_mile", orange, "Rate per mile")]:
        for method, linestyle in [("pearson", "-"), ("spearman", "--")]:
            axis.plot(labels, [row[metric][method] for row in correlations.values()], marker="o",
                      color=color, linestyle=linestyle, label=f"{label} · {method.title()}")
    axis.axhline(0, color="#657985", linewidth=1)
    axis.set_ylabel("Correlation with quote_signal")
    axis.set_ylim(-1, 1)
    axis.grid(axis="y")
    axis.legend(frameon=False, ncol=2, loc="lower center", bbox_to_anchor=(.5, 1.01))
    save(figure, "quote_signal_stability", "The quote signal changes its relationship with price",
         "January–August 2025 labeled development loads  |  Correlations computed separately within each month")

    figure, axes = plt.subplots(1, 2, figsize=(11.5, 4.5))
    monthly = profile["monthly_features"]
    x = np.arange(len(monthly))
    for axis, feature, color, label in zip(axes, ["market_index", "quote_signal"], [teal, orange], ["Market index", "Quote signal"]):
        stats = pd.DataFrame([row["numeric"][feature] for row in monthly.values()])
        axis.axvspan(7.5, 9.5, color="#DEE6EA", alpha=.85, label="Locked holdout")
        axis.axvspan(9.5, 11.5, color="#FCE7D6", alpha=.65, label="Final validation")
        axis.fill_between(x, stats.p10, stats.p90, color=color, alpha=.18, label="10th–90th percentiles")
        axis.plot(x, stats["median"], color=color, marker="o", label="Median")
        axis.set_xticks(x, [pd.Timestamp(month).strftime("%b") for month in monthly])
        axis.set_ylabel(label)
        axis.grid(axis="y")
    axes[0].legend(frameon=False, fontsize=8)
    save(figure, "monthly_feature_drift", "Market conditions and quote-signal spread shift over time",
         "Features only  |  2025 monthly distributions  |  Missing values excluded from percentiles")


def main():
    profile = build_profile()
    PROFILE.parent.mkdir(parents=True, exist_ok=True)
    PROFILE.write_text(json.dumps(profile, indent=2, default=json_default, allow_nan=False) + "\n", encoding="utf-8")
    plot_profile(profile)
    print(f"Wrote {PROFILE.relative_to(ROOT)} and {FIGURES.relative_to(ROOT)}/")


if __name__ == "__main__":
    main()
