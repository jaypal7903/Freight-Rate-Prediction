"""Render evaluation figures from saved predictions and metrics only."""

import json

import matplotlib
import numpy as np
import pandas as pd

from src.preflight import ROOT

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main():
    artifacts = ROOT / "artifacts"
    rows = pd.read_csv(artifacts / "holdout_predictions.csv")
    metrics = json.loads((artifacts / "holdout_metrics.json").read_text(encoding="utf-8"))
    figures = ROOT / "reports" / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "axes.axisbelow": True,
                         "axes.labelcolor": "#1B3543", "text.color": "#1B3543", "font.size": 10,
                         "grid.color": "#DFE8EB", "figure.facecolor": "white"})
    blue, orange = "#006D87", "#AB471D"
    threshold = metrics["training_target_threshold_usd"]["p99"]
    extreme = rows.actual_rate.ge(threshold)

    def save(figure, name):
        for extension in ("png", "svg"):
            figure.savefig(figures / f"{name}.{extension}", dpi=220)
        plt.close(figure)

    figure, axes = plt.subplots(1, 3, figsize=(13.5, 4.8), layout="constrained")
    figure.suptitle("September–October 2025 holdout  |  9,523 loads", fontsize=16, fontweight="bold")
    for mask, color, alpha in ((~extreme, blue, .22), (extreme, orange, .65)):
        axes[0].scatter(rows.actual_rate[mask], rows.predicted_rate[mask], s=9, alpha=alpha, color=color,
                        edgecolors="none", rasterized=True)
        axes[2].scatter(rows.distance[mask], rows.residual[mask], s=8, alpha=alpha, color=color,
                        edgecolors="none", rasterized=True)
    limits = (min(rows.actual_rate.min(), rows.predicted_rate.min()),
              max(rows.actual_rate.max(), rows.predicted_rate.max()))
    axes[0].plot(limits, limits, linestyle="--", color="#415763", linewidth=1)
    axes[0].set(xscale="log", yscale="log", xlim=limits, ylim=limits,
                title="Actual and predicted rates", xlabel="Actual rate (USD)", ylabel="Predicted rate (USD)")
    left, right = rows.residual.quantile([.01, .99])
    axes[1].hist(rows.residual[rows.residual.between(left, right)], bins=45, color=blue)
    axes[1].axvline(0, linestyle="--", color="#415763", linewidth=1)
    axes[1].axvline(rows.residual.median(), color=orange, linewidth=2, label="Median residual")
    axes[1].legend(frameon=False, fontsize=9)
    axes[1].set(title="Residual distribution, central 98%", xlabel="Prediction minus actual (USD)", ylabel="Loads")
    axes[2].set_yscale("symlog", linthresh=100)
    axes[2].axhline(0, linestyle="--", color="#415763", linewidth=1)
    axes[2].scatter([], [], s=16, color=orange, label="At or above training price P99")
    axes[2].legend(frameon=False, fontsize=8, loc="lower left")
    axes[2].set(title="Residuals by distance, full range", xlabel="Road miles",
                ylabel="Prediction minus actual (USD, symlog)")
    for axis in axes:
        axis.grid(axis="y")
    save(figure, "holdout_residual_diagnostics")

    figure, axes = plt.subplots(1, 2, figsize=(10.6, 4.5), layout="constrained")
    figure.suptitle("Holdout errors by haul length and target value", fontsize=15, fontweight="bold")
    haul_labels = ["<250", "250–499", "500–999", "1,000–1,999", "2,000+"]
    haul = list(metrics["slices"]["haul"].values())
    x = np.arange(len(haul))
    axes[0].bar(x, [item["mae"] for item in haul], color=blue, label="MAE")
    axes[0].plot(x, [item["mean_signed_error"] for item in haul], color=orange, marker="o", label="Mean signed error")
    axes[0].axhline(0, color="#415763", linewidth=1)
    axes[0].set_xticks(x, haul_labels)
    axes[0].set(xlabel="Road miles", ylabel="Error (USD)")
    axes[0].legend(frameon=False)
    keys = ["below_training_p95", "training_p95_to_p99", "at_or_above_training_p99"]
    bands = [metrics["target_slices"][key] for key in keys]
    bars = axes[1].bar(["Below P95", "P95 to P99", "P99 and above"], [item["mae"] for item in bands],
                       color=[blue, blue, orange])
    axes[1].bar_label(bars, labels=[f"{item['mae']:,.0f} USD" for item in bands], padding=4)
    axes[1].set(xlabel="Training price percentile bands", ylabel="MAE (USD)", ylim=(0, max(item["mae"] for item in bands) * 1.14))
    for axis in axes:
        axis.grid(axis="y")
    save(figure, "holdout_slice_errors")


if __name__ == "__main__":
    main()
