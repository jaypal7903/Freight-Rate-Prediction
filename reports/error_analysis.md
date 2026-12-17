# Independent September–October holdout

The frozen champion achieved **USD 111.44 MAE** across **9,523 loads**, compared with **USD 229.10** for the strongest of the three simple baselines. This is a 51.4% reduction on the same rows. Median absolute error was **USD 39.73**, while RMSE was **USD 631.97**. The upper price tail accounts for most squared error and remains the principal pricing risk.

| Model | MAE | RMSE | Median AE | MAPE | WAPE | R² | Mean signed error |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Frozen CatBoost RPM** | **111.44** | **631.97** | **39.73** | **5.06%** | **4.66%** | **0.829** | **−23.09** |
| Median posted rate | 1,148.92 | 1,569.42 | 926.97 | 70.15% | 48.02% | −0.058 | −366.41 |
| Global median RPM × distance | 256.95 | 684.25 | 139.18 | 11.63% | 10.74% | 0.799 | +38.28 |
| Equipment median RPM × distance | 229.10 | 670.66 | 115.72 | 10.49% | 9.58% | 0.807 | +40.93 |

All price and error amounts are in USD. Signed error is prediction minus actual. Baseline prices, thresholds, and preprocessing were fit on January–August only. All rows, including extreme rates, contribute to these metrics.

## Calibration, residuals, and price tails

![Actual versus predicted rates, residual distribution, and residuals by road mileage](figures/holdout_residual_diagnostics.png)

The median residual was **+USD 9.59**, and the central 90% ranged from **−USD 120.88 to +USD 142.48**. The model overpredicted 5,509 loads (57.9%) by an average of USD 76.36 and underpredicted 4,014 by an average of USD 159.58 in absolute terms. Larger underpredictions outweighed the more frequent overpredictions. The highest posted rate was USD 20,361.89 for a 2,283.4-mile Dry Van load, for which the model predicted USD 4,283.55. Across the holdout, the highest prediction was USD 6,979.14.

![Error by haul length and by training price percentile band](figures/holdout_slice_errors.png)

| Training-price band | Loads | MAE | RMSE | Mean signed error |
| --- | ---: | ---: | ---: | ---: |
| Below P95 (USD 4,930.68) | 8,974 | 70.46 | 220.18 | +16.18 |
| P95 to below P99 | 448 | 165.46 | 473.53 | −34.81 |
| At or above P99 (USD 5,968.61) | 101 | 3,513.34 | 5,688.17 | −3,460.51 |

The 101 extreme-price loads were **1.06%** of the holdout and accounted for **33.4% of absolute error** and **85.9% of squared error**. The supplied fields cannot establish whether these prices reflect valid quotes, special charges, or data errors. For ordinary quote estimation the model improves on historical rules. High-value pricing needs a separate review escalation policy or richer quote-time inputs before operational reliance. This evaluation did not calibrate or change the model.

## Operational slices

| Slice | Loads | MAE | RMSE | Mean signed error |
| --- | ---: | ---: | ---: | ---: |
| September | 4,670 | 110.33 | 615.42 | −18.40 |
| October | 4,853 | 112.51 | 647.51 | −27.60 |
| Dry Van | 5,360 | 111.58 | 654.27 | −26.68 |
| Flatbed | 1,770 | 106.12 | 506.49 | −9.84 |
| Reefer | 2,393 | 115.07 | 663.95 | −24.85 |
| Under 250 miles | 550 | 23.94 | 104.26 | +1.61 |
| 250–499 miles | 1,539 | 55.78 | 270.08 | −18.84 |
| 500–999 miles | 2,973 | 77.51 | 366.88 | −9.61 |
| 1,000–1,999 miles | 2,927 | 150.32 | 825.76 | −33.77 |
| 2,000 miles or more | 1,534 | 190.25 | 916.73 | −41.96 |
| Known directional route | 9,502 | 111.58 | 632.66 | −23.19 |
| Unseen directional route | 21 | 47.20 | 66.82 | +21.93 |
| Positive weight | 9,399 | 111.43 | 635.46 | −23.55 |
| Missing weight | 65 | 78.28 | 108.96 | −15.89 |
| Nonpositive weight | 59 | 149.67 | 351.25 | +42.79 |
| Missing market index | 73 | 98.98 | 307.22 | +74.58 |

Similar monthly MAE coexists with greater negative bias in October. Dollar errors grow with mileage. Nonpositive weights are a small and higher-error slice, and the imputation policy preserved every row. Market-index status is a population descriptor since the champion excludes market index. The unseen-route sample is too small to establish an advantage on unfamiliar lanes. All holdout cities were present in January–August.

## December inputs and feature importance

The same model produced **exactly identical dollar predictions** on all 9,523 rows after restricting inputs to pickup, delivery, distance, equipment, weight, and date. The evaluation needed no fallback. This establishes schema compatibility for the fixed December lane. Accuracy in December remains unknown.

CatBoost’s native PredictionValuesChange importance attributed **48.4%** to distance and its two transforms together, **27.6%** to equipment, **13.8%** to weight terms and flags, and **10.1%** to pickup and delivery. This describes variation in fitted rate-per-mile predictions. The correlated distance terms share importance and mileage also enters the explicit dollar conversion. The importances do not establish causal effects. I used native importance to avoid scoring additional perturbed versions of the locked holdout.

## Limits on generalization

- Within-year temporal and market shifts remain relevant even with similar September and October MAE. The training history spans eight months of one year, which limits evidence about annual seasonality and future price regimes.
- November–December final validation has eight cities absent from labeled development. The earlier city stress test demonstrates behavior under a simulated cold-start scenario, while the locked holdout has no unseen cities.
- The fixed December file omits market index and quote signal. Removing those fields in the simulation verifies the contract. Future market conditions remain unobserved.
- The official Spotter metric remains unknown. This internal evaluation uses the frozen dollar MAE and six secondary metrics.
- The extreme-price tail has uncertain provenance and dominates RMSE. The analysis retained it and used thresholds fixed from training labels.

[Aggregate metrics](../artifacts/holdout_metrics.json) · [Frozen model selection](model_selection.md). The row-level holdout CSV stays in the private workspace.
