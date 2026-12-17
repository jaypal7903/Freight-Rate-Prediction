# Freight rate model experiments

**Recommendation.** Advance the unweighted depth-6 CatBoost model that predicts rate per mile from group A. Convert predictions back to dollars using each load’s road mileage. It had the lowest eligible mean chronological MAE (**USD 141.04**), scored **USD 111.48** on the unseen-city stress set, and gave identical predictions with the six December inputs. Keep the equipment rate-per-mile prior as a simple benchmark and fallback reference. The equipment-prior residual CatBoost is the strongest challenger on the city stress set. Final candidate selection is subject to the locked evaluation.

## Protocol

Training and chronological evaluation follow the two designated windows. Fold 1 trains on January–April and evaluates May–June. Fold 2 trains on January–June and evaluates July–August. September–October features and labels are excluded from the experiment matrices. The supplemental cold-start evaluation withholds the same eight training cities from Phase 3 and scores 2,524 later loads. Final validation is excluded. A fixed, seeded 75/25 random split of January–August is used only for the paired quote-signal diagnostic.

Every preprocessor, price prior, imputer, and encoder is fit on the corresponding training partition. The default converts negative or zero weight to missing for imputation and keeps missing and invalid flags. Geographic features use the training-only city lookup. Unknown categories have defined fallbacks. The group definitions are:

| Group | Inputs |
| --- | --- |
| A | Road distance and nonlinear distance terms, equipment, cleaned weight and weight interactions, pickup and delivery |
| B | A plus coordinates, coordinate deltas, Haversine miles, and road/direct distance ratio |
| C | B plus weekday, weekend, cyclical calendar, and observed U.S. federal holiday |
| D | C plus market index and a missingness flag |
| E | C plus quote signal and a missingness flag |
| F | C plus both signals and their missingness flags |

D, E, and F are diagnostic only because quote-time provenance is unresolved. Chronological results for eligible configurations drive the recommendation. Early stopping uses the corresponding development evaluation partition. For transformed targets the stopping metric is MAE in that target space. Reported metrics are always in dollars or explicitly labeled percentage units. The log target uses training-residual smearing as a mean-bias correction, which is an approximate in-sample correction. The residual target subtracts an equipment-specific median rate-per-mile prior fit on the training partition and adds it back at prediction. All target formulations retain each evaluation load. Tail slices use the training target’s 99th percentile as the cutoff.

The runner limits numeric libraries and tree estimators to three threads and uses seed 42. The results CSV includes the overall, December-schema, and slice metrics. The JSON records configurations, fitted iteration counts, timings, fold means and population standard deviations, and failed or interrupted attempts. Fit time includes learned preprocessing and true model fitting, plus evaluation transformation for early stopping. Inference time includes feature transformation and prediction for learned models. Both measures are batch timings from this host.

Dollar MAE is the provisional primary metric. RMSE emphasizes tail errors, median absolute error describes the typical load, MAPE gives equal weight to each relative error, and WAPE divides total absolute error by total actual dollars. Signed error is prediction minus actual. Fold summaries weight both chronological windows equally. Their standard deviations describe variability across two observed windows. The same windows were used for early stopping and comparisons, so final generalization still requires the locked holdout.

The city stress fits use the tree count picked on the earlier May–June fold and do not early-stop on July–August stress labels. Both random diagnostic fits use the same fixed tree budget.

## Chronological and cold-start results

All amounts are USD. The cold-start scores come from a separate fit and a different evaluation population. A dash indicates the diagnostic was outside that experiment’s scope.

| Experiment | May–June MAE | July–August MAE | Mean MAE | MAE SD | Mean RMSE | City stress MAE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Median posted rate | 1,175.96 | 1,128.11 | 1,152.04 | 23.92 | 1,574.18 | 1,116.13 |
| Distance × median RPM | 241.79 | 249.01 | 245.40 | 3.61 | 673.28 | 240.59 |
| Equipment-aware median RPM | 206.18 | 222.73 | 214.46 | 8.27 | 658.53 | 212.73 |
| Ridge with regularized numeric and one-hot inputs | 187.60 | 138.41 | 163.01 | 24.59 | 641.90 | 127.56 |
| CatBoost A, direct squared error | 184.65 | 125.63 | 155.14 | 29.51 | 643.39 | 113.58 |
| CatBoost B, add geography | 182.84 | 120.32 | 151.58 | 31.26 | 642.12 | 357.55 |
| CatBoost C, add calendar | 155.05 | 155.12 | 155.08 | 0.04 | 639.37 | 325.48 |
| CatBoost D, add market index, diagnostic | 151.00 | 134.93 | 142.96 | 8.03 | 637.49 | — |
| CatBoost E, add quote signal, diagnostic | 147.09 | 159.47 | 153.28 | 6.19 | 637.18 | — |
| CatBoost F, add both signals, diagnostic | 138.16 | 137.59 | 137.88 | 0.28 | 634.47 | — |
| CatBoost A, direct absolute error | 200.07 | 117.03 | 158.55 | 41.52 | 645.32 | 109.88 |
| CatBoost A, direct Huber, delta 200 | 559.03 | 411.12 | 485.07 | 73.96 | 1,273.61 | 373.49 |
| CatBoost A, log-rate with smearing | 177.46 | 120.39 | 148.93 | 28.53 | 640.67 | 113.21 |
| **CatBoost A, rate per mile, depth 6** | **167.39** | **114.70** | **141.04** | **26.34** | **637.77** | **111.48** |
| CatBoost A, equipment prior plus residual | 175.33 | 116.35 | 145.84 | 29.49 | 639.78 | 106.99 |
| XGBoost A, direct squared error | 199.90 | 136.42 | 168.16 | 31.74 | 649.87 | 376.65 |
| CatBoost A, rate per mile, depth 4 | 171.42 | 116.35 | 143.89 | 27.54 | 638.88 | 110.48 |
| CatBoost A, rate per mile, depth 8 | 168.05 | 115.89 | 141.97 | 26.08 | 637.96 | 110.79 |
| CatBoost A, rate per mile, 90-day recency half-life | 159.96 | 124.44 | 142.20 | 17.76 | 636.69 | 123.15 |

- The recommended RPM formulation lowered mean MAE by **USD 14.10** against the comparable direct squared-error CatBoost and by **USD 21.97** against Ridge. The residual formulation improved the stress MAE by USD 4.49 versus RPM, while its chronological mean was USD 4.80 higher. Residual inference also requires an equipment prior.
- Adding geography modestly improved direct CatBoost’s chronological mean but increased cold-start MAE from USD 113.58 to USD 357.55. The calendar-augmented model’s similar errors across chronological folds masked a stress MAE of USD 325.48. The tested XGBoost configuration was faster to fit in these runs and was materially weaker under city withdrawal. The comparison applies to the tested configurations and their categorical handling.
- The limited tuning budget varied depth from 6 to 4 and 8. Neither improved the two-fold MAE. The unweighted RPM model’s signed error moved from −USD 140.61 to −USD 22.00 across the two windows, which motivated one 90-day recency probe. Recency weighting improved May–June and reduced the two-fold MAE spread, but worsened July–August, mean MAE, and city stress MAE. Retain uniform weights. Rolling windows were outside the study budget.
- The training 99th-percentile tail contained 200 May–June and 87 July–August loads. For the selected RPM model, MAE on those loads was USD 1,992.34 and USD 3,978.92, versus USD 128.95 and USD 79.62 below the threshold. Direct absolute loss increased tail MAE on both windows relative to RPM. The tested Huber setting substantially worsened overall error. Neither robust objective justified removing extreme evaluation loads.

## Recommended candidate diagnostics

| Slice | Rows | MAE | RMSE | Median AE | MAPE | WAPE | R² | Signed error |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| May–June | 9,696 | 167.39 | 651.30 | 87.66 | 6.84% | 6.81% | 0.823 | −140.61 |
| July–August | 9,671 | 114.70 | 624.23 | 44.21 | 5.00% | 4.83% | 0.825 | −22.00 |
| City stress | 2,524 | 111.48 | 452.58 | 57.30 | 5.39% | 4.61% | 0.898 | +11.41 |

| Slice | May–June rows / MAE | July–August rows / MAE |
| --- | ---: | ---: |
| Unseen directional lane | 177 / 195.88 | 52 / 61.07 |
| Under 250 miles | 578 / 30.18 | 533 / 24.72 |
| 250 to under 500 miles | 1,495 / 58.42 | 1,549 / 40.09 |
| 500 to under 1,000 miles | 3,081 / 129.88 | 3,006 / 76.36 |
| 1,000 to under 2,000 miles | 3,010 / 212.89 | 3,095 / 171.38 |
| 2,000 miles or more | 1,532 / 311.51 | 1,488 / 184.16 |
| Dry Van | 5,519 / 147.04 | 5,502 / 114.66 |
| Flatbed | 1,745 / 179.84 | 1,742 / 105.03 |
| Reefer | 2,432 / 204.63 | 2,427 / 121.74 |
| Missing weight | 54 / 156.57 | 58 / 126.26 |
| Nonpositive weight | 70 / 371.64 | 37 / 113.20 |
| Missing market index, as a population slice | 85 / 137.37 | 69 / 184.90 |

Neither main chronological fold has unseen cities. The city stress test supplies that assessment and all 2,524 stress loads also use unseen directed lanes. The higher absolute error on longer loads is consistent across both chronological windows. Missing-weight and unseen-lane slice sizes are modest, so their between-window differences should be interpreted with their counts.

The recommended model fit in **1.03 and 2.24 seconds** on the two chronological folds with batch inference around **0.06 seconds** each. The selected iterations were 33 and 90. It reproduced every prediction on the December schema in both folds and the city stress test. The both-signal diagnostic’s May–June MAE rose from USD 138.16 to USD 216.81 when those inputs were removed. Its July–August MAE fell from USD 137.59 to USD 123.09 under the same removal, further evidence that relying on the signals behaves differently across windows.

## Quote-signal diagnostic

| Diagnostic comparison | C without quote signal | E with quote signal | Change in MAE |
| --- | ---: | ---: | ---: |
| Random split | 110.06 | 109.20 | −0.86 |
| May–June | 155.05 | 147.09 | −7.96 |
| July–August | 155.12 | 159.47 | +4.35 |

The signal slightly improved random-split MAE and harmed the later chronological fold. The first chronological fold improved and the two-fold mean improved by USD 1.81, so this is evidence of instability across windows rather than uniform chronological harm. Both random fits used a fixed 260 trees. Market index plus quote signal produced a diagnostic mean MAE of USD 137.88, but those features remain outside candidate selection because their availability and provenance are unresolved and both are absent from December.

## Execution notes

The first dependency install could not reach the package distribution in the default sandbox. The approved retry completed in the isolated workspace environment. A test invocation during installation encountered missing packages. The completed environment passed the tests. Initial tree stress and random runs had used early stopping on their evaluation rows. Those runs were superseded and rerun with fixed tree counts. The configuration JSON records the superseded attempts, and the CSV uses the corrected results.

From the project root, install `requirements.txt` in an isolated environment and run:

```powershell
.\.venv\Scripts\python.exe -m src.model_experiments --output-dir artifacts/replay-experiments
.\.venv\Scripts\python.exe -m src.model_experiments --output-dir artifacts/replay-experiments --resume --tune cat_core_rpm --recency
```

The private workspace retains `artifacts/experiment_results.csv` and `artifacts/experiment_configurations.json` for replay and audit.
