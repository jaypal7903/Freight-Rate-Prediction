# Frozen freight-rate champion

**Selected from development evidence:** depth-6 CatBoost, squared-error training on rate per mile, uniform weights, and group A core freight features. Convert predictions to dollars using positive road mileage. The configuration was written at 11:10:51 UTC on December 16, 2026. The locked labels were first opened at 11:11:43 UTC, after the model, all baselines, and the reduced-input predictions were computed. The opening record and results contain the same frozen configuration hash. [Frozen configuration](../artifacts/final_config.json) · [Opening record](../artifacts/holdout_opened.json)

## Development decision

All 19 completed configurations and their chronological fold results were reviewed. The eligible champion had the lowest equally weighted chronological dollar MAE, with USD 167.39 in May–June and USD 114.70 in July–August. It had USD 111.48 MAE on 2,524 simulated unseen-city loads and exact December-schema prediction parity. Its rate-per-mile formulation offers a direct conversion to an actionable dollar quote while still allowing CatBoost to learn nonlinear effects of distance, equipment, weight, and endpoints.

| Eligible experiment | Mean chronological MAE (USD) | City stress MAE (USD) |
| --- | ---: | ---: |
| **CatBoost rate per mile, depth 6** | **141.04** | **111.48** |
| CatBoost rate per mile, depth 8 | 141.97 | 110.79 |
| CatBoost rate per mile, 90-day recency | 142.20 | 123.15 |
| CatBoost equipment prior plus residual | 145.84 | 106.99 |
| CatBoost direct squared error | 155.14 | 113.58 |
| Ridge core | 163.01 | 127.56 |
| XGBoost direct squared error | 168.16 | 376.65 |

The residual model was stronger on the simulated unseen-city subset and weaker on both main chronological folds. Recency weighting reduced variability across the two folds but raised mean MAE and cold-start MAE. Adding geography improved direct CatBoost’s chronological mean to USD 151.58 while raising city-stress MAE to USD 357.55. Market index and quote signal remained diagnostic because quote-time availability is unresolved and the December schema omits them. The single-model configuration met the development and December criteria. No ensemble experiments were run. [All development experiments](model_experiments.md)

## Frozen protocol

- Fit once on **38,477 January–August loads** for the comparison, using **90 trees**. July–August selected 90 trees and was the latest development evaluation with the largest training set. The earlier fold selected 33 trees. The final fit used the prespecified fixed budget and no evaluation set.
- Use CatBoost depth 6, learning rate 0.10, L2 leaf regularization 5, seed 42, and three CPU threads. Use road distance and its log and square-root transforms, equipment, weight and its distance interaction, separate weight flags, and pickup and delivery. Learn the weight median and category vocabularies from January–August only. Missing and nonpositive weights use the training median. Unseen categories map to an unknown token.
- For invalid distance or nonfinite model output, use a training-only rate prior. The prior uses an equipment RPM median where available, a global RPM median for unfamiliar equipment with valid mileage, and the median posted rate if mileage is invalid. The fallback was specified before opening and was unused on the holdout.
- Use dollar MAE as primary. Report RMSE, median absolute error, MAPE, WAPE, R², and mean signed error as secondary metrics. Compare the frozen champion with the overall median, global median RPM, and equipment-aware median RPM on the same rows. The official scoring metric is unknown.

Model selection is closed for this holdout. The [error analysis](error_analysis.md) describes the one-time evaluation and the remaining uncertainty.
