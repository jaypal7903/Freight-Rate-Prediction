# Preprocessing and chronological validation

## Fixed windows

| Evaluation | Training dates | Training rows | Evaluation dates | Evaluation rows |
| --- | --- | ---: | --- | ---: |
| Development 1 | Jan 1–Apr 30 | 19,110 | May 1–Jun 30 | 9,696 |
| Development 2 | Jan 1–Jun 30 | 28,806 | Jul 1–Aug 31 | 9,671 |
| Locked holdout | Jan 1–Aug 31 | 38,477 | Sep 1–Oct 31 | 9,523 |

All dates are in 2025. Partitions use half-open date ranges. IDs and dates are disjoint within each split. The label loader rejects dates on or after September 1 unless explicitly unlocked for the final evaluation. The Phase 3 study used only the first two folds and the supplemental cold-start evaluation. The September–October feature rows were counted to verify the boundary. September–October targets were excluded from fitting and assessment.

**City cold-start stress test.** Start from the second fold. Sort the cities with at least 100 training endpoint appearances, then sample eight without replacement using seed 42. Exclude any training load touching those cities in either role. Evaluate later loads that touch those same cities, again in either role. This withheld Bakersfield, Hartford, Memphis, New York, San Antonio, Toledo, Tulsa, and Washington. The resulting training set has **21,284** rows after removing 7,522. The July–August stress set has **2,524** rows. The city selection uses training inputs alone.

## Feature and cleaning policy

| Group | Implemented treatment |
| --- | --- |
| Distance | Original positive road mileage, plus separate log1p and square-root terms. Nonpositive and nonfinite distances become missing. |
| Equipment | Training vocabulary with an explicit unseen token. |
| Weight | Fold median for missing, zero, and negative values by default. Preserve separate missing and nonpositive flags. Include weight × mileage scaled by one million. Absolute correction of negative values is an opt-in sensitivity check. |
| City and lane | Separate pickup and delivery vocabularies and an ordered lane key. Unseen values get a fallback token. A route with known cities can still be unseen. |
| Coordinates | Fit a lookup across both endpoint roles using valid, unambiguous training-only pairs. Ambiguous or unknown cities yield missing coordinates. The default uses the lookup for both schemas. Supplied coordinates are available as an optional richer mode. |
| Coordinate differences | Signed latitude difference and wrap-aware longitude difference. |
| Direct distance and ratio | Haversine miles and road miles divided by direct miles when both are valid and the denominator is positive. |
| Weekday | Day of week and weekend flag. |
| Cyclical calendar | Sine and cosine encodings of weekday and leap-year-aware day of year. Raw month is absent from the feature matrix. |
| US holiday | Observed dates from the U.S. federal holiday calendar. Carrier-specific closures are unknown. |
| Market index and quote signal | Independent opt-in groups with missingness indicators. Missing or unavailable numeric values remain missing. Both stay out of supervised ablations pending proof of quote-time availability. Quote signal also has documented correlation reversals. |

The workflow preserves inference rows and excludes `load_id`, raw date, and target from the feature matrix. The diagnostics retained all eligible extreme targets and report both MAE and RMSE. No target-derived histories were implemented.

## Fixed-estimator diagnostics

The drop-one study uses Ridge with alpha 10, LSQR, fold-local numeric imputation and scaling, and one-hot encoding that handles unseen values. The reference uses road distance alone. Figures below are **MAE in USD**. The local `artifacts/feature_study.json` contains RMSE and slice results.

| Variant | May–June | July–August | City stress |
| --- | ---: | ---: | ---: |
| Raw distance only | 217.86 | 189.07 | 175.54 |
| Full default groups | 154.54 | 203.37 | 277.99 |
| Remove log and square-root distance | 159.26 | 202.32 | 321.93 |
| Remove equipment | 197.55 | 232.35 | 283.42 |
| Remove weight group | 167.32 | 208.42 | 289.06 |
| Remove origin and destination categories | 152.00 | 203.14 | 279.71 |
| Remove lane | 148.60 | 200.20 | 275.38 |
| Remove raw coordinates | 154.56 | 203.64 | 276.57 |
| Remove coordinate differences | 154.54 | 203.38 | 278.08 |
| Remove Haversine and road ratio | 154.10 | 203.05 | 187.59 |
| Remove weekday group | 154.45 | 203.30 | 278.59 |
| Remove cyclical calendar | 199.58 | 147.37 | 263.70 |
| Remove holiday | 154.47 | 203.62 | 278.52 |
| Absolute correction for negative weight | 154.39 | 203.50 | 277.48 |

- Equipment and weight are useful starting candidates. Dropping either raises MAE in both chronological folds and the city stress test. Nonlinear mileage has mixed chronological effects and helps the full feature set under city stress.
- Calendar terms are unstable in this estimator. Removing the cyclical block raises May–June MAE by USD 45.04 and lowers July–August MAE by USD 56.00. Test weekday and annual cycles separately before keeping them. Directional lane and city categories show limited lift in this diagnostic.
- Training-only geography leaves at least one missing endpoint for every city-stress row. Removing Haversine and the road ratio together lowers stress MAE from USD 277.99 to USD 187.59, close to the distance-only reference. This flags a failure mode for the combination of geography and its missing-value handling. Include a lightweight geography-free candidate in the next comparison. The drop-one result reflects correlated groups and this particular estimator, so it does not identify a causal effect of either feature.
- Absolute correction lowers negative-weight MAE from USD 359.49 to USD 343.43 on 70 May–June rows and from USD 248.60 to USD 230.78 on 37 July–August rows. May–June negative-slice RMSE increases from USD 1,402.46 to USD 1,415.81. Overall MAE changes by less than USD 0.15 in either chronological fold. These mixed results and the unknown corruption mechanism support keeping the missing-value policy as the default.

## December inference contract

Train and serve the same default preprocessor with the fitted estimator. The input contract is pickup, delivery, distance, equipment, weight, and date. The fitted map recovers both coordinate pairs for all **31** December rows without using validation rows. The two optional market inputs are off by default. If enabled for future experimentation, an absent input yields missing values and a missingness flag rather than a fabricated market observation.

On both labeled development evaluation folds, I removed every input outside the six-column December schema and ran the fitted pipeline again. Feature matrices and predictions matched row for row across all **19,367** evaluation loads. The same validation passed separately on all 2,524 city-stress rows. The realized December and final-validation inputs passed transformation with all **31** and **12,000** rows intact. These checks validate data and prediction parity for the diagnostic estimator. The final candidate should repeat the check before submission.

## Reproduce

From the project root, install [requirements.txt](../requirements.txt) in the isolated project environment. Run `python -m unittest discover -s tests -v` and `python -m src.feature_study`. The study writes aggregate diagnostics to `artifacts/feature_study.json`.
