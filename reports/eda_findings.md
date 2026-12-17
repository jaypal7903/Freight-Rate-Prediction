# Freight rate exploratory analysis

## Scope and decision

Use distance and equipment as the first benchmark features. Test the incremental value of valid weight and geography. Keep `quote_signal` out of the primary candidate pending provenance and stability evidence. Treat unseen-city performance and December-schema performance as separate validation questions.

All target relationships and target-quality statistics use **38,477 January–August 2025 rows**. The **9,523 September–October labels are locked** and excluded from these calculations. The unlabeled November–December file is used only to diagnose schema, distribution shifts, and category coverage. Previously observed full-period descriptive statistics are preliminary context and do not inform supervised decisions here. Counts and comparisons below were recalculated from the immutable inputs. No predictive models were fit.

## Data quality

| Check | Development file | Final validation file |
| --- | ---: | ---: |
| Shape | 48,000 × 14 | 12,000 × 13 |
| Inclusive date range | Jan 1–Oct 31 | Nov 1–Dec 31 |
| Unique calendar days | 304 | 61 |
| Missing weight | 300 (0.63%) | 165 (1.38%) |
| Negative weight | 292 (0.61%) | 145 (1.21%) |
| Missing market index | 374 (0.78%) | 249 (2.08%) |
| Both weight and market index missing | 1 | 5 |
| Duplicate-ID rows / exact duplicate feature rows | 0 / 0 | 0 / 0 |

**Schema and identity.** The files share an ordered schema of eight numeric features, three categorical strings, a date, and an ID. The development file adds numeric `posted_rate`. There are zero shared IDs, invalid or missing dates, or gaps in daily coverage. Duplicate-feature checks exclude ID and target and retain date. Exact equality cannot identify near-duplicate business events. Enforce schema and ID constraints on ingestion and retain ID only for output alignment.

**Weight and missingness.** Nonmissing weights span −47,500 to 47,500 lb in both files. No weights are zero or above the 80,000 lb screening threshold. That threshold flags gross scale errors and is independent of any assumed equipment or legal payload limit. A missing or nonpositive weight affects 592 development rows (1.23%) and 310 validation rows (2.58%). Both missingness indicators occur more often in validation. Dropping these records would reduce training coverage and leave required validation predictions unresolved. Preserve rows, mark nonpositive values as invalid, and compare native missing-value handling with fold-local imputation and an invalid-weight indicator. Avoid taking absolute values without source evidence.

**Distance and coordinates.** Distances are positive and finite, from 70 to 3,439.8 miles in development and 70 to 3,325.7 miles in validation. Coordinates are finite and within bounds. Every city maps to one exact coordinate pair across both roles and files, and every pair maps to one city. No reported distance falls below 95% of the endpoint great-circle distance. These are internal consistency checks. The coordinates’ geographic accuracy and the distance’s routing semantics remain unverified. Compare spatial features against city categories, and avoid using validation rows to construct a fitted city lookup.

**Target and tails.** All eligible targets are finite and positive. The median is **USD 2,026.04**, the 99th percentile is **USD 5,968.61**, and the range is USD 57.22–25,533.00. Rate per mile has a median of **USD 2.14**, a 99th percentile of **USD 3.16**, and a range of USD 0.33–14.13. Of 385 prices above the 99th percentile, 271 are on hauls of at least 2,000 miles. Of 385 rates per mile above the corresponding threshold, 145 are on hauls under 250 miles. Extreme values can dominate RMSE, and a blanket rate-per-mile cutoff risks removing legitimate short hauls. Keep the rows, inspect low as well as high tails, and compare robust objectives while reporting metrics on the full evaluation sample. Target-derived rate per mile is an EDA outcome only.

## Freight pricing

![Median total rate and rate per mile by haul length](figures/pricing_by_distance.png)

| Haul length in miles | Loads | Median posted rate | Median rate per mile |
| --- | ---: | ---: | ---: |
| Under 250 | 2,162 | USD 507 | USD 2.74 |
| 250 to under 500 | 6,036 | USD 921 | USD 2.42 |
| 500 to under 1,000 | 12,084 | USD 1,630 | USD 2.19 |
| 1,000 to under 1,500 | 7,247 | USD 2,513 | USD 2.08 |
| 1,500 to under 2,000 | 4,934 | USD 3,514 | USD 2.00 |
| 2,000 or more | 6,014 | USD 4,524 | USD 1.91 |

- **Distance dominates.** Spearman correlation is **+0.976** with posted rate and **−0.731** with rate per mile. This pattern is compatible with a fixed trip component plus mileage-dependent costs, although the data do not identify a tariff formula. A constant per-mile benchmark would tend to understate short-haul prices or overstate long-haul prices. Compare a distance-only baseline that allows an intercept or nonlinear shape, then report errors by haul length.
- **Equipment pricing separates at similar distances.** Dry Van, Flatbed, and Reefer have median rates per mile of USD 2.04, 2.21, and 2.31, respectively. Their median distances are within 12 miles of one another. The ordering also appears within all six haul bands. Equipment can help explain pricing variation, though aggregate premiums can still reflect lane and time mix. Compare a distance-only benchmark with equipment and distance-by-equipment interactions inside chronological folds.
- **Weight carries a modest signal.** For positive weights, the pooled rank correlation with total rate is +0.044 and with rate per mile is +0.195. Median rate per mile rises from USD 2.06 below 20,000 lb to USD 2.21 at 40,000 lb or more, and the extremes are separated within both the shortest and longest bands. Equipment, route, and haul mix can explain some of this relationship. Compare models with and without weight after accounting for equipment and distance, including the invalid-weight slice.
- **Origin and destination medians are confounded by haul mix.** Reno origins have a median rate per mile of USD 1.94 at a median 2,015 miles versus Chattanooga at USD 2.29 and 647 miles. San Francisco destinations are at USD 1.96 and 2,244 miles versus Memphis at USD 2.29 and 681 miles. Raw city averages risk transferring the wrong premium when the lane mix changes. Evaluate origin and destination separately after distance and equipment, and require a fallback for unseen categories.
- **Directional lane evidence is sparse.** Only one reciprocal lane has at least 30 January–August loads each way. Columbia to Oklahoma City has a USD 2.20 median per mile from 32 loads versus USD 2.15 from 30 reverse loads, with similar median distance and overlapping interquartile ranges. This establishes the limits of the sample for directional comparisons. Preserve lane direction, test minimum-support or pooled lane effects against city and distance features, and fit any lane statistic within each training fold.
- **Calendar behavior is visible within 2025.** Median rate per mile rises from USD 2.03 in January to USD 2.25 in June and falls to USD 2.12 in August. The week beginning June 23 is the highest observed weekly median at USD 2.30 (1,132 loads). The weekday medians span only USD 2.12–2.17. A single calendar year cannot establish recurring seasonality, and partial weeks or changing mix can skew comparisons. Test simple calendar features in forward folds and account for haul and equipment composition before interpreting seasonal effects.

## Temporal stability

![Monthly market index and quote signal feature distributions](figures/monthly_feature_drift.png)

**Market index shifts substantially.** The monthly median rises from 0.933 in January to 1.304 in May, then falls to 0.888 in September. November and December medians are 0.912 and 0.932. Across all rows with observed values, the development versus validation median is 1.056 versus 0.923. The pooled median distance remains about 953–954 miles, equipment shares differ by less than 0.4 percentage points, and median recorded weight changes from 31,436.5 to 31,193 lb. Monthly median distance remains in the 937–966 mile range. Those aggregate patterns point to material market-index drift alongside relatively stable distance and equipment mix. The market index may capture current conditions if it is contemporaneously available. Stale or retrospectively revised values can invalidate the gain. Check its timestamp and construction and evaluate a fold-local ablation with and without it, including missing-market rows.

![Quote signal correlations with posted rate and rate per mile by month](figures/quote_signal_stability.png)

| Month | Paired loads | Posted rate Pearson | Posted rate Spearman | Rate per mile Pearson | Rate per mile Spearman |
| --- | ---: | ---: | ---: | ---: | ---: |
| Jan | 4,918 | −0.600 | −0.710 | +0.447 | +0.963 |
| Feb | 4,337 | −0.639 | −0.699 | +0.479 | +0.965 |
| Mar | 5,036 | −0.595 | −0.668 | +0.486 | +0.970 |
| Apr | 4,819 | +0.613 | +0.694 | −0.472 | −0.963 |
| May | 4,913 | +0.624 | +0.710 | −0.459 | −0.968 |
| Jun | 4,783 | −0.580 | −0.669 | +0.477 | +0.968 |
| Jul | 4,912 | +0.603 | +0.697 | −0.468 | −0.965 |
| Aug | 4,759 | +0.015 | +0.015 | −0.014 | −0.022 |

**Quote signal reversals are observed.** Both correlation measures change sign across months for both outcomes. Rate-per-mile ranks are almost perfectly associated in alternating directions in January–July, then nearly uncorrelated in August. The pooled January–August rank correlations, −0.057 for posted rate and +0.113 for rate per mile, conceal this behavior. The final-validation signal has a similar pooled median (2.051 versus 2.056) but lower standard deviation (0.220 versus 0.291). Unlabeled feature drift cannot establish its relationship with later prices. The reversals justify investigating provenance and possible target dependence. The mechanism generating the field remains unknown. Keep the feature out of the primary candidate. If its pre-price provenance is verified, run a forward-fold ablation and check stability within equipment and haul strata. Avoid a month-specific sign correction inferred from observed targets.

## Generalization and December inference

| Reference vocabulary | Final rows with an absent endpoint | Final rows on unseen directed lanes | Distinct unseen directed lanes |
| --- | ---: | ---: | ---: |
| January–August | 1,447 (12.06%) | 1,474 (12.28%) | 743 of 4,214 |
| January–October features | 1,447 (12.06%) | 1,461 (12.18%) | 736 of 4,214 |

- **Eight cities are absent in either role** from labeled development: Allentown, Charlotte, Chicago, Jackson, Knoxville, Laredo, Norfolk, and San Diego. Final validation has 725 unseen pickup and 722 unseen delivery rows, with no overlap. Of the 1,461 unseen-lane rows against full development, 14 have both cities known. The locked holdout has zero unseen-city rows and only 21 unseen-lane rows against January–August. A holdout average could therefore conceal final cold-start risk. In addition to chronological evaluation, simulate unseen-city and unseen-lane scenarios using January–August with the designated groups excluded from training. Report support counts with each slice.
- **December requires a six-feature inference contract.** The chart inputs provide pickup, delivery, distance, equipment, weight, and date. They omit all four coordinates, `market_index`, and `quote_signal`. The 31 rows fix the lane, equipment, distance, and weight. January–August contains 26 loads on the directed lane, including 17 Dry Van loads. A rich model can fail at inference or depend on off-distribution defaults. Evaluate a six-input pipeline in forward folds. If a richer submission model is selected later, validate its December fallback explicitly, with honest date-only variation and the fixed scorer inputs.

## Reproduce

Run `python -m src.eda` with [requirements.txt](../requirements.txt). The [notebook](../notebooks/01_eda.ipynb) uses the same analysis. The local `artifacts/data_profile.json` contains monthly distributions, group tables, input checks, and support comparisons.
