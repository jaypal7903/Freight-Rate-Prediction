# Freight Rate Prediction

Estimate a freight load's posted dollar rate from shipment details. The selected CatBoost model predicts dollars per mile and multiplies by road distance. The final refit generated 12,000 predictions in the original submission template order.

## Data and approach

The labeled file contains 48,000 January–October 2025 loads with a `posted_rate` target. The final input contains 12,000 unlabeled November–December loads. The model uses distance and two transforms, equipment, weight and its distance interaction, weight flags, and pickup and delivery.

- Median rate per mile fell from $2.74 under 250 miles to $1.91 at 2,000 miles or more.
- The labeled data had 300 missing and 292 negative weights. A training-fold median fills missing or nonpositive values, with separate flags.
- The quote signal reversed its relationship with price across months. The champion excludes quote and market signals because their quote-time provenance is unresolved and they are unavailable in December.
- The holdout had no unseen cities. A separate test withheld eight cities from training. Final validation contains 1,447 loads touching cities absent from development.

## Results

Expanding folds trained January–April and evaluated May–June, then trained January–June and evaluated July–August. Model selection used mean dollar MAE across those folds.

| Development candidate | May–June MAE | July–August MAE | Mean MAE | City stress MAE |
| --- | ---: | ---: | ---: | ---: |
| Equipment median rate per mile | $206.18 | $222.73 | $214.46 | $212.73 |
| Ridge | $187.60 | $138.41 | $163.01 | $127.56 |
| XGBoost, direct rate | $199.90 | $136.42 | $168.16 | $376.65 |
| CatBoost, prior plus residual | $175.33 | $116.35 | $145.84 | $106.99 |
| **CatBoost, rate per mile** | **$167.39** | **$114.70** | **$141.04** | **$111.48** |

The 90-tree recipe was frozen before fitting January–August and opening the **9,523-load September–October holdout**. It achieved **$111.44 MAE** and **$631.97 RMSE**. The equipment median rate-per-mile baseline scored **$229.10 MAE** on the same rows. The final model was then refit on all labeled data. Spotter's final accuracy is unknown. [Model selection](reports/model_selection.md) · [Holdout analysis](reports/error_analysis.md)

## December predictions

![Scorer chart for the December Lexington to Fort Wayne load](scorer_results/candidate_december.png)

The model produces **$864.15** each day for the fixed Lexington to Fort Wayne load. The six-column schema works with the same fitted preprocessing. The model excludes calendar and market features, so changing only the date leaves the prediction unchanged.

## Run locally

Use Python 3.12. Run from the project root. The verified environment was Windows x64.

```text
python -m venv .venv
```

Activate with `.\.venv\Scripts\Activate.ps1` on Windows PowerShell or `source .venv/bin/activate` on macOS/Linux. Install the requirements and check the environment:

```text
python -m pip install -r requirements.txt
python -m pip check
```

Obtain the original files from Spotter or the authorized assessment owner. Copy them unchanged into `other/`: `train-test.csv`, `validation.csv`, `validation-predictions-template.csv`, `december-chart-inputs.csv`, `score.py`, `requirements.txt`, `readme.md`, and `freight-rate-ml-assessment-1-.pdf`. Use the local names exactly as listed.

For notebook replay, also restore the private archived `artifacts/experiment_configurations.json`. The project retains the frozen config and opening record. To replay the holdout independently, use a disposable copy with the archived config and experiment evidence, leaving its generated holdout CSV, metrics, and opening record absent. Run `python -B -m src.holdout_evaluation` there once. Keep the canonical holdout untouched.

```text
python -B -m src.preflight
python -B -m unittest discover -s tests -v
python -m nbconvert --to notebook --execute --inplace notebooks/01_data_preflight.ipynb notebooks/01_eda.ipynb
python -B -m src.submission train
python -B -m src.submission predict
python -B -m src.submission verify
python -B other/score.py --predictions validation_predictions.csv --december-predictions data/december_chart_inputs.csv
```

Training writes `artifacts/final_model/`. For a new run in an existing checkout, provide a fresh `--bundle` path to train, predict, and verify. Load only trusted local model bundles. The scorer checks output format and builds the chart. Spotter calculates final accuracy separately.

## Project map and deliverables

- [Notebooks](notebooks/) and [EDA findings](reports/eda_findings.md) — source checks, pricing patterns, and model results.
- [Figures](reports/figures/) — pricing by distance, quote-signal stability, feature drift, and holdout errors.
- [Source](src/) and [tests](tests/) — feature engineering, chronological validation, training, and inference.
- [Technical report](output/pdf/spotter_freight_rate_report.pdf) and [run record](reports/submission_run.md).
- The final prediction CSV is `validation_predictions.csv`. Keep it and `data/december_chart_inputs.csv` local when publishing code. The [December chart](scorer_results/candidate_december.png) is separate.

**Limitations.** The 101 most expensive holdout loads above the training P99 threshold contributed 85.9% of squared error. The data covers only ten labeled months, and the unseen-city result comes from a stress test. The holdout metrics describe the frozen January–August fit, before the final refit.