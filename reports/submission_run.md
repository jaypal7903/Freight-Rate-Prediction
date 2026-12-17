# Final refit and submission run

The approved CatBoost model was refit with 90 trees, the frozen feature schema, and the rate-per-mile target on all **48,000** labeled rows from **January 1 to October 31, 2025**. The preprocessing state and equipment, global RPM, and median-rate fallback priors were fit on those same labeled rows. The final validation loads were used for inference after the bundle was saved.

## Outputs

| File | Result |
| --- | --- |
| `validation_predictions.csv` | 12,000 unique expected IDs in original template order, with finite positive rates from USD 182.41 to USD 6,826.16 |
| `data/december_chart_inputs.csv` | 31 rows, original column order and fixed fields preserved, USD 864.15 for every day |
| [Official December chart](../scorer_results/candidate_december.png) | Scorer-generated chart inspected against the completed CSV |
| `artifacts/final_model/` | CatBoost model, fitted Joblib preprocessing and fallback state, feature schema, and hashed model metadata |

The model uses no date-derived features. All inputs used to price the fixed December load are constant, yielding a flat series directly from the model. Both exports used zero fallbacks and zero floor adjustments. The automated verifier reloads the bundle, checks file hashes and schema, checks 64 exact probe predictions, regenerates all exported rates, and verifies the saved CSVs against those values. The original eight files in `other/` passed their SHA-256 integrity checks.

## Commands executed from the project root

```powershell
.\.venv\Scripts\python.exe -B -m src.submission train
.\.venv\Scripts\python.exe -B -m src.submission predict
.\.venv\Scripts\python.exe -B other/score.py --predictions validation_predictions.csv --december-predictions data/december_chart_inputs.csv
$env:MPLCONFIGDIR = Join-Path (Get-Location) '.venv/matplotlib-cache'
.\.venv\Scripts\python.exe -B -m src.submission evaluate
.\.venv\Scripts\python.exe -B -m src.submission verify
.\.venv\Scripts\python.exe -B -m unittest discover -s tests -q
.\.venv\Scripts\python.exe -B other/score.py --predictions validation_predictions.csv --december-predictions data/december_chart_inputs.csv
```

The first scorer run succeeded and emitted a font-cache permission warning. Setting the workspace-local cache for the second run cleared the warning. Both runs validated 12,000 final and 31 December predictions and produced the chart at `scorer_results/candidate_december.png`. The scorer validates the submission contract and generates a chart. Spotter calculates final predictive accuracy after submission.
