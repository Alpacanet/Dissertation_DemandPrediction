# Load Forecasting Experiments

This project compares several one-day-ahead, 96-step load forecasting methods:

- `Naive lag96`: yesterday-same-time load.
- `Residual LSTM`: LSTM that predicts naive-96 relative residuals without FDA output compression.
- `Direct LSTM`: LSTM with the same inputs and architecture as Residual LSTM, but predicting load directly.
- `Direct SARIMA`: numpy-only SARIMA-style seasonal AR model using historical load only.
- `Residual Ridge`: point-wise Ridge correction on naive-96 relative residuals.
- `Residual Lasso`: sparse point-wise linear correction on naive-96 relative residuals.
- `Residual GBDT`: non-linear gradient-boosted stump correction on naive-96 relative residuals.
- `Direct Ridge`: point-wise Ridge model that predicts load directly with the same feature rules.
- `Direct Lasso`: sparse point-wise direct-load Lasso model with the same feature rules.
- `Direct GBDT`: non-linear direct-load GBDT-style model with the same feature rules.
- `FDA LSTM`: LSTM predicts FPCA/FDA scores and reconstructs the residual curve.

## Files

```text
.
|-- 23_all_data.csv
|-- audit_naive96.ipynb
|-- compare_models.ipynb
|-- compare_timeseries_models.ipynb
|-- train_lstm.py
|-- train_direct_lstm.py
|-- train_direct_arima.py
|-- train_ridge.py
|-- train_lasso.py
|-- train_gbdt.py
|-- train_direct_ridge.py
|-- train_direct_lasso.py
|-- train_direct_gbdt.py
|-- train_fda.py
|-- train_lstm_features.py
|-- results_residual_lstm/
|-- results_direct_lstm_with_load/
|-- results_direct_sarima/
|-- results_ridge/
|-- results_lasso/
|-- results_gbdt/
|-- results_direct_ridge/
|-- results_direct_lasso/
|-- results_direct_gbdt/
|-- results_fda/
`-- results_lstm_features/
```

Main notebooks:

- `audit_naive96.ipynb`: checks naive-96 residual autocorrelation and feature explainability.
- `compare_models.ipynb`: compares Residual LSTM, residual/direct Ridge, residual/direct Lasso, residual/direct GBDT, Naive lag96, and FDA LSTM.
- `compare_timeseries_models.ipynb`: compares Direct LSTM, Residual LSTM, Direct SARIMA, and Naive lag96 with cumulative 1-4, 1-12, 1-24, 1-48, and 1-96 horizon metrics.

Main scripts:

- `train_lstm.py`: trains the residual LSTM.
- `train_direct_lstm.py`: trains the direct-load LSTM using the same inputs and architecture as the residual LSTM.
- `train_direct_arima.py`: trains the direct SARIMA-style seasonal AR baseline.
- `train_ridge.py`: trains the all-without-load-forecast residual Ridge model.
- `train_lasso.py`: trains the sparse residual Lasso model on the same feature set.
- `train_gbdt.py`: trains a dependency-light non-linear residual GBDT baseline on the same strict feature set.
- `train_direct_ridge.py`: trains a direct-load Ridge model on the same strict feature set.
- `train_direct_lasso.py`: trains a direct-load Lasso model on the same strict feature set.
- `train_direct_gbdt.py`: trains a dependency-light direct-load GBDT baseline on the same strict feature set.
- `train_fda.py`: trains the FDA-output LSTM.
- `train_lstm_features.py`: optional LSTM using the same all-without-load-forecast feature set.

## Current Findings

The main comparison notebook is `compare_models.ipynb`. Current common-row test
metrics are:

| Model | MAE | RMSE | R2 | Main interpretation |
|---|---:|---:|---:|---|
| Direct Lasso | 1671.20 | 2334.49 | 0.9316 | Best current model; a sparse linear direct-load model captures strong exogenous and lagged-load signals. |
| Direct Ridge | 1844.47 | 2455.82 | 0.9243 | Linear direct-load modelling is already very strong, especially for RMSE/R2. |
| Residual Ridge | 1756.61 | 2483.79 | 0.9226 | Naive-96 residual correction is stable and competitive; anchoring on yesterday's load is useful. |
| Residual Lasso | 1721.04 | 2519.85 | 0.9203 | Sparse residual correction keeps most of Ridge's performance, suggesting only a limited subset of features is essential. |
| Residual GBDT | 1884.19 | 2748.96 | 0.9052 | Non-linear residual correction helps over Naive, but does not beat linear models. |
| Direct GBDT | 2337.00 | 3466.59 | 0.8492 | The lightweight non-linear direct model is weaker than linear direct models. |
| FDA-output LSTM | 2245.25 | 3707.23 | 0.8277 | FDA reconstruction smooths curves, but does not improve overall point metrics. |
| Residual LSTM | 2283.65 | 3801.20 | 0.8189 | Only slightly better than Naive lag96 under the current setup. |
| Naive lag96 | 2295.58 | 3807.40 | 0.8183 | Very strong baseline, showing clear daily periodicity in the load series. |

The time-series-only notebook is `compare_timeseries_models.ipynb`. It focuses
on models that mainly use historical load information. Current saved outputs
show:

| Model | MAE | RMSE | R2 | Main interpretation |
|---|---:|---:|---:|---|
| Direct SARIMA | 2131.03 | 3566.05 | 0.8406 | Better than Naive and Residual LSTM, especially at short horizons. |
| Residual LSTM | 2283.65 | 3801.20 | 0.8189 | Does not exploit the seasonal structure as effectively as SARIMA-style modelling. |
| Naive lag96 | 2295.58 | 3807.40 | 0.8183 | Strong because the series has a dominant 96-step daily cycle. |
| Direct LSTM | 7125.85 | 8760.80 | 0.0380 | Diagnostic failure case; the direct LSTM underestimates high-load test periods and should not be treated as a final model. |

The cumulative horizon results show that Direct SARIMA is particularly strong
for short horizons:

| Window | Direct SARIMA RMSE | Interpretation |
|---|---:|---|
| 1-4 | 619.14 | Very strong near-term continuation. |
| 1-12 | 1539.83 | Still clearly better than Naive/LSTM. |
| 1-24 | 2526.28 | Advantage remains, but starts shrinking. |
| 1-48 | 3221.08 | Seasonal extrapolation becomes harder. |
| 1-96 | 3566.05 | Still better than Naive, but the gap is much smaller. |

Overall, the results suggest the following data characteristics:

- The load series has a strong and simple daily periodic structure. This is why `Naive lag96` is already hard to beat.
- Historical load alone contains useful short-horizon information beyond Naive, as shown by `Direct SARIMA`.
- Linear exogenous-feature models are the strongest current approach. `Direct Ridge` and especially `Direct Lasso` show that grid forecast features, lagged load, calendar variables, and selected weather variables explain a large share of the target variation.
- The weak performance of GBDT relative to Ridge/Lasso suggests that the available features mainly contribute through linear or near-linear relationships, rather than complex non-linear interactions.
- The FDA-output LSTM produces smoother reconstructed curves, but this smoothness does not translate into better MAE/RMSE/R2 and may weaken peak prediction.
- The direct LSTM result is mainly diagnostic: simply giving an LSTM `target_load_lag96` as an input does not force it to use this value as a structural anchor. The residual/anchored formulation is much more stable.

Recommended follow-up analyses:

- Compare `Ridge` and `Lasso` coefficients. If Lasso keeps similar accuracy with fewer variables, it supports the argument that only a small set of exogenous features drives most of the improvement.
- Group feature importance by source: lagged load, grid forecast variables, weather, calendar, and price. This can clarify whether improvement mainly comes from power-system forecast data or from general calendar/weather effects.
- Compare Direct vs Residual linear models by horizon and by load level. Direct Lasso has the best overall metrics, while residual models may still be more interpretable as corrections to Naive lag96.
- Analyse peak-load periods separately. FDA-LSTM smoothness and Lasso/Ridge peak behaviour may differ even when overall metrics are similar.
- Report SARIMA cumulative horizon metrics to show that time-series structure is strongest in near-term steps, while exogenous linear models are more valuable for the full 96-step day-ahead curve.

## Minimum GitHub Upload

To run the two notebooks without retraining, upload:

```text
23_all_data.csv
audit_naive96.ipynb
compare_models.ipynb
results_residual_lstm/
  residual_lstm_metadata.json
  residual_lstm_predictions.csv
results_ridge/
  residual_ridge_metadata.json
  residual_ridge_predictions.csv
results_lasso/
  residual_lasso_metadata.json
  residual_lasso_predictions.csv
results_gbdt/
  residual_gbdt_metadata.json
  residual_gbdt_predictions.csv
results_direct_ridge/
  direct_ridge_metadata.json
  direct_ridge_predictions.csv
results_direct_lasso/
  direct_lasso_metadata.json
  direct_lasso_predictions.csv
results_direct_gbdt/
  direct_gbdt_metadata.json
  direct_gbdt_predictions.csv
results_fda/
  fda_output_lstm_metadata.json
  fda_output_lstm_predictions.csv
```

The `.keras`, `.npz`, and training history files are optional for notebook-only
comparison. Use Git LFS for large CSV/NPZ/model artifacts if uploading to
GitHub.

## Reproduce Results

Install core packages:

```bash
pip install numpy pandas matplotlib jupyter
```

TensorFlow is required only for LSTM/FDA training:

```bash
pip install tensorflow
```

Run models:

```bash
python train_lstm.py
python train_ridge.py
python train_lasso.py
python train_gbdt.py
python train_direct_ridge.py
python train_direct_lasso.py
python train_direct_gbdt.py
python train_fda.py
```

Then open:

```text
compare_models.ipynb
```

## Feature Rules

`train_ridge.py`, `train_lasso.py`, `train_gbdt.py`, `train_direct_ridge.py`, `train_direct_lasso.py`, and `train_direct_gbdt.py` use the strict all-without-load-forecast feature set:

- target-time weather and calendar features;
- target-time grid forecast features, excluding direct load forecast;
- actual/cleared exogenous values only as lag-96 values;
- load history only from `t-96` or earlier.

The direct load forecast column is excluded from Residual Ridge.

## Notes

- Keep notebooks, scripts, data, and result folders in the same directory.
- `processed/` and `_archive_old_experiments/` are not required for the current notebooks.
- `results_lstm_features/` is optional and is not part of the main comparison notebook.
