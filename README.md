# Load Forecasting Experiments

This project compares four one-day-ahead, 96-step load forecasting methods:

- `Naive lag96`: yesterday-same-time load.
- `Baseline LSTM`: residual LSTM without FDA output compression.
- `Residual Ridge`: point-wise Ridge correction on naive-96 relative residuals.
- `FDA LSTM`: LSTM predicts FPCA/FDA scores and reconstructs the residual curve.

## Files

```text
.
|-- 23_all_data.csv
|-- audit_naive96.ipynb
|-- compare_models.ipynb
|-- train_lstm.py
|-- train_ridge.py
|-- train_fda.py
|-- train_lstm_features.py
|-- results_lstm/
|-- results_ridge/
|-- results_fda/
`-- results_lstm_features/
```

Main notebooks:

- `audit_naive96.ipynb`: checks naive-96 residual autocorrelation and feature explainability.
- `compare_models.ipynb`: compares Baseline LSTM, Residual Ridge, Naive lag96, and FDA LSTM.

Main scripts:

- `train_lstm.py`: trains the baseline residual LSTM.
- `train_ridge.py`: trains the all-without-load-forecast residual Ridge model.
- `train_fda.py`: trains the FDA-output LSTM.
- `train_lstm_features.py`: optional LSTM using the same all-without-load-forecast feature set.

## Minimum GitHub Upload

To run the two notebooks without retraining, upload:

```text
23_all_data.csv
audit_naive96.ipynb
compare_models.ipynb
results_lstm/
  baseline_lstm_metadata.json
  baseline_lstm_predictions.csv
results_ridge/
  residual_ridge_metadata.json
  residual_ridge_predictions.csv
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
python train_fda.py
```

Then open:

```text
compare_models.ipynb
```

## Feature Rules

`train_ridge.py` uses the strict all-without-load-forecast feature set:

- target-time weather and calendar features;
- target-time grid forecast features, excluding direct load forecast;
- actual/cleared exogenous values only as lag-96 values;
- load history only from `t-96` or earlier.

The direct load forecast column is excluded from Residual Ridge.

## Notes

- Keep notebooks, scripts, data, and result folders in the same directory.
- `processed/` and `_archive_old_experiments/` are not required for the current notebooks.
- `results_lstm_features/` is optional and is not part of the main comparison notebook.
