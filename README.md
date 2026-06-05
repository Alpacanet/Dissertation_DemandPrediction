# Dissertation LSTM/FDA Forecasting Experiments

This repository contains notebook-based analysis for comparing a 96-step
naive load forecast, a baseline LSTM model, and an FDA-output LSTM model.

The current notebooks are:

- `compare_naive_lstm_fda.ipynb`: compares saved Baseline LSTM and FDA-output
  LSTM predictions against the naive lag-96 baseline.
- `naive96_residual_audit.ipynb`: audits the residuals of the naive lag-96
  baseline directly from the original time-series data.

## Minimum Files Needed on GitHub

If you upload `compare_naive_lstm_fda.ipynb` and `naive96_residual_audit.ipynb`
to GitHub and want both notebooks to run stably without retraining, upload
these files and folders as well:

```text
23_all_data.csv
results_lstm_baseline/
  baseline_lstm_metadata.json
  baseline_lstm_predictions.csv
results_fda_lstm/
  fda_output_lstm_metadata.json
  fda_output_lstm_predictions.csv
```

Why these files are needed:

- `naive96_residual_audit.ipynb` reads `23_all_data.csv`.
- `compare_naive_lstm_fda.ipynb` reads prediction and metadata files from
  `results_lstm_baseline/` and `results_fda_lstm/`.
- The `.keras`, `.npz`, and training history CSV files are not required for the
  two notebooks above if you only want to reproduce the saved comparison
  tables and plots.

Optional but useful files:

```text
train_lstm_baseline.py
train_fda_lstm.py
results_lstm_baseline/baseline_lstm_history.csv
results_fda_lstm/fda_output_lstm_history.csv
results_lstm_baseline/baseline_lstm_model.keras
results_fda_lstm/fda_output_lstm_model.keras
results_lstm_baseline/baseline_lstm_sequences.npz
results_fda_lstm/fda_output_lstm_sequences.npz
```

Upload the optional files if you want others to inspect training curves, load
the trained Keras models, or debug the generated sequence arrays. For GitHub,
consider Git LFS for large CSV/NPZ/model artifacts.

## Reproducing From Scratch

If you want another user to regenerate the model result folders instead of
using saved predictions, upload at least:

```text
23_all_data.csv
train_lstm_baseline.py
train_fda_lstm.py
compare_naive_lstm_fda.ipynb
naive96_residual_audit.ipynb
```

Then run:

```bash
python train_lstm_baseline.py
python train_fda_lstm.py
```

The scripts create:

```text
results_lstm_baseline/
results_fda_lstm/
```

After those folders exist, run `compare_naive_lstm_fda.ipynb`.

## Python Environment

Recommended packages:

```bash
pip install numpy pandas matplotlib jupyter tensorflow
```

TensorFlow is only needed for training or loading Keras models. If you only run
the two current notebooks with saved prediction CSVs, the core requirements are:

```bash
pip install numpy pandas matplotlib jupyter
```

## Project Layout

```text
.
|-- 23_all_data.csv
|-- compare_naive_lstm_fda.ipynb
|-- naive96_residual_audit.ipynb
|-- train_lstm_baseline.py
|-- train_fda_lstm.py
|-- results_lstm_baseline/
|   |-- baseline_lstm_metadata.json
|   |-- baseline_lstm_predictions.csv
|   |-- baseline_lstm_history.csv
|   |-- baseline_lstm_model.keras
|   `-- baseline_lstm_sequences.npz
`-- results_fda_lstm/
    |-- fda_output_lstm_metadata.json
    |-- fda_output_lstm_predictions.csv
    |-- fda_output_lstm_history.csv
    |-- fda_output_lstm_model.keras
    `-- fda_output_lstm_sequences.npz
```

The `processed/` and `_archive_old_experiments/` folders are not required for
the two current notebooks listed above.

## Notes

- Keep the relative paths unchanged. The notebooks expect data and result
  folders to be in the same directory as the notebooks.
- The prediction CSV files are large because they store one row per forecast
  sample and horizon step.
- If a result file is missing, `compare_naive_lstm_fda.ipynb` may still open,
  but model comparison cells will be incomplete.
