# -*- coding: utf-8 -*-
"""
Direct SARIMA-style seasonal model for 96-step load forecasting.

The local runtime used for this project does not include statsmodels, so this
script implements a lightweight SARIMA-style baseline with numpy only:

    z(t) = y(t) - y(t-96)
    z(t) = c + phi_1 z(t-1) + phi_2 z(t-2) + ... + error(t)
    y_hat(t) = y_available_or_predicted(t-96) + z_hat(t)

This corresponds to a SARIMA(p,0,0)x(P,1,0)[96]-style model: one seasonal
difference at the daily period, plus AR terms over the seasonally differenced
series. Candidate lag sets and ridge stabilisation strengths are selected by
validation RMSE. During test prediction each forecast origin uses only actual
load history up to the origin, then recursively forecasts the next 96 points.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

import train_lstm as base


OUTPUT_PREFIX = "direct_sarima"
SEASONAL_PERIOD = 96


def parse_lags(value: str) -> list[int]:
    lags = [int(part.strip()) for part in value.split(",") if part.strip()]
    if not lags or any(lag <= 0 for lag in lags):
        raise ValueError("--ar-lags must contain positive integer lags.")
    return sorted(set(lags))


def parse_lag_sets(value: str) -> list[list[int]]:
    return [parse_lags(part) for part in value.split(";") if part.strip()]


def parse_float_grid(value: str) -> list[float]:
    grid = [float(part.strip()) for part in value.split(",") if part.strip()]
    if not grid or any(alpha < 0 for alpha in grid):
        raise ValueError("Alpha grid must contain non-negative numbers.")
    return grid


def fit_sarima_style(
    y: np.ndarray,
    train_end: int,
    seasonal_period: int,
    ar_lags: list[int],
    alpha: float,
) -> dict:
    z = np.full(len(y), np.nan, dtype=float)
    z[seasonal_period:] = y[seasonal_period:] - y[:-seasonal_period]
    max_lag = max(ar_lags)
    rows = []
    target = []
    start = seasonal_period + max_lag
    for idx in range(start, train_end):
        values = [z[idx - lag] for lag in ar_lags]
        if np.isfinite(z[idx]) and np.all(np.isfinite(values)):
            rows.append([1.0, *values])
            target.append(z[idx])
    x = np.asarray(rows, dtype=float)
    target_arr = np.asarray(target, dtype=float)
    if len(target_arr) == 0:
        raise RuntimeError("Not enough training rows for the requested AR lags.")

    penalty = np.eye(x.shape[1], dtype=float)
    penalty[0, 0] = 0.0
    coef = np.linalg.solve(x.T @ x + alpha * penalty, x.T @ target_arr)
    fitted = x @ coef
    return {
        "coef": coef,
        "ar_lags": ar_lags,
        "seasonal_period": seasonal_period,
        "alpha": alpha,
        "train_rows": int(len(target_arr)),
        "train_label_rmse": float(np.sqrt(np.mean((target_arr - fitted) ** 2))),
        "train_label_mae": float(np.mean(np.abs(target_arr - fitted))),
    }


def select_sarima_style_model(
    y: np.ndarray,
    train_end: int,
    arrays: dict[str, np.ndarray],
    df: pd.DataFrame,
    seasonal_period: int,
    lag_sets: list[list[int]],
    alpha_grid: list[float],
    horizon: int,
) -> tuple[dict, list[dict]]:
    validation_rows = []
    best = None
    y_val_true = arrays["target_val"]
    for ar_lags in lag_sets:
        for alpha in alpha_grid:
            model = fit_sarima_style(
                y=y,
                train_end=train_end,
                seasonal_period=seasonal_period,
                ar_lags=ar_lags,
                alpha=alpha,
            )
            y_val_pred = predict_split(arrays, "val", df, y, model, horizon)
            val_metrics = base.evaluate(y_val_true.reshape(-1), y_val_pred.reshape(-1))
            row = {
                "ar_lags": ar_lags,
                "alpha": alpha,
                "train_label_rmse": model["train_label_rmse"],
                **val_metrics,
            }
            validation_rows.append(row)
            if best is None or val_metrics["RMSE"] < best["metrics"]["RMSE"]:
                best = {"model": model, "metrics": val_metrics}
    if best is None:
        raise RuntimeError("No SARIMA-style candidate model could be fit.")
    return best["model"], validation_rows


def known_or_predicted_y(
    position: int,
    origin: int,
    y_actual: np.ndarray,
    y_pred_by_position: dict[int, float],
) -> float:
    if position <= origin:
        return float(y_actual[position])
    return float(y_pred_by_position[position])


def known_or_predicted_z(
    position: int,
    origin: int,
    y_actual: np.ndarray,
    y_pred_by_position: dict[int, float],
    z_pred_by_position: dict[int, float],
    seasonal_period: int,
) -> float:
    if position in z_pred_by_position:
        return float(z_pred_by_position[position])
    if position <= origin and position - seasonal_period >= 0:
        return float(y_actual[position] - y_actual[position - seasonal_period])
    raise KeyError(f"z({position}) is not available at origin {origin}.")


def forecast_one_origin(
    y_actual: np.ndarray,
    origin: int,
    horizon: int,
    model: dict,
) -> np.ndarray:
    coef = model["coef"]
    ar_lags = model["ar_lags"]
    seasonal_period = model["seasonal_period"]
    y_pred_by_position: dict[int, float] = {}
    z_pred_by_position: dict[int, float] = {}
    preds = []

    for step in range(1, horizon + 1):
        position = origin + step
        lagged_z = [
            known_or_predicted_z(position - lag, origin, y_actual, y_pred_by_position, z_pred_by_position, seasonal_period)
            for lag in ar_lags
        ]
        z_hat = float(coef[0] + np.dot(coef[1:], np.asarray(lagged_z, dtype=float)))
        seasonal_base = known_or_predicted_y(position - seasonal_period, origin, y_actual, y_pred_by_position)
        y_hat = seasonal_base + z_hat
        z_pred_by_position[position] = z_hat
        y_pred_by_position[position] = y_hat
        preds.append(y_hat)
    return np.asarray(preds, dtype=float)


def build_sequence_frame(
    df: pd.DataFrame,
    lookback: int,
    horizon: int,
    train_ratio: float,
    val_ratio: float,
) -> tuple[dict[str, np.ndarray], dict]:
    feature_cols = [base.TARGET_COL]
    arrays, scalers = base.build_sequences(
        df=df,
        feature_cols=feature_cols,
        future_feature_cols=[],
        future_feature_frame=None,
        lookback=lookback,
        horizon=horizon,
        train_ratio=train_ratio,
        val_ratio=val_ratio,
        target_mode="direct",
    )
    return arrays, scalers


def predict_split(
    arrays: dict[str, np.ndarray],
    split: str,
    df: pd.DataFrame,
    y_actual: np.ndarray,
    model: dict,
    horizon: int,
) -> np.ndarray:
    times = pd.to_datetime(arrays[f"time_{split}"][:, 0])
    first_positions = df.index.get_indexer(times)
    if np.any(first_positions < 0):
        raise RuntimeError(f"Could not align {split} forecast times to the source dataframe index.")
    origins = first_positions - 1
    return np.asarray(
        [forecast_one_origin(y_actual, int(origin), horizon, model) for origin in origins],
        dtype=float,
    )


def prediction_dataframe(
    arrays: dict[str, np.ndarray],
    split: str,
    y_pred: np.ndarray,
    horizon: int,
) -> pd.DataFrame:
    flat_times = pd.to_datetime(arrays[f"time_{split}"].reshape(-1))
    flat_steps = np.tile(np.arange(1, horizon + 1), arrays[f"time_{split}"].shape[0])
    flat_sample_ids = np.repeat(np.arange(arrays[f"time_{split}"].shape[0]), horizon)
    flat_true = arrays[f"target_{split}"].reshape(-1)
    flat_naive = arrays[f"naive_{split}"].reshape(-1)
    flat_pred = y_pred.reshape(-1)
    return pd.DataFrame(
        {
            "sample_id": flat_sample_ids,
            "forecast_step": flat_steps,
            base.TIME_COL: flat_times.astype(str),
            "y_true": flat_true,
            "y_pred": flat_pred,
            "y_pred_calibrated": flat_pred,
            "y_label_true": flat_true,
            "y_label_pred": flat_pred,
            "y_naive_yesterday": flat_naive,
            "error": flat_pred - flat_true,
            "calibrated_error": flat_pred - flat_true,
            "naive_error": flat_naive - flat_true,
        }
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="23_all_data.csv")
    parser.add_argument("--output-dir", default="results_direct_sarima")
    parser.add_argument("--lookback", type=int, default=288)
    parser.add_argument("--horizon", type=int, default=96)
    parser.add_argument("--train-ratio", type=float, default=0.7)
    parser.add_argument("--val-ratio", type=float, default=0.15)
    parser.add_argument("--seasonal-period", type=int, default=SEASONAL_PERIOD)
    parser.add_argument(
        "--lag-sets",
        default=(
            "1,2,3,4,96,192;"
            "1,2,3,4,24,48,96,192;"
            "1,2,4,8,16,96,192,672;"
            "1,2,3,4,95,96,97,192;"
            "1,2,3,4,96,97,192,193"
        ),
        help="Semicolon-separated SARIMA-style AR lag candidates over z(t)=y(t)-y(t-s).",
    )
    parser.add_argument("--alpha-grid", default="0,0.000001,0.001,0.1,1,10")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    protected_outputs = {
        f"{OUTPUT_PREFIX}_predictions.csv",
        f"{OUTPUT_PREFIX}_metadata.json",
        f"{OUTPUT_PREFIX}_sequences.npz",
    }
    if output_dir.exists() and not args.overwrite:
        existing = protected_outputs.intersection({path.name for path in output_dir.iterdir() if path.is_file()})
        if existing:
            raise FileExistsError(f"{output_dir} contains {sorted(existing)}. Use --overwrite.")
    output_dir.mkdir(parents=True, exist_ok=True)

    lag_sets = parse_lag_sets(args.lag_sets)
    alpha_grid = parse_float_grid(args.alpha_grid)
    df = base.add_lag_features(base.add_time_features(base.read_and_clean(Path(args.input))))
    df = df.dropna(axis=0, how="any")
    arrays, scalers = build_sequence_frame(df, args.lookback, args.horizon, args.train_ratio, args.val_ratio)
    np.savez_compressed(output_dir / f"{OUTPUT_PREFIX}_sequences.npz", **arrays)

    y_actual = df[base.TARGET_COL].to_numpy(dtype=float)
    train_end = int(len(df) * args.train_ratio)
    val_end = int(len(df) * (args.train_ratio + args.val_ratio))
    model, validation_rows = select_sarima_style_model(
        y=y_actual,
        train_end=train_end,
        arrays=arrays,
        df=df,
        seasonal_period=args.seasonal_period,
        lag_sets=lag_sets,
        alpha_grid=alpha_grid,
        horizon=args.horizon,
    )

    y_test_pred = predict_split(arrays, "test", df, y_actual, model, args.horizon)
    pred_df = prediction_dataframe(arrays, "test", y_test_pred, args.horizon)
    pred_df.to_csv(output_dir / f"{OUTPUT_PREFIX}_predictions.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(validation_rows).to_csv(output_dir / f"{OUTPUT_PREFIX}_validation.csv", index=False, encoding="utf-8-sig")

    y_val_true = arrays["target_val"]
    y_test_true = arrays["target_test"]
    y_val_pred = predict_split(arrays, "val", df, y_actual, model, args.horizon)
    metadata = {
        "model": "Direct SARIMA-style seasonal AR",
        "implementation_note": (
            "Numpy-only SARIMA(p,0,0)x(P,1,0)[s]-style model because statsmodels "
            "is not installed. Candidate lag sets and alpha are selected by validation RMSE."
        ),
        "input": args.input,
        "target_column": base.TARGET_COL,
        "modeling_target": "direct load value; no exogenous features",
        "equation": "z(t)=y(t)-y(t-seasonal_period); z(t)=c+sum phi_lag*z(t-lag); y_hat(t)=y(t-seasonal_period)+z_hat(t)",
        "lookback": args.lookback,
        "horizon": args.horizon,
        "train_ratio": args.train_ratio,
        "val_ratio": args.val_ratio,
        "seasonal_period": args.seasonal_period,
        "candidate_lag_sets": lag_sets,
        "alpha_grid": alpha_grid,
        "selected_ar_lags": model["ar_lags"],
        "selected_alpha": model["alpha"],
        "validation_by_candidate": validation_rows,
        "train_rows": int(model["train_rows"]),
        "train_end": str(df.index[train_end - 1]),
        "val_end": str(df.index[val_end - 1]),
        "coef": [float(v) for v in model["coef"]],
        "train_label_rmse": model["train_label_rmse"],
        "train_label_mae": model["train_label_mae"],
        "sequence_shapes": {k: list(v.shape) for k, v in arrays.items() if k.startswith(("X_", "y_"))},
        "scalers": scalers,
        "target_split_summary": base.split_target_summary(arrays, scalers),
        "naive_yesterday_metrics": base.evaluate(y_test_true.reshape(-1), arrays["naive_test"].reshape(-1)),
        "val_metrics": base.evaluate(y_val_true.reshape(-1), y_val_pred.reshape(-1)),
        "test_metrics": base.evaluate(y_test_true.reshape(-1), y_test_pred.reshape(-1)),
        "test_calibrated_metrics": base.evaluate(y_test_true.reshape(-1), y_test_pred.reshape(-1)),
        "test_prediction_diagnostics": base.prediction_diagnostics(y_test_true.reshape(-1), y_test_pred.reshape(-1)),
        "test_calibrated_prediction_diagnostics": base.prediction_diagnostics(y_test_true.reshape(-1), y_test_pred.reshape(-1)),
        "saved_prediction_metrics": base.evaluate(pred_df["y_true"], pred_df["y_pred_calibrated"]),
    }
    with (output_dir / f"{OUTPUT_PREFIX}_metadata.json").open("w", encoding="utf-8") as f:
        json.dump(metadata, f, ensure_ascii=False, indent=2)
    pd.DataFrame.from_dict(metadata["target_split_summary"], orient="index").to_csv(
        output_dir / f"{OUTPUT_PREFIX}_split_target_summary.csv",
        encoding="utf-8-sig",
    )

    print("Direct SARIMA-style model is ready.")
    print(f"Output directory: {output_dir.resolve()}")
    print("selected_ar_lags:", model["ar_lags"])
    print("selected_alpha:", model["alpha"])
    print(metadata["test_metrics"])


if __name__ == "__main__":
    main()
