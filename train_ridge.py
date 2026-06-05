# -*- coding: utf-8 -*-
"""
Residual Ridge model for the all-without-load-forecast feature set.

This is the strong linear baseline identified in audit_naive96.ipynb.
It uses the same compliant target-day features as the all-without-load-forecast
LSTM, but fits a point-wise Ridge model:

    relative_residual(t) = f(features_at_t)
    y_hat(t) = naive_96(t) * (1 + relative_residual_hat(t))

The output prediction CSV is intentionally compatible with
compare_models.ipynb and the existing LSTM/FDA prediction files.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

import train_lstm as base
import train_lstm_features as feat


OUTPUT_PREFIX = "residual_ridge"


def standardize_fit(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    mean = np.nanmean(x, axis=0)
    std = np.nanstd(x, axis=0)
    std = np.where(std == 0, 1.0, std)
    return mean, std


def standardize_transform(x: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    return (x - mean) / std


def ridge_fit(x_train: np.ndarray, y_train: np.ndarray, alpha: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    mean, std = standardize_fit(x_train)
    x_scaled = standardize_transform(x_train, mean, std)
    design = np.c_[np.ones(len(x_scaled)), x_scaled]
    penalty = np.eye(design.shape[1])
    penalty[0, 0] = 0.0
    coef = np.linalg.solve(design.T @ design + alpha * penalty, design.T @ y_train)
    return coef, mean, std


def ridge_predict(x_eval: np.ndarray, coef: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    x_scaled = standardize_transform(x_eval, mean, std)
    design = np.c_[np.ones(len(x_scaled)), x_scaled]
    return design @ coef


def relative_residual(target: np.ndarray, naive: np.ndarray) -> np.ndarray:
    return (target - naive) / np.maximum(np.abs(naive), 1e-6)


def flatten_future(arrays: dict[str, np.ndarray], split: str) -> np.ndarray:
    x = arrays[f"X_future_{split}"]
    return x.reshape(-1, x.shape[-1])


def flatten_target(arrays: dict[str, np.ndarray], split: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    target = arrays[f"target_{split}"].reshape(-1)
    naive = arrays[f"naive_{split}"].reshape(-1)
    label = relative_residual(target, naive)
    return label, target, naive


def build_arrays(args: argparse.Namespace):
    raw_df = base.read_and_clean(Path(args.input))
    raw_cols = list(raw_df.columns)
    df = base.add_lag_features(base.add_time_features(raw_df))
    df = feat.add_origin_load_features(df)
    future_frame, future_cols, feature_groups = feat.build_compliant_feature_frame(df, raw_cols)
    df = pd.concat([df, future_frame[[col for col in future_cols if col not in df.columns]]], axis=1)
    df = df.dropna(axis=0, how="any")
    future_frame = df[future_cols]
    history_cols = feat.history_feature_columns(df)
    arrays, scalers = base.build_sequences(
        df=df,
        feature_cols=history_cols,
        future_feature_cols=future_cols,
        future_feature_frame=future_frame,
        lookback=args.lookback,
        horizon=args.horizon,
        train_ratio=args.train_ratio,
        val_ratio=args.val_ratio,
        target_mode="relative_residual_yesterday",
    )
    return arrays, scalers, history_cols, future_cols, feature_groups, raw_cols, df, future_frame


def pointwise_split(
    df: pd.DataFrame,
    future_frame: pd.DataFrame,
    future_cols: list[str],
    train_ratio: float,
    val_ratio: float,
) -> dict[str, pd.DataFrame]:
    work = pd.concat(
        [
            future_frame[future_cols],
            df[[base.TARGET_COL, "load_lag_96"]],
        ],
        axis=1,
    ).replace([np.inf, -np.inf], np.nan).dropna()
    n = len(work)
    train_end = int(n * train_ratio)
    val_end = int(n * (train_ratio + val_ratio))
    return {
        "train": work.iloc[:train_end],
        "val": work.iloc[train_end:val_end],
        "test": work.iloc[val_end:],
    }


def split_xy(frame: pd.DataFrame, future_cols: list[str]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    x = frame[future_cols].to_numpy(dtype=float)
    target = frame[base.TARGET_COL].to_numpy(dtype=float)
    naive = frame["load_lag_96"].to_numpy(dtype=float)
    label = relative_residual(target, naive)
    return x, label, target, naive


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="23_all_data.csv")
    parser.add_argument("--output-dir", default="results_ridge")
    parser.add_argument("--lookback", type=int, default=192)
    parser.add_argument("--horizon", type=int, default=96)
    parser.add_argument("--train-ratio", type=float, default=0.7)
    parser.add_argument("--val-ratio", type=float, default=0.15)
    parser.add_argument("--alphas", default="0,0.1,1,10,100,1000,10000")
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
            raise FileExistsError(
                f"{output_dir} already contains residual Ridge outputs: {sorted(existing)}. "
                "Use --overwrite intentionally or choose a new --output-dir."
            )
    output_dir.mkdir(parents=True, exist_ok=True)

    arrays, scalers, history_cols, future_cols, feature_groups, raw_cols, df, future_frame = build_arrays(args)
    np.savez_compressed(output_dir / f"{OUTPUT_PREFIX}_sequences.npz", **arrays)

    point_splits = pointwise_split(df, future_frame, future_cols, args.train_ratio, args.val_ratio)
    x_train, y_train_label, _, _ = split_xy(point_splits["train"], future_cols)
    x_val, _, y_val_true, y_val_naive = split_xy(point_splits["val"], future_cols)

    alphas = [float(v.strip()) for v in args.alphas.split(",") if v.strip()]
    validation_rows = []
    best = None
    for alpha in alphas:
        coef, mean, std = ridge_fit(x_train, y_train_label, alpha)
        val_residual = ridge_predict(x_val, coef, mean, std)
        val_pred = y_val_naive * (1.0 + val_residual)
        val_metrics = base.evaluate(y_val_true, val_pred)
        validation_rows.append({"alpha": alpha, **val_metrics})
        if best is None or val_metrics["RMSE"] < best["metrics"]["RMSE"]:
            best = {"alpha": alpha, "coef": coef, "mean": mean, "std": std, "metrics": val_metrics}

    x_point_test, y_point_test_label, y_point_test_true, y_point_test_naive = split_xy(point_splits["test"], future_cols)
    point_test_residual = ridge_predict(x_point_test, best["coef"], best["mean"], best["std"])
    point_test_pred = y_point_test_naive * (1.0 + point_test_residual)

    flat_times = pd.to_datetime(arrays["time_test"].reshape(-1))
    flat_steps = np.tile(np.arange(1, args.horizon + 1), arrays["time_test"].shape[0])
    flat_sample_ids = np.repeat(np.arange(arrays["time_test"].shape[0]), args.horizon)
    flat_true = arrays["target_test"].reshape(-1)
    flat_naive = arrays["naive_test"].reshape(-1)
    flat_label_true = relative_residual(flat_true, flat_naive)
    test_start = point_splits["test"].index.min()
    output_mask = flat_times >= test_start

    x_output = future_frame.loc[flat_times[output_mask], future_cols].to_numpy(dtype=float)
    output_residual = ridge_predict(x_output, best["coef"], best["mean"], best["std"])
    output_pred = flat_naive[output_mask] * (1.0 + output_residual)

    pred_df = pd.DataFrame(
        {
            "sample_id": flat_sample_ids[output_mask],
            "forecast_step": flat_steps[output_mask],
            base.TIME_COL: flat_times[output_mask].astype(str),
            "y_true": flat_true[output_mask],
            "y_pred": output_pred,
            "y_pred_calibrated": output_pred,
            "y_label_true": flat_label_true[output_mask],
            "y_label_pred": output_residual,
            "y_naive_yesterday": flat_naive[output_mask],
            "error": output_pred - flat_true[output_mask],
            "calibrated_error": output_pred - flat_true[output_mask],
            "naive_error": flat_naive[output_mask] - flat_true[output_mask],
        }
    )
    pred_df.to_csv(output_dir / f"{OUTPUT_PREFIX}_predictions.csv", index=False, encoding="utf-8-sig")

    metadata = {
        "model": "Residual Ridge all-without-load-forecast",
        "input": args.input,
        "target_column": base.TARGET_COL,
        "feature_availability_rule": (
            "Weather and calendar are target-time available; grid forecast features are target-time "
            "available except direct load forecast; actual/cleared exogenous values are lag96 only."
        ),
        "feature_columns": [],
        "ridge_input_columns": future_cols,
        "sequence_history_feature_columns_not_used_by_ridge": history_cols,
        "future_feature_columns": future_cols,
        "future_feature_groups": feature_groups,
        "excluded_features": {
            "direct_load_forecast": [
                col
                for col in raw_cols
                if feat.chars(0x9884, 0x6D4B, 0x503C) in col
                and feat.chars(0x76F4, 0x8C03, 0x8D1F, 0x8377) in col
            ],
        },
        "lookback": args.lookback,
        "horizon": args.horizon,
        "train_ratio": args.train_ratio,
        "val_ratio": args.val_ratio,
        "alphas": alphas,
        "selected_alpha": best["alpha"],
        "validation_by_alpha": validation_rows,
        "pointwise_split": {
            "train_rows": int(len(point_splits["train"])),
            "val_rows": int(len(point_splits["val"])),
            "test_rows": int(len(point_splits["test"])),
            "train_start": str(point_splits["train"].index.min()),
            "train_end": str(point_splits["train"].index.max()),
            "val_start": str(point_splits["val"].index.min()),
            "val_end": str(point_splits["val"].index.max()),
            "test_start": str(point_splits["test"].index.min()),
            "test_end": str(point_splits["test"].index.max()),
            "note": "Ridge coefficients and alpha are fit with non-overlapping chronological target-time rows.",
        },
        "sequence_shapes": {k: list(v.shape) for k, v in arrays.items() if k.startswith(("X_", "y_"))},
        "scalers": scalers,
        "target_split_summary": base.split_target_summary(arrays, scalers),
        "naive_yesterday_metrics": base.evaluate(y_point_test_true, y_point_test_naive),
        "test_metrics": base.evaluate(y_point_test_true, point_test_pred),
        "test_calibrated_metrics": base.evaluate(y_point_test_true, point_test_pred),
        "test_prediction_diagnostics": base.prediction_diagnostics(y_point_test_true, point_test_pred),
        "test_calibrated_prediction_diagnostics": base.prediction_diagnostics(y_point_test_true, point_test_pred),
        "saved_prediction_metrics": base.evaluate(pred_df["y_true"], pred_df["y_pred_calibrated"]),
    }
    with (output_dir / f"{OUTPUT_PREFIX}_metadata.json").open("w", encoding="utf-8") as f:
        json.dump(metadata, f, ensure_ascii=False, indent=2)
    pd.DataFrame.from_dict(metadata["target_split_summary"], orient="index").to_csv(
        output_dir / f"{OUTPUT_PREFIX}_split_target_summary.csv",
        encoding="utf-8-sig",
    )

    print("Residual Ridge is ready.")
    print(f"Output directory: {output_dir.resolve()}")
    print("selected_alpha:", best["alpha"])
    print(metadata["test_metrics"])


if __name__ == "__main__":
    main()

