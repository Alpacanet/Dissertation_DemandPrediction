# -*- coding: utf-8 -*-
"""
Compliant all-without-load-forecast residual LSTM.

This experiment follows the feature-availability rule checked in
audit_naive96.ipynb:

- target-time weather and calendar features are allowed;
- target-time grid forecast features are allowed, except direct load forecast;
- actual/cleared exogenous values are only used as lag-96 values;
- yesterday-same-time load is the naive baseline.

The model predicts a 96-step relative residual curve and restores load by:

    y_hat = naive_96 * (1 + predicted_relative_residual)
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

import train_lstm as base


POINTS_PER_DAY = 96
POINTS_PER_WEEK = 96 * 7
OUTPUT_PREFIX = "all_without_load_forecast_lstm"


def chars(*codes: int) -> str:
    return "".join(chr(code) for code in codes)


def forecast_feature_columns(raw_cols: list[str], df: pd.DataFrame) -> list[str]:
    forecast_token = chars(0x9884, 0x6D4B, 0x503C)
    forecast_price_cols = {
        chars(0x5B9E, 0x65F6, 0x9884, 0x6D4B, 0x7535, 0x4EF7),
        chars(0x65E5, 0x524D, 0x9884, 0x6D4B, 0x7535, 0x4EF7),
    }
    load_name_token = chars(0x76F4, 0x8C03, 0x8D1F, 0x8377)
    return [
        col
        for col in raw_cols
        if col in df.columns
        and (forecast_token in col or col in forecast_price_cols)
        and load_name_token not in col
    ]


def calendar_columns(raw_cols: list[str], df: pd.DataFrame) -> list[str]:
    generated = [
        "slot_sin",
        "slot_cos",
        "dow_sin",
        "dow_cos",
        "month_sin",
        "month_cos",
        "is_month_start",
        "is_month_end",
    ]
    weather = set(weather_columns(raw_cols, df))
    forecasts = set(forecast_feature_columns(raw_cols, df))
    original = [
        col
        for col in raw_cols
        if col in df.columns
        and col not in weather
        and col not in forecasts
        and col != base.TARGET_COL
        and df[col].nunique(dropna=True) <= 12
    ]
    selected = [col for col in generated if col in df.columns]
    selected.extend(col for col in original if col not in selected)
    return selected


def weather_columns(raw_cols: list[str], df: pd.DataFrame) -> list[str]:
    return [col for col in raw_cols[:8] if col in df.columns]


def actual_exogenous_columns(raw_cols: list[str], df: pd.DataFrame) -> list[str]:
    actual_token = chars(0x5B9E, 0x9645, 0x503C)
    clear_token = chars(0x51FA, 0x6E05)
    return [
        col
        for col in raw_cols
        if col in df.columns
        and col != base.TARGET_COL
        and (actual_token in col or clear_token in col)
    ]


def add_origin_load_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    y = out[base.TARGET_COL]
    out["origin_load_lag_1"] = y.shift(POINTS_PER_DAY)
    out["origin_load_lag_2"] = y.shift(POINTS_PER_DAY + 1)
    out["origin_load_lag_4"] = y.shift(POINTS_PER_DAY + 3)
    out["origin_load_lag_96"] = y.shift(POINTS_PER_DAY * 2)
    out["origin_load_lag_192"] = y.shift(POINTS_PER_DAY * 3)
    out["origin_load_lag_672"] = y.shift(POINTS_PER_DAY + POINTS_PER_WEEK)
    out["origin_load_roll_4_mean"] = y.shift(POINTS_PER_DAY).rolling(4).mean()
    out["origin_load_roll_16_mean"] = y.shift(POINTS_PER_DAY).rolling(16).mean()
    out["origin_load_roll_96_mean"] = y.shift(POINTS_PER_DAY).rolling(POINTS_PER_DAY).mean()
    out["origin_load_roll_96_std"] = y.shift(POINTS_PER_DAY).rolling(POINTS_PER_DAY).std()
    out["origin_load_roll_672_mean"] = y.shift(POINTS_PER_DAY).rolling(POINTS_PER_WEEK).mean()
    return out


def build_compliant_feature_frame(
    df: pd.DataFrame,
    raw_cols: list[str],
) -> tuple[pd.DataFrame, list[str], dict[str, list[str]]]:
    parts = []
    groups: dict[str, list[str]] = {}

    groups["calendar"] = calendar_columns(raw_cols, df)
    groups["weather_target_time"] = weather_columns(raw_cols, df)
    groups["forecast_without_load_forecast"] = forecast_feature_columns(raw_cols, df)

    actual_cols = actual_exogenous_columns(raw_cols, df)
    yesterday_actual = df[actual_cols].shift(POINTS_PER_DAY) if actual_cols else pd.DataFrame(index=df.index)
    yesterday_actual.columns = [f"yesterday_{col}" for col in yesterday_actual.columns]
    groups["yesterday_actual_exog"] = list(yesterday_actual.columns)

    groups["origin_load_history"] = [col for col in df.columns if col.startswith("origin_load_")]

    for group_name in [
        "calendar",
        "weather_target_time",
        "forecast_without_load_forecast",
        "origin_load_history",
    ]:
        cols = groups[group_name]
        if cols:
            parts.append(df[cols])
    if len(yesterday_actual.columns):
        parts.append(yesterday_actual)

    future_frame = pd.concat(parts, axis=1)
    future_cols = []
    for group_name in [
        "calendar",
        "weather_target_time",
        "forecast_without_load_forecast",
        "yesterday_actual_exog",
        "origin_load_history",
    ]:
        for col in groups[group_name]:
            if col in future_frame.columns and col not in future_cols:
                future_cols.append(col)

    return future_frame, future_cols, groups


def history_feature_columns(df: pd.DataFrame) -> list[str]:
    candidates = [
        base.TARGET_COL,
        "load_lag_1",
        "load_lag_2",
        "load_lag_4",
        "load_lag_96",
        "load_lag_192",
        "load_lag_672",
        "load_roll_4_mean",
        "load_roll_4_std",
        "load_roll_16_mean",
        "load_roll_96_mean",
        "load_roll_96_std",
        "load_roll_672_mean",
        "slot_sin",
        "slot_cos",
        "dow_sin",
        "dow_cos",
        "month_sin",
        "month_cos",
        "is_month_start",
        "is_month_end",
    ]
    return [col for col in candidates if col in df.columns]


def model_inputs(arrays: dict[str, np.ndarray], split: str):
    return [arrays[f"X_{split}"], arrays[f"X_future_{split}"]]


def write_predictions(
    output_dir: Path,
    arrays: dict[str, np.ndarray],
    scalers: dict,
    model,
    args: argparse.Namespace,
    metadata: dict,
) -> None:
    y_val_pred_scaled = model.predict(model_inputs(arrays, "val"), verbose=0)
    y_val_label_pred = base.inverse_minmax(y_val_pred_scaled, scalers["y_min"], scalers["y_scale"])
    y_val_label_true = base.inverse_minmax(arrays["y_val"], scalers["y_min"], scalers["y_scale"])
    y_val_pred = base.restore_target_from_label(y_val_label_pred, arrays["naive_val"], args.target_mode)
    y_val_true = base.restore_target_from_label(y_val_label_true, arrays["naive_val"], args.target_mode)

    y_pred_scaled = model.predict(model_inputs(arrays, "test"), verbose=0)
    y_label_pred = base.inverse_minmax(y_pred_scaled, scalers["y_min"], scalers["y_scale"])
    y_label_true = base.inverse_minmax(arrays["y_test"], scalers["y_min"], scalers["y_scale"])
    y_pred = base.restore_target_from_label(y_label_pred, arrays["naive_test"], args.target_mode)
    y_true = base.restore_target_from_label(y_label_true, arrays["naive_test"], args.target_mode)

    calibration_coef, calibration_info = base.fit_linear_calibration(
        y_val_true,
        y_val_pred,
        arrays["naive_val"],
        args.calibration,
    )
    y_val_calibrated = base.apply_linear_calibration(
        y_val_pred,
        arrays["naive_val"],
        calibration_coef,
        args.calibration,
    )
    y_pred_calibrated = base.apply_linear_calibration(
        y_pred,
        arrays["naive_test"],
        calibration_coef,
        args.calibration,
    )

    metadata["val_metrics"] = base.evaluate(y_val_true, y_val_pred)
    metadata["val_calibrated_metrics"] = base.evaluate(y_val_true, y_val_calibrated)
    metadata["calibration_details"] = calibration_info
    metadata["test_metrics"] = base.evaluate(y_true, y_pred)
    metadata["test_calibrated_metrics"] = base.evaluate(y_true, y_pred_calibrated)
    metadata["val_per_horizon_metrics"] = base.per_horizon_metrics(y_val_true, y_val_pred)
    metadata["test_per_horizon_metrics"] = base.per_horizon_metrics(y_true, y_pred)
    metadata["test_calibrated_per_horizon_metrics"] = base.per_horizon_metrics(y_true, y_pred_calibrated)
    metadata["test_prediction_diagnostics"] = base.prediction_diagnostics(y_true, y_pred)
    metadata["test_calibrated_prediction_diagnostics"] = base.prediction_diagnostics(y_true, y_pred_calibrated)

    sample_count, horizon = y_true.shape
    pred_df = pd.DataFrame(
        {
            "sample_id": np.repeat(np.arange(sample_count), horizon),
            "forecast_step": np.tile(np.arange(1, horizon + 1), sample_count),
            base.TIME_COL: arrays["time_test"].reshape(-1),
            "y_true": y_true.reshape(-1),
            "y_pred": y_pred.reshape(-1),
            "y_pred_calibrated": y_pred_calibrated.reshape(-1),
            "y_label_true": y_label_true.reshape(-1),
            "y_label_pred": y_label_pred.reshape(-1),
            "y_naive_yesterday": arrays["naive_test"].reshape(-1),
            "error": (y_pred - y_true).reshape(-1),
            "calibrated_error": (y_pred_calibrated - y_true).reshape(-1),
            "naive_error": (arrays["naive_test"] - y_true).reshape(-1),
        }
    )
    pred_df.to_csv(output_dir / f"{OUTPUT_PREFIX}_predictions.csv", index=False, encoding="utf-8-sig")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="23_all_data.csv")
    parser.add_argument("--output-dir", default="results_lstm_features")
    parser.add_argument("--lookback", type=int, default=192)
    parser.add_argument("--horizon", type=int, default=96)
    parser.add_argument("--train-ratio", type=float, default=0.7)
    parser.add_argument("--val-ratio", type=float, default=0.15)
    parser.add_argument("--rnn-type", choices=["lstm", "gru"], default="lstm")
    parser.add_argument("--num-rnn-layers", type=int, choices=[1, 2], default=1)
    parser.add_argument("--hidden-size", type=int, default=64)
    parser.add_argument("--dense-size", type=int, default=64)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--early-min-delta", type=float, default=1e-5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--target-mode",
        choices=["relative_residual_yesterday", "residual_yesterday", "direct"],
        default="relative_residual_yesterday",
    )
    parser.add_argument("--calibration", choices=["blend_naive", "linear", "bias", "none"], default="none")
    parser.add_argument("--loss", choices=["huber", "mse"], default="huber")
    parser.add_argument("--save-sequences-only", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    base.set_seed(args.seed)
    output_dir = Path(args.output_dir)
    protected_outputs = {
        f"{OUTPUT_PREFIX}_model.keras",
        f"{OUTPUT_PREFIX}_predictions.csv",
        f"{OUTPUT_PREFIX}_history.csv",
        f"{OUTPUT_PREFIX}_metadata.json",
    }
    if output_dir.exists() and not args.overwrite:
        existing = protected_outputs.intersection({path.name for path in output_dir.iterdir() if path.is_file()})
        if existing:
            raise FileExistsError(
                f"{output_dir} already contains experiment outputs: {sorted(existing)}. "
                "Use --overwrite intentionally or choose a new --output-dir."
            )
    output_dir.mkdir(parents=True, exist_ok=True)

    raw_df = base.read_and_clean(Path(args.input))
    raw_cols = list(raw_df.columns)
    df = base.add_lag_features(base.add_time_features(raw_df))
    df = add_origin_load_features(df)
    future_frame, future_cols, feature_groups = build_compliant_feature_frame(df, raw_cols)
    df = pd.concat([df, future_frame[[col for col in future_cols if col not in df.columns]]], axis=1)
    df = df.dropna(axis=0, how="any")
    future_frame = df[future_cols]
    feature_cols = history_feature_columns(df)

    arrays, scalers = base.build_sequences(
        df=df,
        feature_cols=feature_cols,
        future_feature_cols=future_cols,
        future_feature_frame=future_frame,
        lookback=args.lookback,
        horizon=args.horizon,
        train_ratio=args.train_ratio,
        val_ratio=args.val_ratio,
        target_mode=args.target_mode,
    )
    np.savez_compressed(output_dir / f"{OUTPUT_PREFIX}_sequences.npz", **arrays)

    metadata = {
        "model": "All-without-load-forecast residual LSTM",
        "input": args.input,
        "target_column": base.TARGET_COL,
        "feature_availability_rule": (
            "Weather and calendar are target-time available; grid forecast features are target-time "
            "available except direct load forecast; actual/cleared exogenous values are lag96 only."
        ),
        "feature_columns": feature_cols,
        "future_feature_columns": future_cols,
        "future_feature_groups": feature_groups,
        "excluded_features": {
            "direct_load_forecast": [
                col
                for col in raw_cols
                if col in raw_df.columns
                and chars(0x9884, 0x6D4B, 0x503C) in col
                and chars(0x76F4, 0x8C03, 0x8D1F, 0x8377) in col
            ],
        },
        "model_architecture": {
            "architecture": "history LSTM plus flattened 96-step future feature embedding",
            "rnn_type": args.rnn_type,
            "num_rnn_layers": args.num_rnn_layers,
            "hidden_size": args.hidden_size,
            "dense_size": args.dense_size,
            "dropout": args.dropout,
            "epochs": args.epochs,
            "patience": args.patience,
            "early_min_delta": args.early_min_delta,
        },
        "lookback": args.lookback,
        "horizon": args.horizon,
        "target_mode": args.target_mode,
        "calibration": args.calibration,
        "loss": args.loss,
        "train_ratio": args.train_ratio,
        "val_ratio": args.val_ratio,
        "sequence_shapes": {k: list(v.shape) for k, v in arrays.items() if k.startswith(("X_", "y_"))},
        "scalers": scalers,
    }
    metadata["target_split_summary"] = base.split_target_summary(arrays, scalers)
    metadata["naive_yesterday_metrics"] = base.evaluate(arrays["target_test"], arrays["naive_test"])
    metadata["naive_yesterday_per_horizon_metrics"] = base.per_horizon_metrics(
        arrays["target_test"],
        arrays["naive_test"],
    )
    metadata["naive_yesterday_prediction_diagnostics"] = base.prediction_diagnostics(
        arrays["target_test"],
        arrays["naive_test"],
    )

    if not args.save_sequences_only:
        model, history = base.train_lstm(arrays, args)
        model.save(output_dir / f"{OUTPUT_PREFIX}_model.keras")
        write_predictions(output_dir, arrays, scalers, model, args, metadata)
        metadata["best_val_loss"] = float(np.min(history.history["val_loss"]))
        metadata["epochs_ran"] = int(len(history.history["loss"]))
        pd.DataFrame(history.history).to_csv(output_dir / f"{OUTPUT_PREFIX}_history.csv", index=False)

    pd.DataFrame.from_dict(metadata["target_split_summary"], orient="index").to_csv(
        output_dir / f"{OUTPUT_PREFIX}_split_target_summary.csv",
        encoding="utf-8-sig",
    )
    with (output_dir / f"{OUTPUT_PREFIX}_metadata.json").open("w", encoding="utf-8") as f:
        json.dump(metadata, f, ensure_ascii=False, indent=2)

    print("All-without-load-forecast residual LSTM is ready.")
    print(f"Output directory: {output_dir.resolve()}")
    print(metadata["sequence_shapes"])
    if "test_metrics" in metadata:
        print(metadata["test_metrics"])


if __name__ == "__main__":
    main()

