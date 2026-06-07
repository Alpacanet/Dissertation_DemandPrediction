# -*- coding: utf-8 -*-
"""
Residual Lasso model for the all-without-load-forecast feature set.

This model uses the same strict point-wise target-time rows and input columns
as train_ridge.py, but applies an L1 penalty so the residual correction can be
interpreted as a sparse linear relationship.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

import train_lstm as base
import train_lstm_features as feat
import train_ridge as ridge


OUTPUT_PREFIX = "residual_lasso"


def soft_threshold(value: float, alpha: float) -> float:
    if value > alpha:
        return value - alpha
    if value < -alpha:
        return value + alpha
    return 0.0


def lasso_fit(
    x_train: np.ndarray,
    y_train: np.ndarray,
    alpha: float,
    max_iter: int,
    tol: float,
) -> dict:
    mean, std = ridge.standardize_fit(x_train)
    x_scaled = ridge.standardize_transform(x_train, mean, std)
    y_mean = float(np.mean(y_train))
    y_centered = y_train - y_mean

    if alpha == 0:
        coef = np.linalg.lstsq(x_scaled, y_centered, rcond=None)[0]
        return {
            "coef": coef,
            "mean": mean,
            "std": std,
            "intercept": y_mean,
            "iterations": 1,
            "converged": True,
        }

    n_features = x_scaled.shape[1]
    coef = np.zeros(n_features, dtype=float)
    residual = y_centered.copy()
    col_norm = np.mean(x_scaled * x_scaled, axis=0)
    col_norm = np.where(col_norm == 0, 1.0, col_norm)

    converged = False
    for iteration in range(1, max_iter + 1):
        max_change = 0.0
        for j in range(n_features):
            residual += x_scaled[:, j] * coef[j]
            rho = np.mean(x_scaled[:, j] * residual)
            new_coef = soft_threshold(rho, alpha) / col_norm[j]
            residual -= x_scaled[:, j] * new_coef
            max_change = max(max_change, abs(new_coef - coef[j]))
            coef[j] = new_coef
        if max_change < tol:
            converged = True
            break

    return {
        "coef": coef,
        "mean": mean,
        "std": std,
        "intercept": y_mean,
        "iterations": iteration,
        "converged": converged,
    }


def lasso_predict(x_eval: np.ndarray, model: dict) -> np.ndarray:
    x_scaled = ridge.standardize_transform(x_eval, model["mean"], model["std"])
    return model["intercept"] + x_scaled @ model["coef"]


def coefficient_rows(model: dict, feature_cols: list[str]) -> list[dict]:
    rows = []
    for feature, coef_scaled, scale in zip(feature_cols, model["coef"], model["std"]):
        coef_original = float(coef_scaled / scale) if scale else 0.0
        rows.append(
            {
                "feature": feature,
                "coef_scaled": float(coef_scaled),
                "coef_original": coef_original,
                "abs_coef_scaled": float(abs(coef_scaled)),
                "selected": bool(abs(coef_scaled) > 1e-12),
            }
        )
    return sorted(rows, key=lambda row: row["abs_coef_scaled"], reverse=True)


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


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="23_all_data.csv")
    parser.add_argument("--output-dir", default="results_lasso")
    parser.add_argument("--lookback", type=int, default=192)
    parser.add_argument("--horizon", type=int, default=96)
    parser.add_argument("--train-ratio", type=float, default=0.7)
    parser.add_argument("--val-ratio", type=float, default=0.15)
    parser.add_argument("--alphas", default="0,0.000001,0.000003,0.00001,0.00003,0.0001,0.0003,0.001,0.003,0.01")
    parser.add_argument("--max-iter", type=int, default=2000)
    parser.add_argument("--tol", type=float, default=1e-7)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    protected_outputs = {
        f"{OUTPUT_PREFIX}_predictions.csv",
        f"{OUTPUT_PREFIX}_metadata.json",
        f"{OUTPUT_PREFIX}_coefficients.csv",
        f"{OUTPUT_PREFIX}_sequences.npz",
    }
    if output_dir.exists() and not args.overwrite:
        existing = protected_outputs.intersection({path.name for path in output_dir.iterdir() if path.is_file()})
        if existing:
            raise FileExistsError(
                f"{output_dir} already contains residual Lasso outputs: {sorted(existing)}. "
                "Use --overwrite intentionally or choose a new --output-dir."
            )
    output_dir.mkdir(parents=True, exist_ok=True)

    arrays, scalers, history_cols, future_cols, feature_groups, raw_cols, df, future_frame = build_arrays(args)
    np.savez_compressed(output_dir / f"{OUTPUT_PREFIX}_sequences.npz", **arrays)

    point_splits = ridge.pointwise_split(df, future_frame, future_cols, args.train_ratio, args.val_ratio)
    x_train, y_train_label, _, _ = ridge.split_xy(point_splits["train"], future_cols)
    x_val, _, y_val_true, y_val_naive = ridge.split_xy(point_splits["val"], future_cols)

    alphas = [float(v.strip()) for v in args.alphas.split(",") if v.strip()]
    validation_rows = []
    best = None
    for alpha in alphas:
        model = lasso_fit(x_train, y_train_label, alpha, args.max_iter, args.tol)
        val_residual = lasso_predict(x_val, model)
        val_pred = y_val_naive * (1.0 + val_residual)
        val_metrics = base.evaluate(y_val_true, val_pred)
        nonzero = int(np.sum(np.abs(model["coef"]) > 1e-12))
        row = {
            "alpha": alpha,
            "nonzero_features": nonzero,
            "iterations": int(model["iterations"]),
            "converged": bool(model["converged"]),
            **val_metrics,
        }
        validation_rows.append(row)
        if best is None or val_metrics["RMSE"] < best["metrics"]["RMSE"]:
            best = {"alpha": alpha, "model": model, "metrics": val_metrics, "nonzero": nonzero}

    x_point_test, _, y_point_test_true, y_point_test_naive = ridge.split_xy(point_splits["test"], future_cols)
    point_test_residual = lasso_predict(x_point_test, best["model"])
    point_test_pred = y_point_test_naive * (1.0 + point_test_residual)

    flat_times = pd.to_datetime(arrays["time_test"].reshape(-1))
    flat_steps = np.tile(np.arange(1, args.horizon + 1), arrays["time_test"].shape[0])
    flat_sample_ids = np.repeat(np.arange(arrays["time_test"].shape[0]), args.horizon)
    flat_true = arrays["target_test"].reshape(-1)
    flat_naive = arrays["naive_test"].reshape(-1)
    flat_label_true = ridge.relative_residual(flat_true, flat_naive)
    test_start = point_splits["test"].index.min()
    output_mask = flat_times >= test_start

    x_output = future_frame.loc[flat_times[output_mask], future_cols].to_numpy(dtype=float)
    output_residual = lasso_predict(x_output, best["model"])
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

    coef_rows = coefficient_rows(best["model"], future_cols)
    pd.DataFrame(coef_rows).to_csv(output_dir / f"{OUTPUT_PREFIX}_coefficients.csv", index=False, encoding="utf-8-sig")

    metadata = {
        "model": "Residual Lasso all-without-load-forecast",
        "input": args.input,
        "target_column": base.TARGET_COL,
        "feature_availability_rule": (
            "Weather and calendar are target-time available; grid forecast features are target-time "
            "available except direct load forecast; actual/cleared exogenous values are lag96 only."
        ),
        "feature_columns": [],
        "lasso_input_columns": future_cols,
        "sequence_history_feature_columns_not_used_by_lasso": history_cols,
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
        "selected_nonzero_features": best["nonzero"],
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
            "note": "Lasso coefficients and alpha are fit with non-overlapping chronological target-time rows.",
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
        "top_coefficients": coef_rows[:20],
    }
    with (output_dir / f"{OUTPUT_PREFIX}_metadata.json").open("w", encoding="utf-8") as f:
        json.dump(metadata, f, ensure_ascii=False, indent=2)
    pd.DataFrame.from_dict(metadata["target_split_summary"], orient="index").to_csv(
        output_dir / f"{OUTPUT_PREFIX}_split_target_summary.csv",
        encoding="utf-8-sig",
    )

    print("Residual Lasso is ready.")
    print(f"Output directory: {output_dir.resolve()}")
    print("selected_alpha:", best["alpha"])
    print("selected_nonzero_features:", best["nonzero"])
    print(metadata["test_metrics"])


if __name__ == "__main__":
    main()
