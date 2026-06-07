# -*- coding: utf-8 -*-
"""
Residual GBDT-style nonlinear model for the all-without-load-forecast feature set.

This is a lightweight dependency-free gradient boosted decision-stump model.
It is not a full XGBoost implementation, but it provides a nonlinear
residual-correction baseline using the same strict point-wise target-time rows
and compliant input columns as train_ridge.py and train_lasso.py.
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


OUTPUT_PREFIX = "residual_gbdt"


def make_bin_edges(x_train: np.ndarray, n_bins: int) -> list[np.ndarray]:
    edges = []
    quantiles = np.linspace(0, 1, n_bins + 1)[1:-1]
    for j in range(x_train.shape[1]):
        col = x_train[:, j]
        edge = np.quantile(col[np.isfinite(col)], quantiles)
        edge = np.unique(edge)
        edges.append(edge)
    return edges


def transform_bins(x: np.ndarray, edges: list[np.ndarray]) -> list[np.ndarray]:
    return [np.searchsorted(edge, x[:, j], side="right").astype(np.int16) for j, edge in enumerate(edges)]


def best_stump(residual: np.ndarray, binned_train: list[np.ndarray], min_leaf: int) -> dict:
    best = None
    total_sum = float(np.sum(residual))
    total_count = len(residual)
    for feature_idx, bins in enumerate(binned_train):
        n_bins = int(bins.max()) + 1 if len(bins) else 0
        if n_bins <= 1:
            continue
        counts = np.bincount(bins, minlength=n_bins).astype(float)
        sums = np.bincount(bins, weights=residual, minlength=n_bins).astype(float)
        left_counts = np.cumsum(counts)[:-1]
        left_sums = np.cumsum(sums)[:-1]
        right_counts = total_count - left_counts
        right_sums = total_sum - left_sums
        valid = (left_counts >= min_leaf) & (right_counts >= min_leaf)
        if not np.any(valid):
            continue
        gain = np.full(n_bins - 1, -np.inf, dtype=float)
        gain[valid] = (left_sums[valid] ** 2) / left_counts[valid] + (right_sums[valid] ** 2) / right_counts[valid]
        split_bin = int(np.argmax(gain))
        if best is None or gain[split_bin] > best["gain"]:
            best = {
                "feature_idx": feature_idx,
                "split_bin": split_bin,
                "left_value": float(left_sums[split_bin] / left_counts[split_bin]),
                "right_value": float(right_sums[split_bin] / right_counts[split_bin]),
                "gain": float(gain[split_bin]),
                "left_count": int(left_counts[split_bin]),
                "right_count": int(right_counts[split_bin]),
            }
    if best is None:
        raise RuntimeError("No valid stump found. Try reducing --min-leaf.")
    return best


def predict_stump(stump: dict, binned: list[np.ndarray]) -> np.ndarray:
    bins = binned[stump["feature_idx"]]
    return np.where(bins <= stump["split_bin"], stump["left_value"], stump["right_value"])


def fit_gbdt(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_val: np.ndarray,
    y_val: np.ndarray,
    learning_rate: float,
    n_estimators: int,
    n_bins: int,
    min_leaf: int,
    patience: int,
) -> dict:
    edges = make_bin_edges(x_train, n_bins)
    train_bins = transform_bins(x_train, edges)
    val_bins = transform_bins(x_val, edges)

    base_value = float(np.mean(y_train))
    train_pred = np.full(len(y_train), base_value, dtype=float)
    val_pred = np.full(len(y_val), base_value, dtype=float)

    stumps = []
    best_val_rmse = np.inf
    best_iter = -1
    best_stumps = []
    no_improve = 0
    history = []

    for iteration in range(1, n_estimators + 1):
        residual = y_train - train_pred
        stump = best_stump(residual, train_bins, min_leaf)
        train_pred += learning_rate * predict_stump(stump, train_bins)
        val_pred += learning_rate * predict_stump(stump, val_bins)
        stumps.append(stump)
        train_rmse = float(np.sqrt(np.mean((y_train - train_pred) ** 2)))
        val_rmse = float(np.sqrt(np.mean((y_val - val_pred) ** 2)))
        history.append(
            {
                "iteration": iteration,
                "train_label_rmse": train_rmse,
                "val_label_rmse": val_rmse,
                "feature_idx": stump["feature_idx"],
                "split_bin": stump["split_bin"],
                "left_value": stump["left_value"],
                "right_value": stump["right_value"],
            }
        )
        if val_rmse < best_val_rmse - 1e-12:
            best_val_rmse = val_rmse
            best_iter = iteration
            best_stumps = list(stumps)
            no_improve = 0
        else:
            no_improve += 1
            if patience > 0 and no_improve >= patience:
                break

    return {
        "base_value": base_value,
        "edges": edges,
        "stumps": best_stumps,
        "best_iteration": best_iter,
        "best_val_label_rmse": best_val_rmse,
        "history": history,
        "learning_rate": learning_rate,
    }


def predict_gbdt(model: dict, x: np.ndarray) -> np.ndarray:
    binned = transform_bins(x, model["edges"])
    pred = np.full(len(x), model["base_value"], dtype=float)
    for stump in model["stumps"]:
        pred += model["learning_rate"] * predict_stump(stump, binned)
    return pred


def feature_usage(model: dict, feature_cols: list[str]) -> list[dict]:
    counts: dict[int, int] = {}
    total_abs = {}
    for stump in model["stumps"]:
        idx = int(stump["feature_idx"])
        counts[idx] = counts.get(idx, 0) + 1
        total_abs[idx] = total_abs.get(idx, 0.0) + abs(stump["left_value"]) + abs(stump["right_value"])
    rows = [
        {
            "feature": feature_cols[idx],
            "split_count": count,
            "total_abs_leaf_value": float(total_abs[idx]),
        }
        for idx, count in counts.items()
    ]
    return sorted(rows, key=lambda row: (row["split_count"], row["total_abs_leaf_value"]), reverse=True)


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
    parser.add_argument("--output-dir", default="results_gbdt")
    parser.add_argument("--lookback", type=int, default=192)
    parser.add_argument("--horizon", type=int, default=96)
    parser.add_argument("--train-ratio", type=float, default=0.7)
    parser.add_argument("--val-ratio", type=float, default=0.15)
    parser.add_argument("--learning-rate", type=float, default=0.05)
    parser.add_argument("--estimators", type=int, default=500)
    parser.add_argument("--bins", type=int, default=32)
    parser.add_argument("--min-leaf", type=int, default=100)
    parser.add_argument("--patience", type=int, default=50)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    protected_outputs = {
        f"{OUTPUT_PREFIX}_predictions.csv",
        f"{OUTPUT_PREFIX}_metadata.json",
        f"{OUTPUT_PREFIX}_feature_usage.csv",
        f"{OUTPUT_PREFIX}_history.csv",
        f"{OUTPUT_PREFIX}_sequences.npz",
    }
    if output_dir.exists() and not args.overwrite:
        existing = protected_outputs.intersection({path.name for path in output_dir.iterdir() if path.is_file()})
        if existing:
            raise FileExistsError(f"{output_dir} contains {sorted(existing)}. Use --overwrite.")
    output_dir.mkdir(parents=True, exist_ok=True)

    arrays, scalers, history_cols, future_cols, feature_groups, raw_cols, df, future_frame = build_arrays(args)
    np.savez_compressed(output_dir / f"{OUTPUT_PREFIX}_sequences.npz", **arrays)

    point_splits = ridge.pointwise_split(df, future_frame, future_cols, args.train_ratio, args.val_ratio)
    x_train, y_train_label, _, _ = ridge.split_xy(point_splits["train"], future_cols)
    x_val, _, y_val_true, y_val_naive = ridge.split_xy(point_splits["val"], future_cols)
    y_val_label = ridge.relative_residual(y_val_true, y_val_naive)

    model = fit_gbdt(
        x_train=x_train,
        y_train=y_train_label,
        x_val=x_val,
        y_val=y_val_label,
        learning_rate=args.learning_rate,
        n_estimators=args.estimators,
        n_bins=args.bins,
        min_leaf=args.min_leaf,
        patience=args.patience,
    )

    x_point_test, _, y_point_test_true, y_point_test_naive = ridge.split_xy(point_splits["test"], future_cols)
    point_test_residual = predict_gbdt(model, x_point_test)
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
    output_residual = predict_gbdt(model, x_output)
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
    pd.DataFrame(model["history"]).to_csv(output_dir / f"{OUTPUT_PREFIX}_history.csv", index=False)
    usage_rows = feature_usage(model, future_cols)
    pd.DataFrame(usage_rows).to_csv(output_dir / f"{OUTPUT_PREFIX}_feature_usage.csv", index=False, encoding="utf-8-sig")

    metadata = {
        "model": "Residual GBDT all-without-load-forecast",
        "implementation_note": "Dependency-free gradient boosted decision stumps, not full XGBoost.",
        "input": args.input,
        "target_column": base.TARGET_COL,
        "feature_columns": [],
        "gbdt_input_columns": future_cols,
        "sequence_history_feature_columns_not_used_by_gbdt": history_cols,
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
        "learning_rate": args.learning_rate,
        "estimators": args.estimators,
        "best_iteration": model["best_iteration"],
        "bins": args.bins,
        "min_leaf": args.min_leaf,
        "patience": args.patience,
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
        "top_feature_usage": usage_rows[:20],
    }
    with (output_dir / f"{OUTPUT_PREFIX}_metadata.json").open("w", encoding="utf-8") as f:
        json.dump(metadata, f, ensure_ascii=False, indent=2)
    pd.DataFrame.from_dict(metadata["target_split_summary"], orient="index").to_csv(
        output_dir / f"{OUTPUT_PREFIX}_split_target_summary.csv",
        encoding="utf-8-sig",
    )

    print("Residual GBDT is ready.")
    print(f"Output directory: {output_dir.resolve()}")
    print("best_iteration:", model["best_iteration"])
    print(metadata["test_metrics"])


if __name__ == "__main__":
    main()
