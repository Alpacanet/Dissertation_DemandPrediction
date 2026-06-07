# -*- coding: utf-8 -*-
"""
Direct GBDT-style nonlinear model for the all-without-load-forecast feature set.

This is the direct-load counterpart to train_gbdt.py. It uses the same
dependency-free gradient boosted decision stumps, but predicts y(t) directly
instead of the naive-96 relative residual.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

import train_direct_ridge as direct_ridge
import train_gbdt as residual_gbdt
import train_lstm as base
import train_lstm_features as feat
import train_ridge as residual_ridge


OUTPUT_PREFIX = "direct_gbdt"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="23_all_data.csv")
    parser.add_argument("--output-dir", default="results_direct_gbdt")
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

    arrays, scalers, history_cols, future_cols, feature_groups, raw_cols, df, future_frame = residual_ridge.build_arrays(args)
    np.savez_compressed(output_dir / f"{OUTPUT_PREFIX}_sequences.npz", **arrays)

    point_splits = residual_ridge.pointwise_split(df, future_frame, future_cols, args.train_ratio, args.val_ratio)
    x_train, y_train, _ = direct_ridge.split_xy(point_splits["train"], future_cols)
    x_val, y_val_true, _ = direct_ridge.split_xy(point_splits["val"], future_cols)

    model = residual_gbdt.fit_gbdt(
        x_train=x_train,
        y_train=y_train,
        x_val=x_val,
        y_val=y_val_true,
        learning_rate=args.learning_rate,
        n_estimators=args.estimators,
        n_bins=args.bins,
        min_leaf=args.min_leaf,
        patience=args.patience,
    )

    x_point_test, y_point_test_true, y_point_test_naive = direct_ridge.split_xy(point_splits["test"], future_cols)
    point_test_pred = residual_gbdt.predict_gbdt(model, x_point_test)

    flat_times = pd.to_datetime(arrays["time_test"].reshape(-1))
    flat_steps = np.tile(np.arange(1, args.horizon + 1), arrays["time_test"].shape[0])
    flat_sample_ids = np.repeat(np.arange(arrays["time_test"].shape[0]), args.horizon)
    flat_true = arrays["target_test"].reshape(-1)
    flat_naive = arrays["naive_test"].reshape(-1)
    test_start = point_splits["test"].index.min()
    output_mask = flat_times >= test_start

    x_output = future_frame.loc[flat_times[output_mask], future_cols].to_numpy(dtype=float)
    output_pred = residual_gbdt.predict_gbdt(model, x_output)

    pred_df = pd.DataFrame(
        {
            "sample_id": flat_sample_ids[output_mask],
            "forecast_step": flat_steps[output_mask],
            base.TIME_COL: flat_times[output_mask].astype(str),
            "y_true": flat_true[output_mask],
            "y_pred": output_pred,
            "y_pred_calibrated": output_pred,
            "y_label_true": flat_true[output_mask],
            "y_label_pred": output_pred,
            "y_naive_yesterday": flat_naive[output_mask],
            "error": output_pred - flat_true[output_mask],
            "calibrated_error": output_pred - flat_true[output_mask],
            "naive_error": flat_naive[output_mask] - flat_true[output_mask],
        }
    )
    pred_df.to_csv(output_dir / f"{OUTPUT_PREFIX}_predictions.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(model["history"]).to_csv(output_dir / f"{OUTPUT_PREFIX}_history.csv", index=False)
    usage_rows = residual_gbdt.feature_usage(model, future_cols)
    pd.DataFrame(usage_rows).to_csv(output_dir / f"{OUTPUT_PREFIX}_feature_usage.csv", index=False, encoding="utf-8-sig")

    metadata = {
        "model": "Direct GBDT all-without-load-forecast",
        "implementation_note": "Dependency-free gradient boosted decision stumps, not full XGBoost.",
        "input": args.input,
        "target_column": base.TARGET_COL,
        "modeling_target": "direct load value, not naive-96 residual",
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

    print("Direct GBDT is ready.")
    print(f"Output directory: {output_dir.resolve()}")
    print("best_iteration:", model["best_iteration"])
    print(metadata["test_metrics"])


if __name__ == "__main__":
    main()
