# -*- coding: utf-8 -*-
"""
Price-policy sensitivity test for the residual Ridge model.

The current residual Ridge treats both real-time and day-ahead forecast prices
as target-time forecast features, and uses cleared prices as lag-96 values.

This script compares that with a stricter price policy:

- day-ahead forecast price: target-time feature;
- day-ahead cleared price: target-time feature, assuming it is available from
  the day-ahead market process;
- real-time forecast price: lag-96 feature;
- real-time cleared price: lag-192 feature.

The rest of the all-without-load-forecast feature set is unchanged.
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


OUTPUT_PREFIX = "ridge_price"


def price_names() -> dict[str, str]:
    return {
        "rt_forecast": feat.chars(0x5B9E, 0x65F6, 0x9884, 0x6D4B, 0x7535, 0x4EF7),
        "da_forecast": feat.chars(0x65E5, 0x524D, 0x9884, 0x6D4B, 0x7535, 0x4EF7),
        "rt_clear": feat.chars(0x5B9E, 0x65F6, 0x51FA, 0x6E05, 0x7535, 0x4EF7),
        "da_clear": feat.chars(0x65E5, 0x524D, 0x51FA, 0x6E05, 0x7535, 0x4EF7),
    }


def remove_cols(cols: list[str], blocked: set[str]) -> list[str]:
    return [col for col in cols if col not in blocked]


def build_feature_frame(args: argparse.Namespace, policy: str):
    raw_df = base.read_and_clean(Path(args.input))
    raw_cols = list(raw_df.columns)
    df = base.add_lag_features(base.add_time_features(raw_df))
    df = feat.add_origin_load_features(df)
    future_frame, future_cols, feature_groups = feat.build_compliant_feature_frame(df, raw_cols)

    if policy == "current":
        return df, future_frame, future_cols, feature_groups, raw_cols

    if policy != "strict_realtime_lag":
        raise ValueError(f"Unsupported policy: {policy}")

    names = price_names()
    blocked = {
        names["rt_forecast"],
        f"yesterday_{names['rt_clear']}",
        f"yesterday_{names['da_clear']}",
    }
    future_cols = remove_cols(future_cols, blocked)
    future_frame = future_frame.drop(columns=[col for col in blocked if col in future_frame.columns])
    feature_groups = {
        group: remove_cols(cols, blocked)
        for group, cols in feature_groups.items()
    }

    added = []
    if names["da_clear"] in df.columns:
        future_frame[names["da_clear"]] = df[names["da_clear"]]
        added.append(names["da_clear"])
    if names["rt_forecast"] in df.columns:
        col = f"lag96_{names['rt_forecast']}"
        future_frame[col] = df[names["rt_forecast"]].shift(96)
        added.append(col)
    if names["rt_clear"] in df.columns:
        col = f"lag192_{names['rt_clear']}"
        future_frame[col] = df[names["rt_clear"]].shift(192)
        added.append(col)

    for col in added:
        if col not in future_cols:
            future_cols.append(col)
    feature_groups["price_policy"] = added
    return df, future_frame, future_cols, feature_groups, raw_cols


def split_xy(frame: pd.DataFrame, future_cols: list[str]):
    x = frame[future_cols].to_numpy(dtype=float)
    target = frame[base.TARGET_COL].to_numpy(dtype=float)
    naive = frame["load_lag_96"].to_numpy(dtype=float)
    label = ridge.relative_residual(target, naive)
    return x, label, target, naive


def run_policy(args: argparse.Namespace, policy: str) -> tuple[dict, pd.DataFrame]:
    df, future_frame, future_cols, feature_groups, raw_cols = build_feature_frame(args, policy)
    point_splits = ridge.pointwise_split(df, future_frame, future_cols, args.train_ratio, args.val_ratio)
    x_train, y_train, _, _ = split_xy(point_splits["train"], future_cols)
    x_val, _, y_val, naive_val = split_xy(point_splits["val"], future_cols)
    x_test, y_test_label, y_test, naive_test = split_xy(point_splits["test"], future_cols)

    alphas = [float(v.strip()) for v in args.alphas.split(",") if v.strip()]
    validation_rows = []
    best = None
    for alpha in alphas:
        coef, mean, std = ridge.ridge_fit(x_train, y_train, alpha)
        val_resid = ridge.ridge_predict(x_val, coef, mean, std)
        val_pred = naive_val * (1.0 + val_resid)
        metrics = base.evaluate(y_val, val_pred)
        validation_rows.append({"alpha": alpha, **metrics})
        if best is None or metrics["RMSE"] < best["metrics"]["RMSE"]:
            best = {"alpha": alpha, "coef": coef, "mean": mean, "std": std, "metrics": metrics}

    test_resid = ridge.ridge_predict(x_test, best["coef"], best["mean"], best["std"])
    test_pred = naive_test * (1.0 + test_resid)
    test_metrics = base.evaluate(y_test, test_pred)

    pred_df = pd.DataFrame(
        {
            base.TIME_COL: point_splits["test"].index.astype(str),
            "forecast_step": 1,
            "y_true": y_test,
            "y_pred": test_pred,
            "y_pred_calibrated": test_pred,
            "y_label_true": y_test_label,
            "y_label_pred": test_resid,
            "y_naive_yesterday": naive_test,
            "error": test_pred - y_test,
            "calibrated_error": test_pred - y_test,
            "naive_error": naive_test - y_test,
        }
    )
    pred_df.insert(0, "sample_id", np.arange(len(pred_df)))

    metadata = {
        "policy": policy,
        "selected_alpha": best["alpha"],
        "test_metrics": test_metrics,
        "naive_yesterday_metrics": base.evaluate(y_test, naive_test),
        "validation_by_alpha": validation_rows,
        "ridge_input_columns": future_cols,
        "future_feature_groups": feature_groups,
        "price_columns": price_names(),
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
    }
    return metadata, pred_df


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="23_all_data.csv")
    parser.add_argument("--output-dir", default="results_ridge_price")
    parser.add_argument("--train-ratio", type=float, default=0.7)
    parser.add_argument("--val-ratio", type=float, default=0.15)
    parser.add_argument("--alphas", default="0,0.1,1,10,100,1000,10000")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    if output_dir.exists() and not args.overwrite:
        protected = {f"{OUTPUT_PREFIX}_summary.csv", f"{OUTPUT_PREFIX}_metadata.json"}
        existing = protected.intersection({path.name for path in output_dir.iterdir() if path.is_file()})
        if existing:
            raise FileExistsError(f"{output_dir} contains {sorted(existing)}. Use --overwrite.")
    output_dir.mkdir(parents=True, exist_ok=True)

    policies = ["current", "strict_realtime_lag"]
    all_metadata = {}
    rows = []
    for policy in policies:
        metadata, pred_df = run_policy(args, policy)
        all_metadata[policy] = metadata
        pred_df.to_csv(output_dir / f"{OUTPUT_PREFIX}_{policy}_predictions.csv", index=False, encoding="utf-8-sig")
        row = {"policy": policy, "selected_alpha": metadata["selected_alpha"]}
        row.update(metadata["test_metrics"])
        rows.append(row)

    summary = pd.DataFrame(rows).sort_values("RMSE").reset_index(drop=True)
    summary.to_csv(output_dir / f"{OUTPUT_PREFIX}_summary.csv", index=False, encoding="utf-8-sig")
    with (output_dir / f"{OUTPUT_PREFIX}_metadata.json").open("w", encoding="utf-8") as f:
        json.dump(all_metadata, f, ensure_ascii=False, indent=2)

    print(summary.to_string(index=False))
    print(f"Output directory: {output_dir.resolve()}")


if __name__ == "__main__":
    main()
