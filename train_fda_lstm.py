# -*- coding: utf-8 -*-
"""
FDA-output residual reconstruction model.

This experiment keeps the current best LSTM input information set, but changes
the output target:

  baseline LSTM:
      LSTM -> 96 relative-residual points

  this model:
      LSTM -> K FPCA scores -> reconstruct 96 relative-residual points

The final load forecast is still restored with the yesterday-same-time naive
baseline:

      y_hat = y_naive_yesterday * (1 + reconstructed_relative_residual)
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

import train_lstm_baseline as base


def load_json_if_exists(path: Path) -> dict | None:
    if not path.exists():
        return None
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def align_to_reference_lstm_inputs(
    df: pd.DataFrame,
    feature_cols: list[str],
    future_feature_frame: pd.DataFrame | None,
    future_feature_cols: list[str],
    reference_metadata: dict | None,
) -> tuple[list[str], pd.DataFrame | None, list[str], dict]:
    if not reference_metadata:
        return feature_cols, future_feature_frame, future_feature_cols, {"enabled": False}

    info = {"enabled": True, "reference_model": reference_metadata.get("model")}

    ref_feature_cols = reference_metadata.get("feature_columns") or []
    usable_ref_feature_cols = [col for col in ref_feature_cols if col in df.columns]
    if usable_ref_feature_cols:
        feature_cols = usable_ref_feature_cols

    ref_future_cols = reference_metadata.get("future_feature_columns") or []
    if ref_future_cols:
        if future_feature_frame is None:
            future_feature_frame = pd.DataFrame(index=df.index)
        else:
            future_feature_frame = future_feature_frame.copy()
        for col in ref_future_cols:
            if col not in future_feature_frame.columns and col in df.columns:
                future_feature_frame[col] = df[col]
        usable_ref_future_cols = [col for col in ref_future_cols if col in future_feature_frame.columns]
        if usable_ref_future_cols:
            future_feature_cols = usable_ref_future_cols

    info["reference_feature_count"] = len(ref_feature_cols)
    info["used_reference_feature_count"] = len(feature_cols)
    info["reference_future_feature_count"] = len(ref_future_cols)
    info["used_reference_future_feature_count"] = len(future_feature_cols)
    info["missing_reference_features"] = [col for col in ref_feature_cols if col not in feature_cols]
    info["missing_reference_future_features"] = [col for col in ref_future_cols if col not in future_feature_cols]
    return feature_cols, future_feature_frame, future_feature_cols, info


def fit_fpca(curves: np.ndarray, n_components: int) -> dict:
    curves = np.asarray(curves, dtype=float)
    mean_curve = curves.mean(axis=0)
    centered = curves - mean_curve
    _, singular_values, vt = np.linalg.svd(centered, full_matrices=False)
    components = vt[:n_components]
    scores = centered @ components.T
    eigenvalues = (singular_values**2) / max(len(curves) - 1, 1)
    explained = eigenvalues / np.maximum(eigenvalues.sum(), 1e-12)
    return {
        "mean_curve": mean_curve,
        "components": components,
        "scores": scores[:, :n_components],
        "explained_variance_ratio": explained[:n_components],
    }


def transform_fpca(curves: np.ndarray, mean_curve: np.ndarray, components: np.ndarray) -> np.ndarray:
    return (np.asarray(curves, dtype=float) - mean_curve) @ components.T


def reconstruct_fpca(scores: np.ndarray, mean_curve: np.ndarray, components: np.ndarray) -> np.ndarray:
    return np.asarray(scores, dtype=float) @ components + mean_curve


def prepare_output_fpca_targets(
    arrays: dict[str, np.ndarray],
    scalers: dict,
    n_components: int,
) -> tuple[dict[str, np.ndarray], dict]:
    out = dict(arrays)

    label_train = base.inverse_minmax(arrays["y_train"], scalers["y_min"], scalers["y_scale"])
    label_val = base.inverse_minmax(arrays["y_val"], scalers["y_min"], scalers["y_scale"])
    label_test = base.inverse_minmax(arrays["y_test"], scalers["y_min"], scalers["y_scale"])

    fpca = fit_fpca(label_train, n_components=n_components)
    train_scores = fpca["scores"]
    val_scores = transform_fpca(label_val, fpca["mean_curve"], fpca["components"])
    test_scores = transform_fpca(label_test, fpca["mean_curve"], fpca["components"])

    score_min, score_scale = base.minmax_fit(train_scores)
    out["score_train"] = base.minmax_transform(train_scores, score_min, score_scale).astype(np.float32)
    out["score_val"] = base.minmax_transform(val_scores, score_min, score_scale).astype(np.float32)
    out["score_test"] = base.minmax_transform(test_scores, score_min, score_scale).astype(np.float32)
    out["label_curve_train"] = label_train.astype(np.float32)
    out["label_curve_val"] = label_val.astype(np.float32)
    out["label_curve_test"] = label_test.astype(np.float32)

    train_reconstruction = reconstruct_fpca(train_scores, fpca["mean_curve"], fpca["components"])
    val_reconstruction = reconstruct_fpca(val_scores, fpca["mean_curve"], fpca["components"])
    test_reconstruction = reconstruct_fpca(test_scores, fpca["mean_curve"], fpca["components"])

    metadata = {
        "method": "FPCA via SVD on 96-step relative-residual output curves",
        "n_components": int(n_components),
        "explained_variance_ratio": fpca["explained_variance_ratio"].astype(float).tolist(),
        "cumulative_explained_variance_ratio": float(np.sum(fpca["explained_variance_ratio"])),
        "mean_curve": fpca["mean_curve"].astype(float).tolist(),
        "components": fpca["components"].astype(float).tolist(),
        "score_min": score_min.astype(float).tolist(),
        "score_scale": score_scale.astype(float).tolist(),
        "label_reconstruction_metrics": {
            "train": base.evaluate(label_train, train_reconstruction),
            "val": base.evaluate(label_val, val_reconstruction),
            "test": base.evaluate(label_test, test_reconstruction),
        },
    }
    return out, metadata


def inverse_scores(score_scaled: np.ndarray, metadata: dict) -> np.ndarray:
    score_min = np.asarray(metadata["score_min"], dtype=float)
    score_scale = np.asarray(metadata["score_scale"], dtype=float)
    return np.asarray(score_scaled, dtype=float) * score_scale + score_min


def reconstruct_labels_from_scaled_scores(score_scaled: np.ndarray, metadata: dict) -> np.ndarray:
    scores = inverse_scores(score_scaled, metadata)
    mean_curve = np.asarray(metadata["mean_curve"], dtype=float)
    components = np.asarray(metadata["components"], dtype=float)
    return reconstruct_fpca(scores, mean_curve, components)


def train_score_lstm(arrays: dict[str, np.ndarray], args: argparse.Namespace):
    try:
        import tensorflow as tf
        from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
        from tensorflow.keras.layers import GRU, LSTM, Concatenate, Dense, Dropout, Flatten, Input
        from tensorflow.keras.models import Model, Sequential
        from tensorflow.keras.optimizers import Adam
    except ImportError as exc:
        raise RuntimeError(
            "TensorFlow is required to train the FDA-output model. "
            "Use the same Python environment that trained the previous LSTM models."
        ) from exc

    tf.random.set_seed(args.seed)

    rnn_layer = LSTM if args.rnn_type == "lstm" else GRU
    has_future = "X_future_train" in arrays
    output_dim = arrays["score_train"].shape[1]
    layers = []
    for layer_idx in range(args.num_rnn_layers):
        is_first = layer_idx == 0
        is_last = layer_idx == args.num_rnn_layers - 1
        units = args.hidden_size if is_first else max(8, args.hidden_size // 2)
        kwargs = {"return_sequences": not is_last}
        if is_first:
            kwargs["input_shape"] = arrays["X_train"].shape[1:]
        layers.append(rnn_layer(units, **kwargs))
        if args.dropout > 0:
            layers.append(Dropout(args.dropout))

    if has_future:
        history_input = Input(shape=arrays["X_train"].shape[1:], name="history_input")
        future_input = Input(shape=arrays["X_future_train"].shape[1:], name="future_input")
        x = history_input
        for layer in layers:
            x = layer(x)
        future_x = Flatten(name="future_flatten")(future_input)
        future_x = Dense(args.dense_size, activation="relu", name="future_dense")(future_x)
        merged = Concatenate(name="merge_history_future")([x, future_x])
        merged = Dense(args.dense_size, activation="relu")(merged)
        if args.dropout > 0:
            merged = Dropout(args.dropout)(merged)
        output = Dense(output_dim, name="fda_scores")(merged)
        model = Model(inputs=[history_input, future_input], outputs=output)
    else:
        layers.extend([Dense(args.dense_size, activation="relu"), Dense(output_dim, name="fda_scores")])
        model = Sequential(layers)

    loss = tf.keras.losses.Huber() if args.loss == "huber" else "mse"
    model.compile(optimizer=Adam(learning_rate=args.learning_rate), loss=loss, metrics=["mae"])

    callbacks = [
        EarlyStopping(
            monitor="val_loss",
            patience=args.patience,
            min_delta=args.early_min_delta,
            restore_best_weights=True,
        ),
        ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=max(2, args.patience // 2)),
    ]
    train_inputs = base.model_inputs(arrays, "train")
    val_inputs = base.model_inputs(arrays, "val")
    history = model.fit(
        train_inputs,
        arrays["score_train"],
        validation_data=(val_inputs, arrays["score_val"]),
        epochs=args.epochs,
        batch_size=args.batch_size,
        callbacks=callbacks,
        verbose=2,
        shuffle=False,
    )
    return model, history


def build_aligned_baseline_sequences(args: argparse.Namespace) -> tuple[dict[str, np.ndarray], dict, dict]:
    df = base.add_lag_features(base.add_time_features(base.read_and_clean(Path(args.input))))
    df = df.dropna(axis=0, how="any")

    feature_cols = base.select_feature_columns(df, args.feature_set)
    future_feature_cols = base.select_future_feature_columns(df, args.future_feature_set)
    future_feature_frame = base.build_future_feature_frame(df, args.future_feature_set)
    if future_feature_frame is not None:
        new_future_cols = [col for col in future_feature_frame.columns if col not in df.columns]
        if new_future_cols:
            df = pd.concat([df, future_feature_frame[new_future_cols]], axis=1)
        df = df.dropna(axis=0, how="any")
        future_feature_frame = df[future_feature_cols]

    reference_metadata = None
    reference_alignment = {"enabled": False}
    if not args.no_reference_input_alignment:
        reference_metadata = load_json_if_exists(Path(args.reference_lstm_metadata))
        feature_cols, future_feature_frame, future_feature_cols, reference_alignment = align_to_reference_lstm_inputs(
            df=df,
            feature_cols=feature_cols,
            future_feature_frame=future_feature_frame,
            future_feature_cols=future_feature_cols,
            reference_metadata=reference_metadata,
        )

    arrays, scalers = base.build_sequences(
        df=df,
        feature_cols=feature_cols,
        future_feature_cols=future_feature_cols,
        future_feature_frame=future_feature_frame,
        lookback=args.lookback,
        horizon=args.horizon,
        train_ratio=args.train_ratio,
        val_ratio=args.val_ratio,
        target_mode=args.target_mode,
    )
    config = {
        "feature_columns": feature_cols,
        "future_feature_columns": future_feature_cols,
        "reference_input_alignment": reference_alignment,
    }
    return arrays, scalers, config


def save_predictions(
    output_dir: Path,
    arrays: dict[str, np.ndarray],
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_pred_calibrated: np.ndarray,
    y_label_true: np.ndarray,
    y_label_pred: np.ndarray,
) -> None:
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
    pred_df.to_csv(output_dir / "fda_output_lstm_predictions.csv", index=False, encoding="utf-8-sig")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="23_all_data.csv")
    parser.add_argument("--output-dir", default="results_fda_lstm")
    parser.add_argument("--lookback", type=int, default=192)
    parser.add_argument("--horizon", type=int, default=96)
    parser.add_argument("--train-ratio", type=float, default=0.7)
    parser.add_argument("--val-ratio", type=float, default=0.15)
    parser.add_argument("--output-fda-components", type=int, default=8)
    parser.add_argument("--reference-lstm-metadata", default="results_lstm_baseline/baseline_lstm_metadata.json")
    parser.add_argument("--no-reference-input-alignment", action="store_true")
    parser.add_argument("--rnn-type", choices=["lstm", "gru"], default="lstm")
    parser.add_argument("--num-rnn-layers", type=int, choices=[1, 2], default=1)
    parser.add_argument("--hidden-size", type=int, default=64)
    parser.add_argument("--dense-size", type=int, default=32)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--early-min-delta", type=float, default=1e-5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--feature-set",
        choices=["lag_time", "lag_time_forecast", "available", "all"],
        default="lag_time",
    )
    parser.add_argument(
        "--future-feature-set",
        choices=[
            "none",
            "calendar",
            "forecast",
            "yesterday_actual",
            "yesterday_actual_no_price",
            "yesterday_actual_no_low_importance",
            "weather_power_lag",
            "selected_weather_power_lag",
        ],
        default="yesterday_actual",
    )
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
        "fda_output_lstm_model.keras",
        "fda_output_lstm_predictions.csv",
        "fda_output_lstm_history.csv",
        "fda_output_lstm_metadata.json",
    }
    if output_dir.exists() and not args.overwrite:
        existing = protected_outputs.intersection({p.name for p in output_dir.iterdir() if p.is_file()})
        if existing:
            raise FileExistsError(
                f"{output_dir} already contains FDA-output outputs: {sorted(existing)}. "
                "Use a new --output-dir or pass --overwrite intentionally."
            )
    output_dir.mkdir(parents=True, exist_ok=True)

    arrays, scalers, input_config = build_aligned_baseline_sequences(args)
    arrays, output_fda_metadata = prepare_output_fpca_targets(
        arrays=arrays,
        scalers=scalers,
        n_components=args.output_fda_components,
    )
    np.savez_compressed(output_dir / "fda_output_lstm_sequences.npz", **arrays)

    metadata = {
        "model": "FDA-output residual reconstruction LSTM",
        "input": args.input,
        "target_column": base.TARGET_COL,
        "feature_columns": input_config["feature_columns"],
        "future_feature_columns": input_config["future_feature_columns"],
        "reference_input_alignment": input_config["reference_input_alignment"],
        "output_fda": output_fda_metadata,
        "output_target": (
            "LSTM predicts scaled FPCA scores of the 96-step target curve. "
            "The target curve is the same relative_residual_yesterday label used by the best baseline."
        ),
        "model_architecture": {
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
        "feature_set": args.feature_set,
        "future_feature_set": args.future_feature_set,
        "target_mode": args.target_mode,
        "calibration": args.calibration,
        "loss": args.loss,
        "train_ratio": args.train_ratio,
        "val_ratio": args.val_ratio,
        "sequence_shapes": {k: list(v.shape) for k, v in arrays.items() if k.startswith(("X_", "y_", "score_"))},
        "scalers": scalers,
        "naive_yesterday_metrics": base.evaluate(arrays["target_test"], arrays["naive_test"]),
        "naive_yesterday_per_horizon_metrics": base.per_horizon_metrics(arrays["target_test"], arrays["naive_test"]),
        "naive_yesterday_prediction_diagnostics": base.prediction_diagnostics(
            arrays["target_test"],
            arrays["naive_test"],
        ),
        "target_split_summary": base.split_target_summary(arrays, scalers),
        "note": (
            "Unlike the previous FDA-feature model, FDA is used on the output residual curve. "
            "The non-FDA input columns are aligned to the preserved best LSTM by default."
        ),
    }

    if not args.save_sequences_only:
        model, history = train_score_lstm(arrays, args)
        model.save(output_dir / "fda_output_lstm_model.keras")

        score_val_pred_scaled = model.predict(base.model_inputs(arrays, "val"), verbose=0)
        y_val_label_pred = reconstruct_labels_from_scaled_scores(score_val_pred_scaled, output_fda_metadata)
        y_val_label_true = arrays["label_curve_val"]
        y_val_pred = base.restore_target_from_label(y_val_label_pred, arrays["naive_val"], args.target_mode)
        y_val_true = base.restore_target_from_label(y_val_label_true, arrays["naive_val"], args.target_mode)

        score_test_pred_scaled = model.predict(base.model_inputs(arrays, "test"), verbose=0)
        y_label_pred = reconstruct_labels_from_scaled_scores(score_test_pred_scaled, output_fda_metadata)
        y_label_true = arrays["label_curve_test"]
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
        metadata["best_val_loss"] = float(np.min(history.history["val_loss"]))
        metadata["epochs_ran"] = int(len(history.history["loss"]))
        pd.DataFrame(history.history).to_csv(output_dir / "fda_output_lstm_history.csv", index=False)

        save_predictions(
            output_dir=output_dir,
            arrays=arrays,
            y_true=y_true,
            y_pred=y_pred,
            y_pred_calibrated=y_pred_calibrated,
            y_label_true=y_label_true,
            y_label_pred=y_label_pred,
        )

    pd.DataFrame.from_dict(metadata["target_split_summary"], orient="index").to_csv(
        output_dir / "fda_output_split_target_summary.csv",
        encoding="utf-8-sig",
    )
    with (output_dir / "fda_output_lstm_metadata.json").open("w", encoding="utf-8") as f:
        json.dump(metadata, f, ensure_ascii=False, indent=2)

    print("FDA-output residual LSTM is ready.")
    print(f"Output directory: {output_dir.resolve()}")
    print(metadata["sequence_shapes"])
    print("Output FDA cumulative explained variance:", metadata["output_fda"]["cumulative_explained_variance_ratio"])
    if "test_metrics" in metadata:
        print(metadata["test_metrics"])


if __name__ == "__main__":
    main()
