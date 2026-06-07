# -*- coding: utf-8 -*-
"""
Direct LSTM wrapper using the same inputs and architecture as train_lstm.py.

The existing train_lstm.py already supports target_mode="direct". This wrapper
keeps the experimental setup easy to reproduce by fixing the target to direct
load forecasting while preserving all other defaults from the residual LSTM.

Example:
    python train_direct_lstm.py --overwrite
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

import train_lstm


def rename_outputs(output_dir: Path) -> None:
    aliases = {
        "residual_lstm_predictions.csv": "direct_lstm_predictions.csv",
        "residual_lstm_metadata.json": "direct_lstm_metadata.json",
        "residual_lstm_history.csv": "direct_lstm_history.csv",
        "residual_lstm_sequences.npz": "direct_lstm_sequences.npz",
        "residual_split_target_summary.csv": "direct_split_target_summary.csv",
        "residual_lstm_model.keras": "direct_lstm_model.keras",
    }
    for source_name, alias_name in aliases.items():
        source = output_dir / source_name
        if source.exists():
            target = output_dir / alias_name
            if target.exists():
                target.unlink()
            shutil.move(str(source), str(target))
    metadata_path = output_dir / "direct_lstm_metadata.json"
    if metadata_path.exists():
        with metadata_path.open("r", encoding="utf-8") as f:
            metadata = json.load(f)
        metadata["model"] = "Direct LSTM with target-load lag96 future input"
        metadata["output_prefix"] = "direct_lstm"
        with metadata_path.open("w", encoding="utf-8") as f:
            json.dump(metadata, f, ensure_ascii=False, indent=2)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train a direct-load LSTM with the same input setup as the residual baseline LSTM.",
        add_help=True,
    )
    parser.add_argument("--output-dir", default="results_direct_lstm_with_load")
    parser.add_argument("--overwrite", action="store_true")
    known, passthrough = parser.parse_known_args()
    if "--future-feature-set" not in passthrough:
        passthrough = ["--future-feature-set", "yesterday_actual_with_load", *passthrough]

    train_args = [
        "train_lstm.py",
        "--output-dir",
        known.output_dir,
        *passthrough,
        "--target-mode",
        "direct",
    ]
    if known.overwrite:
        train_args.append("--overwrite")

    original_argv = sys.argv
    try:
        sys.argv = train_args
        train_lstm.main()
    finally:
        sys.argv = original_argv

    rename_outputs(Path(known.output_dir))


if __name__ == "__main__":
    main()
