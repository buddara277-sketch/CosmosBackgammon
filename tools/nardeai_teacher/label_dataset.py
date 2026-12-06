#!/usr/bin/env python3
"""Relabel a Cosmos CSV dataset with a local NardeAI raw MLP checkpoint.

The checkpoint is read from a separate NardeAI checkout and is never copied into
this repository. Input features must already use NardeAI's canonical 194-float
raw encoding (Cosmos encodeNardeAiCompatible).

Example:
  python tools/nardeai_teacher/label_dataset.py \
    --nardeai-root ../NardeAI \
    --checkpoint ../NardeAI/checkpoints/best.pt \
    --input cosmos_positions.csv \
    --output cosmos_nardeai_teacher.csv

Requires the NardeAI optional RL dependencies (numpy, torch).
"""

from __future__ import annotations

import argparse
import csv
import math
import os
import sys
from pathlib import Path

import numpy as np


FEATURE_COUNT = 194


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--nardeai-root", required=True, type=Path,
                        help="Path to a local NardeAI repository checkout")
    parser.add_argument("--checkpoint", required=True, type=Path,
                        help="Path to a NardeAI raw MLP .pt checkpoint")
    parser.add_argument("--input", required=True, type=Path, help="Cosmos exporter CSV")
    parser.add_argument("--output", required=True, type=Path, help="Output labelled CSV")
    parser.add_argument("--batch-size", type=int, default=2048)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.batch_size < 1:
        raise SystemExit("--batch-size must be positive")
    root = args.nardeai_root.resolve()
    checkpoint = args.checkpoint.resolve()
    source = args.input.resolve()
    destination = args.output.resolve()
    if not (root / "narde" / "__init__.py").is_file():
        raise SystemExit(f"NardeAI package not found under {root}")
    if not checkpoint.is_file():
        raise SystemExit(f"Checkpoint not found: {checkpoint}")
    if not source.is_file():
        raise SystemExit(f"Input CSV not found: {source}")
    if source == destination:
        raise SystemExit("Input and output paths must be different")

    sys.path.insert(0, str(root))
    try:
        import torch
        from narde.agents.rl.net import NetValue, ValueNet
    except ImportError as exc:
        raise SystemExit(
            "Could not import NardeAI. Install its RL extras in this Python environment: "
            "pip install -e \".[rl]\""
        ) from exc

    if args.device == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA was requested but is not available")

    # weights_only=True avoids unpickling arbitrary Python objects from checkpoints.
    ckpt = torch.load(checkpoint, map_location="cpu", weights_only=True)
    features = ckpt.get("features", "raw")
    if features != "raw":
        raise SystemExit(
            f"Expected a raw 194-feature MLP checkpoint, got features={features!r}. "
            "Transformer/CNN/ext checkpoints need their own adapter."
        )
    hidden = int(ckpt.get("hidden", 128))
    layers = int(ckpt.get("layers", 2))
    net = ValueNet(hidden=hidden, layers=layers, features="raw")
    net.load_state_dict(ckpt["state_dict"])
    net.to(args.device)
    net.eval()
    teacher = NetValue(net, device=args.device, fast=(args.device == "cpu"))

    with source.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if not reader.fieldnames:
            raise SystemExit("Input CSV has no header")
        feature_names = [f"feature_{i}" for i in range(FEATURE_COUNT)]
        missing = [name for name in feature_names if name not in reader.fieldnames]
        if missing:
            raise SystemExit(f"Input CSV is missing feature columns: {missing[:5]}")
        base_fields = list(reader.fieldnames)
        extra_fields = ["teacher_equity", "teacher_source", "teacher_encoding", "teacher_target_kind"]
        output_fields = [name for name in base_fields if name not in extra_fields]
        output_fields += [name for name in extra_fields if name not in output_fields]

        args.output.parent.mkdir(parents=True, exist_ok=True)
        count = 0
        with destination.open("w", encoding="utf-8", newline="") as out_handle:
            writer = csv.DictWriter(out_handle, fieldnames=output_fields)
            writer.writeheader()
            batch_rows: list[dict[str, str]] = []
            batch_features: list[list[float]] = []

            def flush() -> None:
                nonlocal count
                if not batch_rows:
                    return
                matrix = np.asarray(batch_features, dtype=np.float32)
                if matrix.shape != (len(batch_rows), FEATURE_COUNT):
                    raise ValueError(f"Unexpected feature matrix shape: {matrix.shape}")
                if not np.isfinite(matrix).all():
                    raise ValueError("Input contains NaN or infinite feature values")
                equity = teacher.values_feats(matrix)
                for row, value in zip(batch_rows, equity):
                    score = float(value)
                    if not math.isfinite(score) or score < -1.00001 or score > 1.00001:
                        raise ValueError(f"Invalid NardeAI equity output: {score}")
                    score = max(-1.0, min(1.0, score))
                    row["teacher_equity"] = f"{score:.8f}"
                    row["target"] = f"{(score + 1.0) / 2.0:.8f}"
                    row["teacher_source"] = checkpoint.name
                    row["teacher_encoding"] = "nardeai_raw_194_v1"
                    row["teacher_target_kind"] = "normalized_equity"
                    writer.writerow(row)
                count += len(batch_rows)
                batch_rows.clear()
                batch_features.clear()

            for row in reader:
                try:
                    values = [float(row[name]) for name in feature_names]
                except (TypeError, ValueError) as exc:
                    raise ValueError(f"Invalid feature value at data row {count + len(batch_rows) + 1}") from exc
                batch_rows.append(row)
                batch_features.append(values)
                if len(batch_rows) >= args.batch_size:
                    flush()
            flush()

    print(f"Labelled {count} positions with {checkpoint.name}; output: {destination}")
    print("The target column is normalized equity: (NardeAI side-to-move equity + 1) / 2.
It is NOT a calibrated win probability. Recover the teacher's [-1, 1] scale
with value = 2 * target - 1 when using it as a search leaf value.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
