"""Export a verified Mega Teacher checkpoint to the portable Kotlin inference format.

This module never trains a model. It verifies the checkpoint/metadata pair,
then writes a deterministic, write-once text artifact for the JVM game adapter.
"""
from __future__ import annotations

import hashlib
import math
from pathlib import Path
from typing import Iterable, Sequence

from .feature_encoding import FEATURE_COUNT, FEATURE_SCHEMA, FEATURE_SCHEMA_VERSION
from .training_engine import load_checkpoint

MAGIC = "COSMOS_MEGA_TEACHER_MLP_V1"


def _valid_sha256(value: object, field: str) -> str:
    if not isinstance(value, str) or len(value) != 64 or any(c not in "0123456789abcdef" for c in value):
        raise ValueError(f"{field} must be a lowercase SHA-256 digest")
    return value


def serialize_dense_layers(
    layers: Sequence[tuple[Sequence[Sequence[float]], Sequence[float]]],
    *,
    plan_id: str,
    training_data_sha256: str,
    checkpoint_sha256: str,
) -> str:
    """Serialize row-major dense layers in a strict, language-neutral format."""
    _valid_sha256(plan_id, "plan_id")
    _valid_sha256(training_data_sha256, "training_data_sha256")
    _valid_sha256(checkpoint_sha256, "checkpoint_sha256")
    if not layers:
        raise ValueError("at least one dense layer is required")

    lines = [
        MAGIC,
        f"FEATURE_SCHEMA={FEATURE_SCHEMA}/v{FEATURE_SCHEMA_VERSION}",
        f"FEATURE_COUNT={FEATURE_COUNT}",
        f"PLAN_ID={plan_id}",
        f"TRAINING_DATA_SHA256={training_data_sha256}",
        f"CHECKPOINT_SHA256={checkpoint_sha256}",
        f"LAYER_COUNT={len(layers)}",
    ]
    expected_input = FEATURE_COUNT
    for index, (weights, biases) in enumerate(layers):
        rows = tuple(tuple(float(value) for value in row) for row in weights)
        bias_values = tuple(float(value) for value in biases)
        if not rows or len(rows) != len(bias_values):
            raise ValueError(f"layer {index} must have one bias per output row")
        if any(len(row) != expected_input for row in rows):
            raise ValueError(f"layer {index} input width does not match the previous layer")
        if any(not math.isfinite(value) for row in rows for value in row):
            raise ValueError(f"layer {index} contains a non-finite weight")
        if any(not math.isfinite(value) for value in bias_values):
            raise ValueError(f"layer {index} contains a non-finite bias")
        lines.append(f"LAYER={expected_input},{len(rows)}")
        lines.extend("W=" + ",".join(format(value, ".9g") for value in row) for row in rows)
        lines.append("B=" + ",".join(format(value, ".9g") for value in bias_values))
        expected_input = len(rows)
    if expected_input != 1:
        raise ValueError("final dense layer must have exactly one output")
    return "\n".join(lines) + "\n"


def export_checkpoint(
    checkpoint_path: str | Path,
    output_path: str | Path,
    *,
    expected_plan_id: str | None = None,
    expected_training_data_sha256: str | None = None,
) -> dict[str, str]:
    """Verify a training checkpoint and write a portable artifact once."""
    model, metadata = load_checkpoint(
        checkpoint_path,
        expected_plan_id=expected_plan_id,
        expected_training_data_sha256=expected_training_data_sha256,
        device="cpu",
    )
    if metadata.get("feature_schema") != FEATURE_SCHEMA:
        raise ValueError("checkpoint feature schema is incompatible with the Kotlin adapter")
    if metadata.get("feature_schema_version") != FEATURE_SCHEMA_VERSION:
        raise ValueError("checkpoint feature schema version is incompatible")
    if metadata.get("feature_count") != FEATURE_COUNT:
        raise ValueError("checkpoint feature count is incompatible")

    torch = __import__("torch")
    dense_layers = []
    for layer in model.network:
        if isinstance(layer, torch.nn.Linear):
            dense_layers.append((
                layer.weight.detach().cpu().tolist(),
                layer.bias.detach().cpu().tolist(),
            ))
    content = serialize_dense_layers(
        dense_layers,
        plan_id=metadata["plan_id"],
        training_data_sha256=metadata["training_data_sha256"],
        checkpoint_sha256=metadata["checkpoint_sha256"],
    )
    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("x", encoding="utf-8", newline="\n") as stream:
        stream.write(content)
    return {
        "path": str(destination),
        "artifact_sha256": hashlib.sha256(content.encode("utf-8")).hexdigest(),
        "plan_id": metadata["plan_id"],
        "checkpoint_sha256": metadata["checkpoint_sha256"],
    }
