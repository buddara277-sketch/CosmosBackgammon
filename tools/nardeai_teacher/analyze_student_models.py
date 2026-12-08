#!/usr/bin/env python3
"""Measure frozen Cosmos NardeAI student snapshots against one labelled CSV.

Offline diagnostic only: it never trains, edits model files, or runs Android/
Gradle tests. It evaluates exported V1 MLP snapshots with the 194 -> hidden ->
hidden -> tanh(1) architecture used by the Kotlin loader.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

import numpy as np

INPUTS = 194
PHASES = ("opening", "middle", "endgame")
EQUITY_BINS = (
    ("[-1,-0.5)", -1.000001, -0.5),
    ("[-0.5,0)", -0.5, 0.0),
    ("[0,0.5)", 0.0, 0.5),
    ("[0.5,1]", 0.5, 1.000001),
)
PIP_EDGES = tuple(range(-400, 401, 50))


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path, help="NardeAI-labelled CSV")
    parser.add_argument("--manifest", required=True, type=Path, help="training_manifest.json from the same training run")
    parser.add_argument("--models", required=True, nargs="+", type=Path, help="COSMOS_NARDE_MLP_NARDEAI_V1 snapshots")
    parser.add_argument("--output-dir", type=Path, default=None, help="Defaults to the manifest directory")
    return parser.parse_args()


def load_snapshot(path: Path):
    lines = path.read_text(encoding="utf-8").strip().splitlines()
    if len(lines) < 8 or lines[0] != "COSMOS_NARDE_MLP_NARDEAI_V1":
        raise SystemExit(f"{path}: unsupported snapshot header")
    try:
        width = int(lines[1])
    except ValueError as exc:
        raise SystemExit(f"{path}: invalid hidden width") from exc
    if width < 1 or len(lines) != 2 * width + 6:
        raise SystemExit(f"{path}: expected {2 * width + 6} lines for width {width}, got {len(lines)}")

    cursor = 2

    def vector(size: int, label: str) -> np.ndarray:
        nonlocal cursor
        try:
            values = np.asarray([float(x) for x in lines[cursor].split(",")], dtype=np.float32)
        except (ValueError, IndexError) as exc:
            raise SystemExit(f"{path}: invalid {label}") from exc
        cursor += 1
        if values.shape != (size,) or not np.isfinite(values).all():
            raise SystemExit(f"{path}: {label} must contain {size} finite values")
        return values

    w1 = np.stack([vector(INPUTS, f"fc1.weight[{i}]") for i in range(width)])
    b1 = vector(width, "fc1.bias")
    w2 = np.stack([vector(width, f"fc2.weight[{i}]") for i in range(width)])
    b2 = vector(width, "fc2.bias")
    w3 = vector(width, "fc3.weight")
    try:
        b3 = float(lines[cursor])
    except (ValueError, IndexError) as exc:
        raise SystemExit(f"{path}: invalid fc3.bias") from exc
    if not math.isfinite(b3):
        raise SystemExit(f"{path}: non-finite fc3.bias")
    cursor += 1
    if cursor != len(lines):
        raise SystemExit(f"{path}: unexpected trailing snapshot data")
    return width, w1, b1, w2, b2, w3, b3


def predict(xs: np.ndarray, model) -> np.ndarray:
    _, w1, b1, w2, b2, w3, b3 = model
    first = np.maximum(xs @ w1.T + b1, 0.0)
    second = np.maximum(first @ w2.T + b2, 0.0)
    return np.tanh(second @ w3 + np.float32(b3)).astype(np.float64)


def decode_count(features: np.ndarray, offset: int) -> int:
    overflow = float(features[offset + 3])
    if overflow > 1e-6:
        return int(round(3.0 + 2.0 * overflow))
    if features[offset + 2] >= 0.5:
        return 3
    if features[offset + 1] >= 0.5:
        return 2
    if features[offset] >= 0.5:
        return 1
    return 0


def position_coverage(features: np.ndarray) -> tuple[int, int]:
    """Return max stack and signed pip difference (side-to-move minus opponent).

    Canonical own head is point 23 and own movement is toward point 0.
    The opponent's canonical coordinates are rotated by 12 points relative
    to the side-to-move, so its distance is ((point+12) mod 24)+1.
    """
    own_counts, opponent_counts = [], []
    for point in range(24):
        base = point * 8
        own_counts.append(decode_count(features, base))
        opponent_counts.append(decode_count(features, base + 4))

    off_own = int(round(float(features[192]) * 15.0))
    off_opponent = int(round(float(features[193]) * 15.0))
    if sum(own_counts) + off_own != 15 or sum(opponent_counts) + off_opponent != 15:
        raise SystemExit("A CSV row violates the 15-checker conservation invariant")

    own_pips = sum((point + 1) * count for point, count in enumerate(own_counts))
    opponent_pips = sum(((point + 12) % 24 + 1) * count for point, count in enumerate(opponent_counts))
    return max(own_counts + opponent_counts), own_pips - opponent_pips


def load_data(path: Path):
    feature_names = [f"feature_{i}" for i in range(INPUTS)]
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        required = set(feature_names + ["teacher_equity", "game_id", "phase", "teacher_source", "teacher_search"])
        missing = sorted(required - set(reader.fieldnames or []))
        if missing:
            raise SystemExit(f"CSV is missing required columns: {missing}")
        xs, ys, game_ids, phases = [], [], [], []
        teacher_sources, teacher_searches = set(), set()
        max_stacks, pip_diffs = [], []
        for line, row in enumerate(reader, start=2):
            try:
                features = np.asarray([float(row[name]) for name in feature_names], dtype=np.float32)
                equity = float(row["teacher_equity"])
            except (TypeError, ValueError) as exc:
                raise SystemExit(f"Invalid numeric value at CSV line {line}: {exc}") from exc
            if features.shape != (INPUTS,) or not np.isfinite(features).all():
                raise SystemExit(f"Invalid feature vector at CSV line {line}")
            if not math.isfinite(equity) or not -1.00001 <= equity <= 1.00001:
                raise SystemExit(f"Invalid teacher_equity at CSV line {line}: {equity}")
            phase = row["phase"]
            if phase not in PHASES:
                raise SystemExit(f"Unknown phase at CSV line {line}: {phase!r}")
            if not row["game_id"]:
                raise SystemExit(f"Empty game_id at CSV line {line}")
            max_stack, pip_diff = position_coverage(features)
            xs.append(features)
            ys.append(max(-1.0, min(1.0, equity)))
            game_ids.append(row["game_id"])
            phases.append(phase)
            max_stacks.append(max_stack)
            pip_diffs.append(pip_diff)
            teacher_sources.add(row["teacher_source"])
            teacher_searches.add(row["teacher_search"])

    if not xs:
        raise SystemExit("CSV contains no data rows")
    if len(teacher_sources) != 1 or len(teacher_searches) != 1:
        raise SystemExit("CSV mixes teacher checkpoints or search configurations")
    return (
        np.asarray(xs, dtype=np.float32),
        np.asarray(ys, dtype=np.float64),
        np.asarray(game_ids, dtype=str),
        np.asarray(phases, dtype=str),
        list(zip(max_stacks, pip_diffs)),
        {"teacher_source": next(iter(teacher_sources)), "teacher_search": next(iter(teacher_searches))},
    )


def make_splits(game_ids: np.ndarray, manifest: dict) -> dict[str, np.ndarray]:
    split_data = manifest.get("split") or {}
    required = ("train_game_ids", "validation_game_ids", "test_game_ids")
    if any(not isinstance(split_data.get(key), list) for key in required):
        raise SystemExit("Manifest does not contain game-level train/validation/test IDs")
    sets = {name: set(split_data[key]) for name, key in (
        ("train", "train_game_ids"),
        ("validation", "validation_game_ids"),
        ("test", "test_game_ids"),
    )}
    if any(sets[a] & sets[b] for a, b in (
        ("train", "validation"), ("train", "test"), ("validation", "test")
    )):
        raise SystemExit("Manifest game splits overlap")
    all_games = set(game_ids.tolist())
    if set.union(*sets.values()) != all_games:
        missing = all_games - set.union(*sets.values())
        extra = set.union(*sets.values()) - all_games
        raise SystemExit(f"Manifest/CSV game IDs differ; missing={sorted(missing)[:5]}, extra={sorted(extra)[:5]}")
    return {name: np.flatnonzero(np.isin(game_ids, list(ids))) for name, ids in sets.items()}


def equity_bin_counts(values: np.ndarray) -> dict:
    result, total = {}, max(1, len(values))
    for label, lower, upper in EQUITY_BINS:
        count = int(np.count_nonzero((values >= lower) & (values < upper)))
        result[f"equity_bin_{label}_n"] = count
        result[f"equity_bin_{label}_fraction"] = count / total
    return result


def metric_record(model_name: str, width: int, model_sha: str, split: str,
                  phase: str, sign_group: str, y: np.ndarray, pred: np.ndarray,
                  train_mean_baseline: float) -> dict:
    if len(y) == 0:
        return {}
    error = pred - y
    return {
        "model": model_name,
        "width": width,
        "model_sha256": model_sha,
        "split": split,
        "phase": phase,
        "sign_group": sign_group,
        "n": len(y),
        "mse": float(np.mean(error ** 2)),
        "rmse": float(np.sqrt(np.mean(error ** 2))),
        "mae": float(np.mean(np.abs(error))),
        "zero_baseline_mse": float(np.mean(y ** 2)),
        "train_mean_baseline_mse": float(np.mean((y - train_mean_baseline) ** 2)),
        "bias_prediction_minus_teacher": float(np.mean(error)),
        "prediction_mean": float(np.mean(pred)),
        "prediction_std": float(np.std(pred)),
        "prediction_min": float(np.min(pred)),
        "prediction_max": float(np.max(pred)),
        "teacher_equity_mean": float(np.mean(y)),
        "teacher_equity_std": float(np.std(y)),
        "teacher_equity_min": float(np.min(y)),
        "teacher_equity_max": float(np.max(y)),
        **equity_bin_counts(y),
    }


def coverage_records(splits: dict, phases: np.ndarray, coverage: list[tuple[int, int]]) -> list[dict]:
    records = []
    max_stacks = np.asarray([item[0] for item in coverage], dtype=int)
    pip_diffs = np.asarray([item[1] for item in coverage], dtype=int)
    for split_name, split_idx in splits.items():
        scopes = [("all", split_idx)] + [
            (phase, split_idx[phases[split_idx] == phase]) for phase in PHASES
        ]
        for phase_scope, idx in scopes:
            if len(idx) == 0:
                continue
            if phase_scope == "all":
                for phase in PHASES:
                    count = int(np.count_nonzero(phases[idx] == phase))
                    records.append({
                        "split": split_name, "phase_scope": "all", "metric": "phase",
                        "bin": phase, "count": count, "fraction": count / len(idx), "n": len(idx),
                    })
            for value in range(16):
                count = int(np.count_nonzero(max_stacks[idx] == value))
                records.append({
                    "split": split_name, "phase_scope": phase_scope, "metric": "max_stack",
                    "bin": str(value), "count": count, "fraction": count / len(idx), "n": len(idx),
                })
            for lower, upper in zip(PIP_EDGES[:-1], PIP_EDGES[1:]):
                count = int(np.count_nonzero((pip_diffs[idx] >= lower) & (pip_diffs[idx] < upper)))
                records.append({
                    "split": split_name, "phase_scope": phase_scope, "metric": "pip_difference",
                    "bin": f"[{lower},{upper - 1}]", "count": count,
                    "fraction": count / len(idx), "n": len(idx),
                })
            for label, condition in (
                ("below_-400", pip_diffs[idx] < PIP_EDGES[0]),
                ("at_or_above_400", pip_diffs[idx] >= PIP_EDGES[-1]),
            ):
                count = int(np.count_nonzero(condition))
                records.append({
                    "split": split_name, "phase_scope": phase_scope, "metric": "pip_difference",
                    "bin": label, "count": count, "fraction": count / len(idx), "n": len(idx),
                })
    return records


def write_csv(path: Path, records: list[dict]) -> None:
    if not records:
        raise SystemExit(f"No records to write: {path}")
    fieldnames = list(dict.fromkeys(key for record in records for key in record))
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(records)


def main() -> int:
    args = parse_args()
    input_path, manifest_path = args.input.resolve(), args.manifest.resolve()
    output_dir = (args.output_dir or manifest_path.parent).resolve()
    if not input_path.is_file() or not manifest_path.is_file():
        raise SystemExit("Input CSV or training manifest does not exist")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    xs, ys, game_ids, phases, coverage, teacher_meta = load_data(input_path)
    if manifest.get("rows") != len(xs):
        raise SystemExit(f"Manifest says {manifest.get('rows')} rows, CSV has {len(xs)}")
    if manifest.get("games") != len(set(game_ids.tolist())):
        raise SystemExit("Manifest game count does not match CSV")
    if manifest.get("teacher", {}).get("teacher_source") != teacher_meta["teacher_source"]:
        raise SystemExit("Manifest teacher checkpoint does not match CSV")
    if manifest.get("teacher", {}).get("teacher_mode") != teacher_meta["teacher_search"]:
        raise SystemExit("Manifest teacher search mode does not match CSV")

    splits = make_splits(game_ids, manifest)
    expected_counts = {
        "train": manifest.get("train_rows"),
        "validation": manifest.get("validation_rows"),
        "test": manifest.get("test_rows"),
    }
    for name, indices in splits.items():
        if expected_counts[name] is not None and expected_counts[name] != len(indices):
            raise SystemExit(f"Manifest {name}_rows does not match CSV split")

    metric_records, model_meta = [], []
    for model_path in args.models:
        model_path = model_path.resolve()
        if not model_path.is_file():
            raise SystemExit(f"Model snapshot not found: {model_path}")
        model = load_snapshot(model_path)
        width = model[0]
        model_name = {64: "Nova64", 128: "Orion128", 256: "Aika256"}.get(width, f"MLP-{width}")
        model_sha = sha256_file(model_path)
        predictions = predict(xs, model)
        train_mean_baseline = float(np.mean(ys[splits["train"]]))
        model_meta.append({
            "name": model_name, "width": width, "snapshot": model_path.name,
            "snapshot_sha256": model_sha,
        })

        for split_name, split_idx in splits.items():
            metric_records.append(metric_record(
                model_name, width, model_sha, split_name, "all", "all",
                ys[split_idx], predictions[split_idx], train_mean_baseline
            ))
        test_idx = splits["test"]
        for phase in PHASES:
            phase_idx = test_idx[phases[test_idx] == phase]
            for sign_group, mask in (
                ("all", np.ones(len(phase_idx), dtype=bool)),
                ("teacher_positive", ys[phase_idx] > 0.0),
                ("teacher_negative", ys[phase_idx] < 0.0),
                ("teacher_zero", ys[phase_idx] == 0.0),
            ):
                selected = phase_idx[mask]
                record = metric_record(
                    model_name, width, model_sha, "test", phase, sign_group,
                    ys[selected], predictions[selected], train_mean_baseline
                )
                if record:
                    metric_records.append(record)

    coverage_data = coverage_records(splits, phases, coverage)
    output_dir.mkdir(parents=True, exist_ok=True)
    metrics_csv = output_dir / "student_model_metrics.csv"
    coverage_csv = output_dir / "student_model_coverage.csv"
    metrics_json = output_dir / "student_model_metrics.json"
    write_csv(metrics_csv, metric_records)
    write_csv(coverage_csv, coverage_data)

    summary = {
        "schema_version": 1,
        "source_csv": str(input_path),
        "source_csv_sha256": sha256_file(input_path),
        "training_manifest": str(manifest_path),
        "training_manifest_sha256": sha256_file(manifest_path),
        "rows": len(xs),
        "games": len(set(game_ids.tolist())),
        "teacher": teacher_meta,
        "split_rows": {name: len(indices) for name, indices in splits.items()},
        "models": model_meta,
        "metric_conventions": {
            "bias": "prediction - teacher_equity; negative means student underestimates teacher equity",
            "train_mse": "computed on original, unaugmented train rows",
            "phase_metrics": "held-out test split only; additionally grouped by teacher_equity sign",
            "teacher_equity_std": "population standard deviation (ddof=0)",
            "pip_difference": "side-to-move pips minus opponent pips; positive means side-to-move is farther from bearing off",
            "pip_distance": "own canonical point+1; opponent ((point+12) mod 24)+1",
            "equity_bins": [item[0] for item in EQUITY_BINS],
            "pip_difference_bins": [f"[{a},{b - 1}]" for a, b in zip(PIP_EDGES[:-1], PIP_EDGES[1:])],
        },
        "metrics": metric_records,
        "coverage": coverage_data,
        "outputs": {"metrics_csv": metrics_csv.name, "coverage_csv": coverage_csv.name},
    }
    metrics_json.write_text(json.dumps(summary, indent=2, allow_nan=False), encoding="utf-8")
    print(json.dumps({
        "rows": summary["rows"], "games": summary["games"],
        "split_rows": summary["split_rows"], "models": model_meta,
        "outputs": [str(metrics_csv), str(coverage_csv), str(metrics_json)],
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
