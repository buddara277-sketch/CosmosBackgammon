#!/usr/bin/env python3
"""Train Nova64, Orion128 and Aika256 from one NardeAI-labelled CSV.

The exported text snapshots use the explicit
COSMOS_NARDE_MLP_NARDEAI_V1 format and can be loaded by
NeuralPositionEvaluator.deserialize() with NardeAI-compatible inference encoding.
No Android build or training run is performed by adding this script.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import re
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


INPUTS = 194


def is_supported_search_mode(value: str) -> bool:
    """Accept only the explicitly supported NardeAI 2-ply / 3-ply labels."""
    return bool(re.fullmatch(r"expecti_depth[12]_top\d+_all21_rolls", value))


class CosmosValueNet(nn.Module):
    """Must remain 194 -> hidden -> hidden -> tanh(1), matching V1 inference."""

    def __init__(self, hidden: int):
        super().__init__()
        self.fc1 = nn.Linear(INPUTS, hidden)
        self.fc2 = nn.Linear(hidden, hidden)
        self.fc3 = nn.Linear(hidden, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = torch.relu(self.fc1(x))
        x = torch.relu(self.fc2(x))
        return torch.tanh(self.fc3(x)).squeeze(-1)


def args_parser() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", required=True, type=Path, help="NardeAI-labelled CSV")
    p.add_argument("--output-dir", required=True, type=Path)
    p.add_argument("--seed", type=int, default=20261208)
    p.add_argument("--epochs", type=int, default=120)
    p.add_argument("--patience", type=int, default=14)
    p.add_argument("--batch-size", type=int, default=512)
    p.add_argument("--learning-rate", type=float, default=0.001)
    p.add_argument("--weight-decay", type=float, default=0.00001)
    p.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    p.add_argument("--widths", type=int, nargs="+", choices=(64, 128, 256),
                   default=(64, 128, 256),
                   help="Hidden widths to train; use 256 to train Aika256 only")
    p.add_argument("--allow-static-teacher", action="store_true",
                    help="Explicitly allow 1-ply static labels instead of the preferred 2-ply search teacher")
    p.add_argument("--no-mirror-augmentation", action="store_true",
                    help="Disable zero-sum side-symmetry augmentation (enabled by default)")
    return p.parse_args()


def load_rows(path: Path, allow_static_teacher: bool) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        if not reader.fieldnames:
            raise SystemExit("Dataset has no CSV header")
        feature_names = [f"feature_{i}" for i in range(INPUTS)]
        required = feature_names + [
            "teacher_equity", "game_id", "teacher_encoding", "teacher_target_kind", "teacher_source"
        ]
        missing = [name for name in required if name not in reader.fieldnames]
        if missing:
            raise SystemExit(f"Dataset is missing required columns: {missing[:8]}")
        xs, ys, groups = [], [], []
        teacher_modes: set[str] = set()
        teacher_sources: set[str] = set()
        for line, row in enumerate(reader, start=2):
            try:
                x = [float(row[name]) for name in feature_names]
                y = float(row["teacher_equity"])
                game_id = row["game_id"]
            except (TypeError, ValueError) as exc:
                raise SystemExit(f"Invalid dataset value at CSV line {line}: {exc}") from exc
            if not game_id:
                raise SystemExit(f"Empty game_id at CSV line {line}")
            if row["teacher_encoding"] != "nardeai_raw_194_v1":
                raise SystemExit(f"Unexpected feature encoding at CSV line {line}")
            if row["teacher_target_kind"] != "normalized_equity":
                raise SystemExit(f"Unexpected target semantics at CSV line {line}")
            search_mode = (row.get("teacher_search") or "").strip()
            if search_mode:
                if not is_supported_search_mode(search_mode):
                    raise SystemExit(f"Unsupported NardeAI teacher search mode at CSV line {line}: {search_mode}")
                teacher_modes.add(search_mode)
            elif allow_static_teacher:
                teacher_modes.add("static_value_network")
            else:
                raise SystemExit(
                    f"Missing NardeAI teacher_search metadata at CSV line {line}. "
                    "Use label_dataset_search.py, or pass --allow-static-teacher explicitly."
                )
            if not row["teacher_source"]:
                raise SystemExit(f"Empty teacher_source at CSV line {line}")
            teacher_sources.add(row["teacher_source"])
            if not np.isfinite(x).all() or not np.isfinite(y) or not -1.00001 <= y <= 1.00001:
                raise SystemExit(f"Non-finite feature or invalid teacher_equity at CSV line {line}")
            xs.append(x)
            ys.append(max(-1.0, min(1.0, y)))
            groups.append(game_id)
    if len(xs) < 30:
        raise SystemExit(f"Only {len(xs)} rows; at least 30 are required")
    if len(teacher_modes) != 1:
        raise SystemExit(f"Dataset mixes teacher modes; expected exactly one, found: {sorted(teacher_modes)}")
    if len(teacher_sources) != 1:
        raise SystemExit(f"Dataset mixes teacher checkpoints; expected exactly one, found: {sorted(teacher_sources)}")
    metadata = {"teacher_mode": next(iter(teacher_modes)), "teacher_source": next(iter(teacher_sources))}
    return np.asarray(xs, np.float32), np.asarray(ys, np.float32), np.asarray(groups, dtype=str), metadata


def mirror_features(xs: np.ndarray) -> np.ndarray:
    """Return the same board from the other side's canonical perspective.

    NardeAI's game is symmetric: rotate the 24 points by 12, swap own/opponent
    unary channels, swap borne-off counts, and negate side-to-move equity.
    This augmentation teaches the student the zero-sum colour symmetry.
    """
    if xs.ndim != 2 or xs.shape[1] != INPUTS:
        raise ValueError("mirror_features expects an (N, 194) feature matrix")
    # The first 192 values are 24 points x 8 channels; the final two
    # values are borne-off counters and must be swapped separately below.
    source = xs[:, :192].reshape(-1, 24, 8)
    mirrored = np.empty_like(source)
    indices = (np.arange(24) + 12) % 24
    mirrored[:, :, :4] = source[:, indices, 4:8]
    mirrored[:, :, 4:8] = source[:, indices, :4]
    tail = np.empty((len(xs), 2), dtype=xs.dtype)
    tail[:, 0] = xs[:, 193]
    tail[:, 1] = xs[:, 192]
    return np.concatenate((mirrored.reshape(-1, 192), tail), axis=1)


def split_by_game(groups: np.ndarray, seed: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    unique = sorted(set(groups.tolist()))
    if len(unique) < 3:
        raise SystemExit("At least 3 distinct game_id values are required for leakage-safe splits")
    rng = random.Random(seed)
    rng.shuffle(unique)
    n = len(unique)
    n_test = max(1, round(n * 0.15))
    n_val = max(1, round(n * 0.15))
    if n_test + n_val >= n:
        n_test, n_val = 1, 1
    test_ids = set(unique[:n_test])
    val_ids = set(unique[n_test:n_test + n_val])
    train_ids = set(unique[n_test + n_val:])
    if (train_ids & val_ids) or (train_ids & test_ids) or (val_ids & test_ids):
        raise RuntimeError("Game-level data split contains overlapping game IDs")
    train_idx = np.flatnonzero(np.isin(groups, list(train_ids)))
    val_idx = np.flatnonzero(np.isin(groups, list(val_ids)))
    test_idx = np.flatnonzero(np.isin(groups, list(test_ids)))
    if min(len(train_idx), len(val_idx), len(test_idx)) == 0:
        raise SystemExit("A split is empty; collect more completed games")
    manifest = {
        "train_game_ids": sorted(train_ids),
        "validation_game_ids": sorted(val_ids),
        "test_game_ids": sorted(test_ids),
    }
    return train_idx, val_idx, test_idx, manifest


def export_v1(model: CosmosValueNet, hidden: int, path: Path) -> None:
    """Write exactly the line layout parsed by NeuralPositionEvaluator.deserialize()."""
    state = model.state_dict()

    def vector(values) -> str:
        return ",".join(format(float(v), ".9g") for v in values)

    lines = ["COSMOS_NARDE_MLP_NARDEAI_V1", str(hidden)]
    for row in state["fc1.weight"].detach().cpu().numpy():
        lines.append(vector(row))
    lines.append(vector(state["fc1.bias"].detach().cpu().numpy()))
    for row in state["fc2.weight"].detach().cpu().numpy():
        lines.append(vector(row))
    lines.append(vector(state["fc2.bias"].detach().cpu().numpy()))
    lines.append(vector(state["fc3.weight"].detach().cpu().numpy()[0]))
    lines.append(format(float(state["fc3.bias"].detach().cpu().numpy()[0]), ".9g"))
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def train_one(hidden: int, xs: np.ndarray, ys: np.ndarray,
              train_idx: np.ndarray, val_idx: np.ndarray, test_idx: np.ndarray,
              args: argparse.Namespace) -> dict:
    torch.manual_seed(args.seed + hidden)
    np.random.seed(args.seed + hidden)
    device = torch.device(args.device)
    model = CosmosValueNet(hidden).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate,
                                 weight_decay=args.weight_decay)
    loss_fn = nn.MSELoss()

    def loader(indices: np.ndarray, shuffle: bool) -> DataLoader:
        x = torch.from_numpy(xs[indices])
        y = torch.from_numpy(ys[indices])
        return DataLoader(TensorDataset(x, y), batch_size=args.batch_size, shuffle=shuffle)

    train_x = xs[train_idx]
    train_y = ys[train_idx]
    original_train_rows = len(train_x)
    if not args.no_mirror_augmentation:
        train_x = np.concatenate((train_x, mirror_features(train_x)), axis=0)
        train_y = np.concatenate((train_y, -train_y), axis=0)
    train_loader = DataLoader(
        TensorDataset(torch.from_numpy(train_x), torch.from_numpy(train_y)),
        batch_size=args.batch_size, shuffle=True
    )
    val_loader = loader(val_idx, False)
    test_loader = loader(test_idx, False)

    def evaluate(data: DataLoader) -> dict[str, float]:
        model.eval()
        squared_error, absolute_error, count = 0.0, 0.0, 0
        with torch.no_grad():
            for bx, by in data:
                bx, by = bx.to(device), by.to(device)
                predictions = model(bx)
                squared_error += float(torch.sum((predictions - by) ** 2).item())
                absolute_error += float(torch.sum(torch.abs(predictions - by)).item())
                count += len(bx)
        denominator = max(1, count)
        return {"mse": squared_error / denominator, "mae": absolute_error / denominator}

    best_loss = float("inf")
    best_state = None
    stale = 0
    best_epoch = 0
    for epoch in range(1, args.epochs + 1):
        model.train()
        for bx, by in train_loader:
            bx, by = bx.to(device), by.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = loss_fn(model(bx), by)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
        val_metrics = evaluate(val_loader)
        val_loss = val_metrics["mse"]
        if val_loss < best_loss - 1e-7:
            best_loss = val_loss
            best_epoch = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            stale = 0
        else:
            stale += 1
            if stale >= args.patience:
                break

    if best_state is None:
        raise RuntimeError(f"No best checkpoint produced for hidden={hidden}")
    model.load_state_dict(best_state)
    validation_metrics = evaluate(val_loader)
    test_metrics = evaluate(test_loader)
    test_mirror = mirror_features(xs[test_idx])
    model.eval()
    with torch.no_grad():
        test_tensor = torch.from_numpy(xs[test_idx]).to(device)
        mirror_tensor = torch.from_numpy(test_mirror).to(device)
        symmetry_error = float(torch.mean(torch.abs(model(test_tensor) + model(mirror_tensor))).item())
    train_mean = float(np.mean(ys[train_idx]))
    test_baseline_mse = float(np.mean((ys[test_idx] - train_mean) ** 2))
    output = args.output_dir / f"cosmos-narde-mlp-{hidden}.txt"
    export_v1(model, hidden, output)
    model_names = {64: "Nova64", 128: "Orion128", 256: "Aika256"}
    return {
        "model_name": model_names[hidden],
        "hidden": hidden,
        "architecture": f"194-{hidden}-{hidden}-1",
        "best_epoch": best_epoch,
        "original_train_rows": original_train_rows,
        "effective_train_rows": len(train_x),
        "mirror_augmentation": not args.no_mirror_augmentation,
        "held_out_test_mirror_symmetry_mae": symmetry_error,
        "best_validation_mse": best_loss,
        "validation_mae": validation_metrics["mae"],
        "held_out_test_mse": test_metrics["mse"],
        "held_out_test_mae": test_metrics["mae"],
        "test_constant_mean_baseline_mse": test_baseline_mse,
        "test_beats_constant_mean_baseline": test_metrics["mse"] < test_baseline_mse,
        "snapshot": output.name,
        "snapshot_format": "COSMOS_NARDE_MLP_NARDEAI_V1",
    }


def main() -> int:
    args = args_parser()
    if args.epochs < 1 or args.patience < 1 or args.batch_size < 1:
        raise SystemExit("epochs, patience and batch-size must be positive")
    if args.device == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA was requested but is not available")
    xs, ys, groups, teacher_metadata = load_rows(args.input, args.allow_static_teacher)
    train_idx, val_idx, test_idx, split_manifest = split_by_game(groups, args.seed)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    results = []
    if len(set(args.widths)) != len(args.widths):
        raise SystemExit("--widths must not contain duplicates")
    for hidden in args.widths:
        results.append(train_one(hidden, xs, ys, train_idx, val_idx, test_idx, args))

    manifest = {
        "source_csv": str(args.input.resolve()),
        "seed": args.seed,
        "rows": len(xs),
        "games": len(set(groups.tolist())),
        "train_rows": len(train_idx),
        "validation_rows": len(val_idx),
        "test_rows": len(test_idx),
        "target": "NardeAI side-to-move equity in [-1, 1]",
        "teacher": teacher_metadata,
        "features": "NardeAI-compatible raw 194",
        "training_augmentation": "half-board rotate + own/opponent swap + negated equity" if not args.no_mirror_augmentation else "disabled",
        "split": split_manifest,
        "models": results,
    }
    (args.output_dir / "training_manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    print(json.dumps(manifest, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
