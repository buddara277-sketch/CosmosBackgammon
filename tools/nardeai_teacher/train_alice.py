#!/usr/bin/env python3
"""Train Alice64 V2 from the same NardeAI Gen2-labelled positions as Nova64/Orion128.

NardeAI raw overflow channels are converted to Alice's legacy binary-overflow
encoding. The output preserves AliceEnsembleEvaluator's exact V2 logit format.
Importing this module never trains or writes files.
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from train_models import INPUTS, load_rows, mirror_features, split_by_game

ALICE_WIDTH = 64


class AliceValueNet(nn.Module):
    """194 -> 64 -> 64 -> logit, matching AliceEnsembleEvaluator."""
    def __init__(self) -> None:
        super().__init__()
        self.fc1 = nn.Linear(INPUTS, ALICE_WIDTH)
        self.fc2 = nn.Linear(ALICE_WIDTH, ALICE_WIDTH)
        self.fc3 = nn.Linear(ALICE_WIDTH, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = torch.relu(self.fc1(x))
        x = torch.relu(self.fc2(x))
        return self.fc3(x).squeeze(-1)


def nardeai_to_alice_features(xs: np.ndarray) -> np.ndarray:
    """Convert scaled NardeAI overflow to Alice's legacy binary overflow flags."""
    if xs.ndim != 2 or xs.shape[1] != INPUTS:
        raise ValueError("expected an (N, 194) feature matrix")
    if not np.isfinite(xs).all():
        raise ValueError("features must be finite")
    out = np.array(xs, dtype=np.float32, copy=True)
    points = out[:, :192].reshape(-1, 24, 8)
    points[:, :, 3] = (points[:, :, 3] > 0.0).astype(np.float32)
    points[:, :, 7] = (points[:, :, 7] > 0.0).astype(np.float32)
    return out


def export_alice(model: AliceValueNet, path: Path) -> None:
    """Write the exact line layout parsed by AliceEnsembleEvaluator.deserialize()."""
    state = model.state_dict()

    def vector(values) -> str:
        return ",".join(format(float(v), ".9g") for v in values)

    lines = ["COSMOS_NARDE_MLP_V2", str(ALICE_WIDTH), "SIGMOID_LOGIT"]
    for row in state["fc1.weight"].detach().cpu().numpy():
        lines.append(vector(row))
    lines.append(vector(state["fc1.bias"].detach().cpu().numpy()))
    for row in state["fc2.weight"].detach().cpu().numpy():
        lines.append(vector(row))
    lines.append(vector(state["fc2.bias"].detach().cpu().numpy()))
    lines.append(vector(state["fc3.weight"].detach().cpu().numpy()[0]))
    lines.append(format(float(state["fc3.bias"].detach().cpu().numpy()[0]), ".9g"))
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", required=True, type=Path, help="NardeAI Gen2-labelled CSV")
    p.add_argument("--output-dir", required=True, type=Path)
    p.add_argument("--seed", type=int, default=20261208)
    p.add_argument("--epochs", type=int, default=120)
    p.add_argument("--patience", type=int, default=14)
    p.add_argument("--batch-size", type=int, default=512)
    p.add_argument("--learning-rate", type=float, default=0.001)
    p.add_argument("--weight-decay", type=float, default=0.00001)
    p.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    p.add_argument("--no-mirror-augmentation", action="store_true")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    if args.epochs < 1 or args.patience < 1 or args.batch_size < 1:
        raise SystemExit("epochs, patience and batch-size must be positive")
    if args.device == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA was requested but is not available")

    xs_raw, equity, groups, teacher = load_rows(args.input, allow_static_teacher=False)
    train_idx, val_idx, test_idx, split = split_by_game(groups, args.seed)
    xs = nardeai_to_alice_features(xs_raw)
    probabilities = ((equity + 1.0) / 2.0).astype(np.float32)

    output = args.output_dir / "cosmos-narde-mlp-alice64-v2-logit.txt"
    manifest_path = args.output_dir / "alice64-training-manifest.json"
    if output.exists() or manifest_path.exists():
        raise SystemExit("Refusing to overwrite an existing Alice snapshot or manifest")

    train_x = xs[train_idx]
    train_y = probabilities[train_idx]
    original_train_rows = len(train_x)
    if not args.no_mirror_augmentation:
        mirrored_raw = mirror_features(xs_raw[train_idx])
        train_x = np.concatenate((train_x, nardeai_to_alice_features(mirrored_raw)), axis=0)
        train_y = np.concatenate((train_y, 1.0 - train_y), axis=0)

    val_x, val_y = xs[val_idx], probabilities[val_idx]
    test_x, test_y = xs[test_idx], probabilities[test_idx]
    device = torch.device(args.device)
    torch.manual_seed(args.seed + 6400)
    np.random.seed(args.seed + 6400)
    random.seed(args.seed + 6400)
    model = AliceValueNet().to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay
    )
    loss_fn = nn.BCEWithLogitsLoss()
    train_loader = DataLoader(
        TensorDataset(torch.from_numpy(train_x), torch.from_numpy(train_y)),
        batch_size=args.batch_size, shuffle=True
    )
    val_loader = DataLoader(
        TensorDataset(torch.from_numpy(val_x), torch.from_numpy(val_y)),
        batch_size=args.batch_size, shuffle=False
    )
    test_loader = DataLoader(
        TensorDataset(torch.from_numpy(test_x), torch.from_numpy(test_y)),
        batch_size=args.batch_size, shuffle=False
    )

    def evaluate(loader: DataLoader) -> dict[str, float]:
        model.eval()
        total_loss = total_brier = total_mae = 0.0
        count = 0
        with torch.no_grad():
            for bx, by in loader:
                bx, by = bx.to(device), by.to(device)
                logits = model(bx)
                probs = torch.sigmoid(logits)
                n = len(bx)
                total_loss += float(loss_fn(logits, by).item()) * n
                total_brier += float(torch.sum((probs - by) ** 2).item())
                total_mae += float(torch.sum(torch.abs(probs - by)).item())
                count += n
        d = max(1, count)
        return {"bce": total_loss / d, "brier": total_brier / d, "mae": total_mae / d}

    best_val = float("inf")
    best_state = None
    best_epoch = 0
    stale = 0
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
        if val_metrics["bce"] < best_val - 1e-7:
            best_val = val_metrics["bce"]
            best_epoch = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            stale = 0
        else:
            stale += 1
            if stale >= args.patience:
                break

    if best_state is None:
        raise RuntimeError("Alice training did not produce a validation checkpoint")
    model.load_state_dict(best_state)
    validation = evaluate(val_loader)
    test = evaluate(test_loader)

    mirror_test = nardeai_to_alice_features(mirror_features(xs_raw[test_idx]))
    model.eval()
    with torch.no_grad():
        logits = model(torch.from_numpy(test_x).to(device))
        mirror_logits = model(torch.from_numpy(mirror_test).to(device))
        symmetry_error = float(torch.mean(torch.abs(torch.sigmoid(logits) +
                                                     torch.sigmoid(mirror_logits) - 1.0)).item())
    train_mean = float(np.mean(probabilities[train_idx]))
    baseline_brier = float(np.mean((test_y - train_mean) ** 2))

    args.output_dir.mkdir(parents=True, exist_ok=True)
    export_alice(model, output)
    manifest = {
        "source_csv": str(args.input.resolve()),
        "seed": args.seed,
        "rows": len(xs),
        "games": len(set(groups.tolist())),
        "train_rows": len(train_idx),
        "validation_rows": len(val_idx),
        "test_rows": len(test_idx),
        "original_train_rows": original_train_rows,
        "effective_train_rows": len(train_x),
        "target": "NardeAI side-to-move equity mapped to p=(equity+1)/2; not calibrated game win probability",
        "teacher": teacher,
        "features": "NardeAI raw 194 converted to Alice legacy binary-overflow 194",
        "architecture": "194-64-64-1",
        "output": "SIGMOID_LOGIT",
        "mirror_augmentation": not args.no_mirror_augmentation,
        "best_epoch": best_epoch,
        "validation": validation,
        "held_out_test": test,
        "test_constant_mean_baseline_brier": baseline_brier,
        "test_beats_constant_mean_baseline": test["brier"] < baseline_brier,
        "held_out_mirror_complement_mae": symmetry_error,
        "split": split,
        "snapshot": output.name,
        "snapshot_format": "COSMOS_NARDE_MLP_V2 / SIGMOID_LOGIT",
    }
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(manifest, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
