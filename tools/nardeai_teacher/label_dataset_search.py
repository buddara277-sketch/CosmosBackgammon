#!/usr/bin/env python3
"""Label Cosmos positions with NardeAI gen2 using its 2-ply expectiminimax policy.

Input is the Cosmos TeacherDatasetExporter CSV using NardeAI-compatible raw
features. Each row is a pre-roll position. The script reconstructs the canonical
board, enumerates all 21 dice outcomes with their exact probabilities, and
asks NardeAI's NeuralAgent (expecti depth=1, top-k=6) for the value after each
roll. The weighted mean is the teacher's pre-roll side-to-move equity.

This is the published gen2-style 2-ply search baseline, not gen3's deeper search.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import math
import sys
from pathlib import Path

import numpy as np


N_FEATURES = 194


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--nardeai-root", required=True, type=Path)
    p.add_argument("--checkpoint", required=True, type=Path)
    p.add_argument("--input", required=True, type=Path)
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--top-k", type=int, default=6)
    p.add_argument("--batch-rows", type=int, default=1,
                   help="Rows per progress chunk; search itself is evaluated one position at a time")
    p.add_argument("--max-rows", type=int, default=0,
                   help="Optional cap for a pilot run; 0 means all rows")
    p.add_argument("--seed", type=int, default=20261208)
    return p.parse_args()


def decode_count(features: np.ndarray, offset: int) -> int:
    if features[offset + 3] > 1e-6:
        return int(round(3.0 + 2.0 * float(features[offset + 3])))
    if features[offset + 2] >= 0.5:
        return 3
    if features[offset + 1] >= 0.5:
        return 2
    if features[offset] >= 0.5:
        return 1
    return 0


def decode_position(features: np.ndarray):
    points = []
    for i in range(24):
        base = i * 8
        mine = decode_count(features, base)
        opponent = decode_count(features, base + 4)
        if mine and opponent:
            raise ValueError(f"Both colours occupy canonical point {i}")
        points.append(mine - opponent)
    off_me = int(round(float(features[192]) * 15.0))
    off_opp = int(round(float(features[193]) * 15.0))
    if sum(max(0, p) for p in points) + off_me != 15:
        raise ValueError("Current-side checker count does not sum to 15")
    if sum(max(0, -p) for p in points) + off_opp != 15:
        raise ValueError("Opponent checker count does not sum to 15")
    return tuple(points), off_me, off_opp


def main() -> int:
    args = parse_args()
    if args.top_k < 1 or args.batch_rows < 1 or args.max_rows < 0:
        raise SystemExit("top-k and batch-rows must be positive; max-rows cannot be negative")
    root, checkpoint = args.nardeai_root.resolve(), args.checkpoint.resolve()
    source, destination = args.input.resolve(), args.output.resolve()
    if not (root / "narde" / "__init__.py").is_file():
        raise SystemExit(f"NardeAI package not found under {root}")
    if not checkpoint.is_file() or not source.is_file():
        raise SystemExit("Checkpoint or input CSV does not exist")
    if source == destination:
        raise SystemExit("Input and output paths must be different")

    sys.path.insert(0, str(root))
    try:
        from narde.engine import GameState, legal_moves
        from narde.engine.dice import ALL_ROLLS
        from narde.agents.rl.agent import load_neural_agent
    except ImportError as exc:
        raise SystemExit(
            "Could not import NardeAI. Install its RL extras in that Python environment: "
            'pip install -e ".[rl]"'
        ) from exc

    checkpoint_sha256 = sha256_file(checkpoint)
    teacher_source = f"{checkpoint.name}#sha256:{checkpoint_sha256}"

    teacher = load_neural_agent(
        checkpoint=str(checkpoint),
        seed=args.seed,
        mode="expecti",
        depth=1,
        top_k=args.top_k,
    )

    with source.open("r", encoding="utf-8-sig", newline="") as src:
        reader = csv.DictReader(src)
        if not reader.fieldnames:
            raise SystemExit("Input CSV has no header")
        feature_names = [f"feature_{i}" for i in range(N_FEATURES)]
        missing = [name for name in feature_names if name not in reader.fieldnames]
        if missing:
            raise SystemExit(f"Input CSV is missing feature columns: {missing[:5]}")
        if "game_id" not in reader.fieldnames:
            raise SystemExit("Input CSV must contain game_id for leakage-safe training splits")
        output_fields = [name for name in reader.fieldnames if name not in {
            "teacher_equity", "teacher_source", "teacher_encoding",
            "teacher_target_kind", "teacher_search"
        }]
        output_fields += [
            "teacher_equity", "teacher_source", "teacher_encoding",
            "teacher_target_kind", "teacher_search"
        ]

        destination.parent.mkdir(parents=True, exist_ok=True)
        count = 0
        with destination.open("w", encoding="utf-8", newline="") as dst:
            writer = csv.DictWriter(dst, fieldnames=output_fields)
            writer.writeheader()
            for row_number, row in enumerate(reader, start=1):
                if args.max_rows and count >= args.max_rows:
                    break
                try:
                    feats = np.asarray([float(row[name]) for name in feature_names], dtype=np.float32)
                    if feats.shape != (N_FEATURES,) or not np.isfinite(feats).all():
                        raise ValueError("invalid feature vector")
                    points, off_me, off_opp = decode_position(feats)
                    turn = max(2, int(row.get("turn") or 2))
                    state = GameState(
                        points=points,
                        off_me=off_me,
                        off_opp=off_opp,
                        turn_index=turn,
                    )
                    equity = 0.0
                    for pips, probability in ALL_ROLLS:
                        rolled = state.with_dice(pips)
                        moves = legal_moves(rolled)
                        _, roll_value = teacher.select_move_value(rolled, moves)
                        equity += float(probability) * float(roll_value)
                    if not math.isfinite(equity) or not -1.00001 <= equity <= 1.00001:
                        raise ValueError(f"invalid search equity {equity}")
                    equity = max(-1.0, min(1.0, equity))
                except Exception as exc:
                    raise SystemExit(f"Could not label input row {row_number}: {exc}") from exc

                row["target"] = f"{(equity + 1.0) / 2.0:.8f}"
                row["teacher_equity"] = f"{equity:.8f}"
                row["teacher_source"] = teacher_source
                row["teacher_encoding"] = "nardeai_raw_194_v1"
                row["teacher_target_kind"] = "normalized_equity"
                row["teacher_search"] = f"expecti_depth1_top{args.top_k}_all21_rolls"
                writer.writerow(row)
                count += 1
                if count % args.batch_rows == 0:
                    print(f"labelled {count} positions", flush=True)

    print(f"Labelled {count} positions with NardeAI 2-ply expectiminimax.")
    print(f"Teacher checkpoint SHA-256: {checkpoint_sha256}")
    print("target is normalized equity, not calibrated win probability.")
    print(f"Output: {destination}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
