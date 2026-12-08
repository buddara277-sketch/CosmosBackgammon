#!/usr/bin/env python3
"""Diagnose whether the pinned NardeAI teacher prefers home stacking over rear-checker progress.

This is an offline diagnostic only. It does not train models or modify checkpoints.
It reads the same pre-roll 194-feature CSV consumed by label_dataset_search.py,
reconstructs NardeAI GameState objects, and evaluates legal full-turn alternatives.

For each sampled position/roll it records:
  * the NardeAI 1-ply afterstate ordering used for top-k pruning;
  * the actual depth=2 BatchedExpectiminimax scores for candidates inside top-k;
  * optionally, depth=2 scores for candidates excluded by root top-k (--audit-pruned);
  * progress, rear-checker, home-point, and stacking deltas for every move;
  * whether the teacher's selected move builds a home tower without advancing
    the furthest-back checker.

The pinned NardeAI internals are intentionally used to match the labeller's
search implementation. Run against the same checkout/commit and checkpoint
used to label the student dataset.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import sys
from pathlib import Path
from typing import Any

import numpy as np


N_FEATURES = 194


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--nardeai-root", required=True, type=Path)
    p.add_argument("--checkpoint", required=True, type=Path)
    p.add_argument("--input", required=True, type=Path,
                   help="Pre-roll CSV produced by NardeAiStudentDatasetExporterTest")
    p.add_argument("--output-dir", required=True, type=Path)
    p.add_argument("--depth", type=int, choices=(1, 2), default=2,
                   help="Must match the teacher used for labelling; 2 is the 3-ply gen3 setup")
    p.add_argument("--top-k", type=int, default=3)
    p.add_argument("--max-positions", type=int, default=8)
    p.add_argument("--rolls-per-position", type=int, default=3,
                   help="Number of dice outcomes sampled per position; 21 means every outcome")
    p.add_argument("--audit-pruned", action="store_true",
                   help="Also search root candidates excluded by top-k; slower, but tests pruning directly")
    p.add_argument("--mirror", action="store_true",
                   help="Repeat every sampled case with the exact half-board/colour mirror")
    p.add_argument("--seed", type=int, default=20261209)
    return p.parse_args()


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


def board_metrics(points: tuple[int, ...], off_me: int) -> dict[str, int]:
    mine = [max(0, n) for n in points]
    occupied = [i for i, n in enumerate(mine) if n]
    rear = max(occupied) if occupied else -1
    home_made = sum(1 for i in range(6) if mine[i] >= 2)
    home_excess = sum(max(0, mine[i] - 2) for i in range(6))
    all_made = sum(1 for n in mine if n >= 2)
    all_excess = sum(max(0, n - 2) for n in mine)
    return {
        "pip": sum((i + 1) * n for i, n in enumerate(mine)),
        "rear_index": rear,
        "rear_count": mine[rear] if rear >= 0 else 0,
        "home_checkers": sum(mine[:6]),
        "home_made_points": home_made,
        "home_stack_excess": home_excess,
        "made_points": all_made,
        "stack_excess": all_excess,
        "occupied_points": len(occupied),
        "off": off_me,
    }


def move_notation(move: Any) -> str:
    if not move.subs:
        return "PASS"
    parts = []
    for frm, die in move.subs:
        dest = frm - die
        parts.append(f"{frm + 1}>{'OFF' if dest < 0 else dest + 1}(d{die})")
    return ";".join(parts)


def candidate_metrics(before: dict[str, int], after: dict[str, int]) -> dict[str, Any]:
    pip_gain = before["pip"] - after["pip"]
    rear_advance = (
        before["rear_index"] - after["rear_index"]
        if before["rear_index"] >= 0 and after["rear_index"] >= 0 else 0
    )
    home_made_delta = after["home_made_points"] - before["home_made_points"]
    home_stack_delta = after["home_stack_excess"] - before["home_stack_excess"]
    stack_delta = after["stack_excess"] - before["stack_excess"]
    occupied_delta = after["occupied_points"] - before["occupied_points"]
    rear_count_delta = after["rear_count"] - before["rear_count"]
    rear_checker_progress = rear_advance > 0 or rear_count_delta < 0
    return {
        "pip_gain": pip_gain,
        "rear_advance": rear_advance,
        "rear_count_delta": rear_count_delta,
        "rear_checker_progress": rear_checker_progress,
        "home_checkers_delta": after["home_checkers"] - before["home_checkers"],
        "home_made_delta": home_made_delta,
        "home_stack_excess_delta": home_stack_delta,
        "total_stack_excess_delta": stack_delta,
        "occupied_points_delta": occupied_delta,
        "home_tower_without_rear_advance": (
            (home_made_delta > 0 or home_stack_delta > 0) and not rear_checker_progress
        ),
    }


def main() -> int:
    args = parse_args()
    if args.top_k < 1 or args.max_positions < 1 or args.rolls_per_position < 1:
        raise SystemExit("top-k, max-positions and rolls-per-position must be positive")

    root = args.nardeai_root.resolve()
    checkpoint = args.checkpoint.resolve()
    source = args.input.resolve()
    out_dir = args.output_dir.resolve()
    if not (root / "narde" / "__init__.py").is_file():
        raise SystemExit(f"NardeAI package not found under {root}")
    if not checkpoint.is_file() or not source.is_file():
        raise SystemExit("Checkpoint or input CSV does not exist")

    sys.path.insert(0, str(root))
    try:
        from narde.engine import GameState, apply_move, is_terminal, legal_moves
        from narde.engine.dice import ALL_ROLLS
        from narde.engine.game import result
        from narde.agents.rl.agent import load_neural_agent
    except ImportError as exc:
        raise SystemExit(f"Could not import NardeAI: {exc}") from exc

    with source.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if not reader.fieldnames:
            raise SystemExit("Input CSV has no header")
        feature_names = [f"feature_{i}" for i in range(N_FEATURES)]
        missing = [name for name in feature_names if name not in reader.fieldnames]
        if missing:
            raise SystemExit(f"Input CSV is missing feature columns: {missing[:5]}")
        rows = list(reader)

    if not rows:
        raise SystemExit("Input CSV contains no positions")

    rng = random.Random(args.seed)
    chosen_rows = rng.sample(rows, min(args.max_positions, len(rows)))
    dice_pool = list(ALL_ROLLS)
    agent = load_neural_agent(
        checkpoint=str(checkpoint),
        seed=args.seed,
        mode="expecti",
        depth=args.depth,
        top_k=args.top_k,
    )
    search = getattr(agent, "_search", None)
    if args.depth > 1 and (search is None or not callable(getattr(search, "_V", None))):
        raise SystemExit("Pinned NardeAI BatchedExpectiminimax API is unavailable")

    records: list[dict[str, Any]] = []
    cases = 0
    for row_index, row in enumerate(chosen_rows):
        feats = np.asarray([float(row[name]) for name in feature_names], dtype=np.float32)
        if feats.shape != (N_FEATURES,) or not np.isfinite(feats).all():
            raise SystemExit(f"Invalid feature vector in sampled row {row_index}")
        points, off_me, off_opp = decode_position(feats)
        turn_index = max(2, int(row.get("turn") or 2))
        pre_roll = GameState(
            points=points,
            off_me=off_me,
            off_opp=off_opp,
            turn_index=turn_index,
        )
        base_states = [(False, pre_roll)]
        if args.mirror:
            base_states.append((True, pre_roll.flip()))
        rolls = rng.sample(dice_pool, min(args.rolls_per_position, len(dice_pool)))

        for is_mirror, sampled_state in base_states:
            before = board_metrics(sampled_state.points, sampled_state.off_me)
            for pips, probability in rolls:
                rolled = sampled_state.with_dice(pips)
                moves = legal_moves(rolled)
                children = [apply_move(rolled, move) for move in moves]
                # This is exactly the 1-ply ordering used by NeuralAgent / deepsearch.
                base_opponent_equity = agent._child_values(children)
                base_my_equity = [-float(v) for v in base_opponent_equity]
                root_order = sorted(
                    range(len(children)),
                    key=lambda i: base_my_equity[i],
                    reverse=True,
                )
                root_top = set(root_order[: min(args.top_k, len(root_order))])
    
                if search is not None:
                    search._vmemo.clear()
                    search._vcache.clear()
    
                candidate_deep: dict[int, float] = {}
                indices_to_search = (
                    range(len(children)) if args.audit_pruned else sorted(root_top)
                )
                for i in indices_to_search:
                    child = children[i]
                    if is_terminal(child):
                        score = result(child).points / 2.0
                    elif args.depth == 1:
                        # Match NeuralAgent._my_equity_after(): opponent's 21-roll reply.
                        score = float(agent._my_equity_after(child))
                    else:
                        # Child is already from the opponent's perspective.
                        score = -float(search._V(child, args.depth))
                    candidate_deep[i] = score
    
                actual_best = max(root_top, key=lambda i: candidate_deep.get(i, base_my_equity[i]))
                best_progress = max(
                    range(len(children)),
                    key=lambda i: (
                        candidate_metrics(
                            before,
                            board_metrics(children[i].flip().points, children[i].flip().off_me),
                        )["rear_checker_progress"],
                        candidate_metrics(
                            before,
                            board_metrics(children[i].flip().points, children[i].flip().off_me),
                        )["rear_advance"],
                        candidate_metrics(
                            before,
                            board_metrics(children[i].flip().points, children[i].flip().off_me),
                        )["pip_gain"],
                    ),
                )
    
                for i, (move, child) in enumerate(zip(moves, children)):
                    after_self = child.flip()
                    after = board_metrics(after_self.points, after_self.off_me)
                    metrics = candidate_metrics(before, after)
                    records.append({
                        "game_id": row.get("game_id", ""),
                        "turn": row.get("turn", ""),
                        "side": row.get("side", ""),
                        "mirror_case": is_mirror,
                        "dice": "-".join(map(str, pips)),
                        "roll_probability": probability,
                        "move_index": i,
                        "move": move_notation(move),
                        "root_1ply_rank": root_order.index(i) + 1,
                        "in_root_top_k": i in root_top,
                        "root_1ply_equity": base_my_equity[i],
                        "root_depth_search_equity": candidate_deep.get(i, ""),
                        "teacher_selected": i == actual_best,
                        "best_rear_progress_candidate": i == best_progress,
                        **metrics,
                    })
                cases += 1

    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / "nardeai-home-clustering-moves.csv"
    json_path = out_dir / "nardeai-home-clustering-summary.json"
    fields = list(records[0].keys()) if records else []
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(records)

    selected = [r for r in records if r["teacher_selected"]]
    selected_towers = [r for r in selected if r["home_tower_without_rear_advance"]]
    selected_rear = [r for r in selected if r["rear_checker_progress"]]
    topk_excludes_rear = [
        r for r in records
        if r["best_rear_progress_candidate"] and not r["in_root_top_k"]
    ]
    pruned_audit = [
        r for r in records
        if not r["in_root_top_k"] and r["root_depth_search_equity"] != ""
    ]
    audit_wins = [
        r for r in pruned_audit
        if r["root_depth_search_equity"] != ""
        and float(r["root_depth_search_equity"]) > max(
            float(s["root_depth_search_equity"])
            for s in records
            if s["game_id"] == r["game_id"]
            and s["turn"] == r["turn"]
            and s["dice"] == r["dice"]
            and s["mirror_case"] == r["mirror_case"]
            and s["in_root_top_k"]
            and s["root_depth_search_equity"] != ""
        )
    ] if args.audit_pruned else []

    summary = {
        "teacher": "NardeAI NeuralAgent + BatchedExpectiminimax",
        "checkpoint": str(checkpoint),
        "depth": args.depth,
        "plies": args.depth + 1,
        "top_k": args.top_k,
        "audit_pruned": args.audit_pruned,
        "seed": args.seed,
        "sampled_positions": len(chosen_rows),
        "mirror_cases_enabled": args.mirror,
        "position_roll_cases": cases,
        "candidate_moves": len(records),
        "selected_moves": len(selected),
        "selected_home_tower_without_rear_advance": len(selected_towers),
        "selected_moves_with_rear_checker_progress": len(selected_rear),
        "selected_tower_without_rear_advance_rate": (
            len(selected_towers) / len(selected) if selected else 0.0
        ),
        "rear_progress_best_candidate_excluded_by_root_top_k": len(topk_excludes_rear),
        "pruned_candidates_that_outscore_best_top_k_candidate": len(audit_wins),
        "interpretation_note": (
            "Root top-k exclusion alone is not proof that a pruned move is better. "
            "Use --audit-pruned to compare excluded candidates at the same deeper search depth."
        ),
        "moves_csv": str(csv_path),
    }
    json_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    print(f"Moves: {csv_path}")
    print(f"Summary: {json_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
