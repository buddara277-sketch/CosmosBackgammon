"""Deterministic, leakage-safe preparation of pairwise teacher training data.

This module prepares an offline artifact only. It never trains a model, starts a
teacher, generates games, or changes the source dataset.
"""
from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

from .dataset_io import DatasetEntry
from .label_pipeline import dataset_fingerprint
from .dataset import validate_game_splits

_SPLIT_NAMES = ("train", "validation", "test")
_SPLIT_ORDER = {name: index for index, name in enumerate(_SPLIT_NAMES)}


@dataclass(frozen=True, slots=True)
class PairwisePreference:
    """A same-position, same-teacher comparison; no cross-position scale mixing."""

    position_id: str
    game_id: str
    ply_index: int
    split: str
    side_to_move: str
    board: tuple[int, ...]
    white_off: int
    black_off: int
    dice: tuple[int, ...]
    head_moves: int
    allow_two_from_head: bool
    preferred_candidate_id: str
    preferred_moves: tuple[tuple[int, int, int], ...]
    other_candidate_id: str
    other_moves: tuple[tuple[int, int, int], ...]
    score_margin: float

    def __post_init__(self) -> None:
        if not self.position_id or not self.game_id:
            raise ValueError("pairwise preference requires position and game IDs")
        if self.split not in _SPLIT_NAMES:
            raise ValueError("invalid training split")
        if self.preferred_candidate_id == self.other_candidate_id:
            raise ValueError("pairwise candidates must be different")
        if not math.isfinite(self.score_margin) or self.score_margin <= 0.0:
            raise ValueError("score_margin must be finite and positive")
        if not self.preferred_moves or not self.other_moves:
            raise ValueError("pairwise candidates must contain complete move sequences")


@dataclass(frozen=True, slots=True)
class TrainingPreparationReport:
    source_positions: int
    eligible_positions: int
    selected_positions: int
    capped_positions: int
    pairwise_examples: int
    source_games: int
    train_games: int
    validation_games: int
    test_games: int
    excluded_missing_label: int
    excluded_non_scored_label: int
    excluded_search_config: int
    excluded_incomplete_candidate_coverage: int
    excluded_tied_only: int


@dataclass(frozen=True, slots=True)
class TrainingDataBundle:
    dataset_name: str
    dataset_version: str
    source_dataset_sha256: str
    teacher_name: str
    teacher_version: str
    search_config: str
    split_seed: str
    train_ratio: float
    validation_ratio: float
    test_ratio: float
    max_positions_per_game: int | None
    tie_epsilon: float
    game_splits: tuple[tuple[str, str], ...]
    examples: tuple[PairwisePreference, ...]
    report: TrainingPreparationReport
    schema: str = "cosmos-mega-teacher-pairwise-training"
    schema_version: int = 1

    def __post_init__(self) -> None:
        if self.schema != "cosmos-mega-teacher-pairwise-training" or self.schema_version != 1:
            raise ValueError("unsupported training data schema")
        if not self.dataset_name or not self.dataset_version or not self.teacher_name or not self.teacher_version:
            raise ValueError("dataset and teacher provenance is required")
        if len(self.source_dataset_sha256) != 64:
            raise ValueError("source dataset fingerprint must be SHA-256")
        if not self.split_seed or not self.search_config:
            raise ValueError("split seed and search configuration are required")
        if tuple(sorted(self.game_splits)) != self.game_splits:
            raise ValueError("game split assignments must be sorted by game ID")
        game_ids = [game_id for game_id, _ in self.game_splits]
        if len(game_ids) != len(set(game_ids)):
            raise ValueError("game split assignments must contain unique game IDs")
        if any(split not in _SPLIT_NAMES for _, split in self.game_splits):
            raise ValueError("game split assignment contains an invalid split")
        if tuple(sorted(
            self.examples,
            key=lambda item: (
                _SPLIT_ORDER[item.split], item.game_id, item.ply_index,
                item.preferred_candidate_id, item.other_candidate_id,
            ),
        )) != self.examples:
            raise ValueError("training examples must be in deterministic order")
        assignments = dict(self.game_splits)
        if any(assignments.get(item.game_id) != item.split for item in self.examples):
            raise ValueError("example split does not match its game's split")

    def to_jsonl(self) -> str:
        header = {
            "record_type": "manifest",
            "schema": self.schema,
            "schema_version": self.schema_version,
            "dataset_name": self.dataset_name,
            "dataset_version": self.dataset_version,
            "source_dataset_sha256": self.source_dataset_sha256,
            "teacher_name": self.teacher_name,
            "teacher_version": self.teacher_version,
            "search_config": self.search_config,
            "split_seed": self.split_seed,
            "split_ratios": {
                "train": self.train_ratio,
                "validation": self.validation_ratio,
                "test": self.test_ratio,
            },
            "max_positions_per_game": self.max_positions_per_game,
            "tie_epsilon": self.tie_epsilon,
            "game_splits": [
                {"game_id": game_id, "split": split}
                for game_id, split in self.game_splits
            ],
            "report": {
                field: getattr(self.report, field)
                for field in self.report.__dataclass_fields__
            },
            "examples": len(self.examples),
        }
        lines = [
            json.dumps(
                header, ensure_ascii=False, allow_nan=False,
                sort_keys=True, separators=(",", ":"),
            )
        ]
        for item in self.examples:
            payload = {
                "record_type": "pairwise_preference",
                "position_id": item.position_id,
                "game_id": item.game_id,
                "ply_index": item.ply_index,
                "split": item.split,
                "side_to_move": item.side_to_move,
                "board": list(item.board),
                "white_off": item.white_off,
                "black_off": item.black_off,
                "dice": list(item.dice),
                "head_moves": item.head_moves,
                "allow_two_from_head": item.allow_two_from_head,
                "preferred_candidate_id": item.preferred_candidate_id,
                "preferred_moves": [list(move) for move in item.preferred_moves],
                "other_candidate_id": item.other_candidate_id,
                "other_moves": [list(move) for move in item.other_moves],
                "score_margin": item.score_margin,
            }
            lines.append(
                json.dumps(
                    payload, ensure_ascii=False, allow_nan=False,
                    sort_keys=True, separators=(",", ":"),
                )
            )
        return "\n".join(lines) + "\n"

    @property
    def artifact_sha256(self) -> str:
        return hashlib.sha256(self.to_jsonl().encode("utf-8")).hexdigest()


def _allocate_split_counts(game_count: int, ratios: tuple[float, float, float]) -> tuple[int, int, int]:
    if game_count < 3:
        raise ValueError("at least three distinct games are required for train/validation/test splits")
    raw = [game_count * ratio for ratio in ratios]
    counts = [math.floor(value) for value in raw]
    remaining = game_count - sum(counts)
    remainder_order = sorted(
        range(3), key=lambda index: (-(raw[index] - counts[index]), index)
    )
    for index in remainder_order[:remaining]:
        counts[index] += 1
    for empty_index in (index for index, count in enumerate(counts) if count == 0):
        donors = [index for index, count in enumerate(counts) if count > 1]
        if not donors:
            raise ValueError("cannot allocate non-empty train/validation/test splits")
        donor = max(donors, key=lambda index: (counts[index] - raw[index], counts[index], -index))
        counts[donor] -= 1
        counts[empty_index] += 1
    return tuple(counts)


def _split_games(
    game_ids: Iterable[str],
    *,
    seed: str,
    ratios: tuple[float, float, float],
    strata_by_game: dict[str, tuple[str, ...]] | None = None,
) -> tuple[tuple[str, str], ...]:
    unique_ids = sorted(set(game_ids))
    if strata_by_game is None:
        groups = {"all": unique_ids}
    else:
        if set(strata_by_game) != set(unique_ids):
            raise ValueError("strata metadata must cover every game exactly once")
        grouped: dict[tuple[str, ...], list[str]] = {}
        for game_id in unique_ids:
            grouped.setdefault(strata_by_game[game_id], []).append(game_id)
        groups = {repr(key): value for key, value in grouped.items()}

    assignments: list[tuple[str, str]] = []
    for stratum, members in sorted(groups.items()):
        if len(members) >= 3:
            counts = _allocate_split_counts(len(members), ratios)
        elif len(members) == 2:
            digest = hashlib.sha256((seed + "\0" + stratum).encode("utf-8")).hexdigest()
            counts = (1, 1, 0) if int(digest[:8], 16) % 2 == 0 else (1, 0, 1)
        else:
            counts = (len(members), 0, 0)

        ranked = sorted(
            members,
            key=lambda game_id: (
                hashlib.sha256((seed + "\0" + stratum + "\0" + game_id).encode("utf-8")).hexdigest(),
                game_id,
            ),
        )
        offset = 0
        for split, count in zip(_SPLIT_NAMES, counts):
            assignments.extend((game_id, split) for game_id in ranked[offset:offset + count])
            offset += count

    if {split for _, split in assignments} != set(_SPLIT_NAMES):
        # Small or highly fragmented strata may not populate every split.
        # Fall back to a deterministic global split rather than emit an invalid bundle.
        counts = _allocate_split_counts(len(unique_ids), ratios)
        ranked = sorted(
            unique_ids,
            key=lambda game_id: (
                hashlib.sha256((seed + "\0global\0" + game_id).encode("utf-8")).hexdigest(),
                game_id,
            ),
        )
        assignments = []
        offset = 0
        for split, count in zip(_SPLIT_NAMES, counts):
            assignments.extend((game_id, split) for game_id in ranked[offset:offset + count])
            offset += count
    return tuple(sorted(assignments))


def _evenly_spaced(items: list, limit: int) -> list:
    if len(items) <= limit:
        return items
    if limit == 1:
        return [items[len(items) // 2]]
    indexes = [round(index * (len(items) - 1) / (limit - 1)) for index in range(limit)]
    if len(indexes) != len(set(indexes)):
        raise ValueError("position cap produced duplicate deterministic sample indexes")
    return [items[index] for index in indexes]


def prepare_training_data(
    entries: Iterable[DatasetEntry],
    *,
    dataset_name: str,
    dataset_version: str,
    teacher_name: str,
    teacher_version: str,
    search_config: str,
    split_seed: str,
    train_ratio: float = 0.8,
    validation_ratio: float = 0.1,
    test_ratio: float = 0.1,
    max_positions_per_game: int | None = 128,
    tie_epsilon: float = 1e-6,
) -> TrainingDataBundle:
    """Prepare deterministic same-position pairwise preferences from reviewed labels.

    Only one exact teacher/version/search configuration is selected. Every
    included position must have a score for every legal candidate. Tied scores
    create no preference. Splits are assigned by whole game before sampling.
    """
    materialized = tuple(entries)
    if not materialized:
        raise ValueError("cannot prepare training data from an empty dataset")
    required_text = (dataset_name, dataset_version, teacher_name, teacher_version, search_config, split_seed)
    if any(not isinstance(value, str) or not value.strip() for value in required_text):
        raise ValueError("dataset, teacher, search config and split seed fields are required")
    ratios = (train_ratio, validation_ratio, test_ratio)
    if any(not isinstance(value, (int, float)) or not math.isfinite(float(value)) or value <= 0 for value in ratios):
        raise ValueError("all split ratios must be finite and positive")
    if not math.isclose(sum(ratios), 1.0, rel_tol=0.0, abs_tol=1e-9):
        raise ValueError("train/validation/test ratios must sum to 1.0")
    if max_positions_per_game is not None and (
        type(max_positions_per_game) is not int or max_positions_per_game <= 0
    ):
        raise ValueError("max_positions_per_game must be a positive integer or None")
    if not isinstance(tie_epsilon, (int, float)) or not math.isfinite(float(tie_epsilon)) or tie_epsilon < 0:
        raise ValueError("tie_epsilon must be finite and non-negative")

    position_ids = [entry.position.record_id for entry in materialized]
    if len(position_ids) != len(set(position_ids)):
        raise ValueError("source dataset contains duplicate position IDs")
    game_ids = {entry.game.game_id for entry in materialized}
    if any(not entry.game.completed or entry.game.result is None for entry in materialized):
        raise ValueError("training preparation requires completed source games")
    for entry in materialized:
        if entry.game.game_id != entry.position.game_id:
            raise ValueError("position references a different source game")
    game_strata: dict[str, tuple[str, ...]] = {}
    for entry in materialized:
        matchup = tuple(sorted((entry.game.white_player_id, entry.game.black_player_id)))
        previous = game_strata.setdefault(entry.game.game_id, matchup)
        if previous != matchup:
            raise ValueError(f"game {entry.game.game_id} has inconsistent player matchup metadata")
    splits = _split_games(
        game_ids,
        seed=split_seed,
        ratios=tuple(float(x) for x in ratios),
        strata_by_game=game_strata,
    )
    split_by_game = dict(splits)
    validate_game_splits(
        [game for game, split in splits if split == "train"],
        [game for game, split in splits if split == "validation"],
        [game for game, split in splits if split == "test"],
    )

    grouped: dict[str, list[DatasetEntry]] = {game_id: [] for game_id in game_ids}
    for entry in materialized:
        grouped[entry.game.game_id].append(entry)
    for game_id, group in grouped.items():
        group.sort(key=lambda entry: (entry.position.ply_index, entry.position.record_id))
        ply_indexes = [entry.position.ply_index for entry in group]
        if len(ply_indexes) != len(set(ply_indexes)):
            raise ValueError(f"duplicate ply index in game {game_id}")

    eligible: dict[str, list[DatasetEntry]] = {game_id: [] for game_id in game_ids}
    excluded_missing = excluded_status = excluded_config = excluded_coverage = 0
    for game_id, group in grouped.items():
        for entry in group:
            matching = [
                label for label in entry.position.teacher_labels
                if label.teacher_name == teacher_name and label.teacher_version == teacher_version
            ]
            if not matching:
                excluded_missing += 1
                continue
            label = matching[0]
            if label.search_config != search_config:
                excluded_config += 1
                continue
            if label.status != "scored":
                excluded_status += 1
                continue
            candidate_ids = {candidate.candidate_id for candidate in entry.position.analysis.candidates}
            scored_ids = {candidate_id for candidate_id, _ in label.scores}
            if scored_ids != candidate_ids:
                excluded_coverage += 1
                continue
            eligible[game_id].append(entry)

    selected: list[DatasetEntry] = []
    capped_positions = 0
    for game_id in sorted(eligible):
        candidates = eligible[game_id]
        chosen = candidates if max_positions_per_game is None else _evenly_spaced(candidates, max_positions_per_game)
        selected.extend(chosen)
        capped_positions += len(candidates) - len(chosen)

    examples: list[PairwisePreference] = []
    tied_only = 0
    for entry in selected:
        label = next(
            label for label in entry.position.teacher_labels
            if label.teacher_name == teacher_name and label.teacher_version == teacher_version
        )
        scores = dict(label.scores)
        candidates = {
            candidate.candidate_id: candidate
            for candidate in entry.position.analysis.candidates
        }
        position_pairs = 0
        ordered_ids = sorted(candidates)
        for left_index, left_id in enumerate(ordered_ids):
            for right_id in ordered_ids[left_index + 1:]:
                margin = float(scores[left_id]) - float(scores[right_id])
                if abs(margin) <= tie_epsilon:
                    continue
                preferred_id, other_id = (
                    (left_id, right_id) if margin > 0 else (right_id, left_id)
                )
                preferred = candidates[preferred_id]
                other = candidates[other_id]
                examples.append(PairwisePreference(
                    position_id=entry.position.record_id,
                    game_id=entry.game.game_id,
                    ply_index=entry.position.ply_index,
                    split=split_by_game[entry.game.game_id],
                    side_to_move=entry.position.analysis.side_to_move,
                    board=entry.position.analysis.position.board,
                    white_off=entry.position.analysis.position.white_off,
                    black_off=entry.position.analysis.position.black_off,
                    dice=entry.position.analysis.dice,
                    head_moves=entry.position.analysis.head_moves,
                    allow_two_from_head=entry.position.analysis.allow_two_from_head,
                    preferred_candidate_id=preferred_id,
                    preferred_moves=tuple((move.from_point, move.to_point, move.die) for move in preferred.moves),
                    other_candidate_id=other_id,
                    other_moves=tuple((move.from_point, move.to_point, move.die) for move in other.moves),
                    score_margin=abs(margin),
                ))
                position_pairs += 1
        if position_pairs == 0:
            tied_only += 1

    examples.sort(key=lambda item: (
        _SPLIT_ORDER[item.split], item.game_id, item.ply_index,
        item.preferred_candidate_id, item.other_candidate_id,
    ))
    split_example_counts = {split: sum(item.split == split for item in examples) for split in _SPLIT_NAMES}
    if any(split_example_counts[split] == 0 for split in _SPLIT_NAMES):
        raise ValueError("prepared data must contain at least one pairwise example in each split")

    report = TrainingPreparationReport(
        source_positions=len(materialized),
        eligible_positions=sum(len(group) for group in eligible.values()),
        selected_positions=len(selected),
        capped_positions=capped_positions,
        pairwise_examples=len(examples),
        source_games=len(game_ids),
        train_games=sum(split == "train" for _, split in splits),
        validation_games=sum(split == "validation" for _, split in splits),
        test_games=sum(split == "test" for _, split in splits),
        excluded_missing_label=excluded_missing,
        excluded_non_scored_label=excluded_status,
        excluded_search_config=excluded_config,
        excluded_incomplete_candidate_coverage=excluded_coverage,
        excluded_tied_only=tied_only,
    )
    return TrainingDataBundle(
        dataset_name=dataset_name,
        dataset_version=dataset_version,
        source_dataset_sha256=dataset_fingerprint(materialized),
        teacher_name=teacher_name,
        teacher_version=teacher_version,
        search_config=search_config,
        split_seed=split_seed,
        train_ratio=float(train_ratio),
        validation_ratio=float(validation_ratio),
        test_ratio=float(test_ratio),
        max_positions_per_game=max_positions_per_game,
        tie_epsilon=float(tie_epsilon),
        game_splits=splits,
        examples=tuple(examples),
        report=report,
    )


def write_training_bundle(bundle: TrainingDataBundle, destination: str | Path) -> str:
    """Write an immutable JSONL artifact once; refuse to overwrite any existing path."""
    path = Path(destination)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        stream.write(bundle.to_jsonl())
    return bundle.artifact_sha256
