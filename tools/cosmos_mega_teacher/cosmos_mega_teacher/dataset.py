"""Versioned, provenance-aware records for the Mega Teacher dataset layer.

This module stores research metadata only. It deliberately does not implement
move generation, game rules, training, or tournament execution.
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Iterable, Tuple

from .contracts import AnalysisRequest

GAME_SOURCES = frozenset({"tournament", "self_play", "human", "generated_test"})
GAME_RESULTS = frozenset({"WHITE_WIN", "BLACK_WIN", "DRAW"})
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")


@dataclass(frozen=True, slots=True)
class GameMetadata:
    """Immutable provenance for one complete game."""

    game_id: str
    source: str
    source_reference: str
    engine_version: str
    source_commit: str
    white_player_id: str
    black_player_id: str
    dice_seed: int
    result: str | None = None
    completed: bool = False
    white_checkpoint_sha256: str | None = None
    black_checkpoint_sha256: str | None = None

    def __post_init__(self) -> None:
        required = (
            self.game_id,
            self.source_reference,
            self.engine_version,
            self.source_commit,
            self.white_player_id,
            self.black_player_id,
        )
        if any(not value.strip() for value in required):
            raise ValueError("game provenance fields cannot be empty")
        if self.source not in GAME_SOURCES:
            raise ValueError(f"unsupported game source: {self.source}")
        if not isinstance(self.dice_seed, int) or self.dice_seed < 0:
            raise ValueError("dice_seed must be a non-negative integer")
        if self.result is not None and self.result not in GAME_RESULTS:
            raise ValueError(f"unsupported game result: {self.result}")
        if self.completed and self.result is None:
            raise ValueError("a completed game must have a result")
        if not self.completed and self.result is not None:
            raise ValueError("an incomplete game cannot have a final result")
        for digest in (self.white_checkpoint_sha256, self.black_checkpoint_sha256):
            if digest is not None and not _SHA256_RE.fullmatch(digest):
                raise ValueError("checkpoint hashes must be 64 lowercase hexadecimal characters")


@dataclass(frozen=True, slots=True)
class TeacherLabel:
    """One teacher's outcome for a position.

    A scored label contains candidate scores. Abstentions and errors are stored
    explicitly with no scores; neither is represented by a zero score.
    Different teachers' score scales must not be averaged without calibration.
    """

    teacher_name: str
    teacher_version: str
    scores: Tuple[Tuple[str, float], ...]
    search_config: str
    diagnostics: Tuple[Tuple[str, str], ...] = ()
    status: str = "scored"  # scored | abstained | error
    error_type: str | None = None

    def __post_init__(self) -> None:
        if not self.teacher_name.strip() or not self.teacher_version.strip():
            raise ValueError("teacher identity is required")
        if not self.search_config.strip():
            raise ValueError("search_config is required for label provenance")
        if self.status not in {"scored", "abstained", "error"}:
            raise ValueError("teacher label status must be scored, abstained, or error")
        candidate_ids = [candidate_id for candidate_id, _ in self.scores]
        if any(not candidate_id for candidate_id in candidate_ids):
            raise ValueError("teacher score candidate IDs cannot be empty")
        if len(candidate_ids) != len(set(candidate_ids)):
            raise ValueError("teacher score candidate IDs must be unique")
        for _, score in self.scores:
            if not isinstance(score, (int, float)) or not math.isfinite(float(score)):
                raise ValueError("teacher scores must be finite numbers")
            if not -1.0 <= float(score) <= 1.0:
                raise ValueError("teacher scores must be in [-1, 1]")
        if self.status == "scored" and not self.scores:
            raise ValueError("scored teacher labels must contain at least one candidate score")
        if self.status != "scored" and self.scores:
            raise ValueError("abstained/error teacher labels cannot contain candidate scores")
        if self.status == "error" and not self.error_type:
            raise ValueError("error teacher labels must include error_type")
        if self.status != "error" and self.error_type is not None:
            raise ValueError("only error teacher labels may include error_type")


@dataclass(frozen=True, slots=True)
class PositionRecord:
    """An analysis-ready position linked to its source game."""

    schema_version: int
    record_id: str
    game_id: str
    ply_index: int
    analysis: AnalysisRequest
    teacher_labels: Tuple[TeacherLabel, ...] = ()

    def __post_init__(self) -> None:
        if self.schema_version != 1:
            raise ValueError("unsupported position record schema_version")
        if not self.record_id.strip() or not self.game_id.strip():
            raise ValueError("record_id and game_id are required")
        if not isinstance(self.ply_index, int) or self.ply_index < 0:
            raise ValueError("ply_index must be a non-negative integer")
        if self.analysis.game_id != self.game_id:
            raise ValueError("position record game_id must match analysis game_id")
        if self.analysis.position_id != self.record_id:
            raise ValueError("position record record_id must match analysis position_id")
        valid_candidate_ids = {candidate.candidate_id for candidate in self.analysis.candidates}
        teacher_keys = [(label.teacher_name, label.teacher_version) for label in self.teacher_labels]
        if len(teacher_keys) != len(set(teacher_keys)):
            raise ValueError("teacher labels must have unique teacher name/version pairs")
        for label in self.teacher_labels:
            unknown = {candidate_id for candidate_id, _ in label.scores} - valid_candidate_ids
            if unknown:
                raise ValueError(f"teacher label references unknown candidates: {sorted(unknown)}")


def validate_game_splits(
    train_game_ids: Iterable[str],
    validation_game_ids: Iterable[str],
    test_game_ids: Iterable[str],
) -> None:
    """Reject game-level leakage across dataset partitions."""
    partitions = {
        "train": set(train_game_ids),
        "validation": set(validation_game_ids),
        "test": set(test_game_ids),
    }
    for name, game_ids in partitions.items():
        if any(not isinstance(game_id, str) or not game_id.strip() for game_id in game_ids):
            raise ValueError(f"{name} split contains an empty/invalid game ID")
    names = tuple(partitions)
    for index, left_name in enumerate(names):
        for right_name in names[index + 1:]:
            overlap = partitions[left_name] & partitions[right_name]
            if overlap:
                raise ValueError(
                    f"game-level data leakage between {left_name} and {right_name}: "
                    f"{sorted(overlap)}"
                )
