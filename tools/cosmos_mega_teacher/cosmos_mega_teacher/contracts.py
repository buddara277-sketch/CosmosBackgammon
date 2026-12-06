"""Immutable interchange contracts for the Cosmos Mega Teacher lab.

Board convention: 24 absolute points; positive values are White checkers,
negative values are Black checkers. Point numbering is the Cosmos engine's
absolute numbering and is not rotated into a side-to-move perspective here.
All equity values are from the side-to-move perspective.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Tuple


@dataclass(frozen=True, slots=True)
class PositionSnapshot:
    board: Tuple[int, ...]
    white_off: int
    black_off: int

    def __post_init__(self) -> None:
        if len(self.board) != 24:
            raise ValueError("board must contain exactly 24 points")
        if any(not isinstance(value, int) for value in self.board):
            raise TypeError("board point counts must be integers")
        if any(abs(value) > 15 for value in self.board):
            raise ValueError("a point cannot contain more than 15 checkers")
        if not 0 <= self.white_off <= 15 or not 0 <= self.black_off <= 15:
            raise ValueError("borne-off counts must be in [0, 15]")
        if sum(max(value, 0) for value in self.board) + self.white_off != 15:
            raise ValueError("White board + borne-off checker count must equal 15")
        if sum(max(-value, 0) for value in self.board) + self.black_off != 15:
            raise ValueError("Black board + borne-off checker count must equal 15")


@dataclass(frozen=True, slots=True)
class Move:
    from_point: int
    to_point: int
    die: int

    def __post_init__(self) -> None:
        if not 0 <= self.from_point < 24:
            raise ValueError("from_point must be in [0, 23]")
        if not 0 <= self.to_point <= 24:
            raise ValueError("to_point must be in [0, 24]; 24 denotes borne off")
        if not 1 <= self.die <= 6:
            raise ValueError("die must be in [1, 6]")


@dataclass(frozen=True, slots=True)
class LegalCandidate:
    candidate_id: str
    moves: Tuple[Move, ...]

    def __post_init__(self) -> None:
        if not self.candidate_id.strip():
            raise ValueError("candidate_id cannot be empty")
        if not self.moves:
            raise ValueError("candidate must contain at least one move")


@dataclass(frozen=True, slots=True)
class AnalysisRequest:
    position_id: str
    game_id: str
    position: PositionSnapshot
    side_to_move: str
    dice: Tuple[int, ...]
    candidates: Tuple[LegalCandidate, ...]
    seed: int = 0
    head_moves: int = 0
    allow_two_from_head: bool = False

    def __post_init__(self) -> None:
        if not self.position_id or not self.game_id:
            raise ValueError("position_id and game_id are required")
        if self.side_to_move not in ("WHITE", "BLACK"):
            raise ValueError("side_to_move must be WHITE or BLACK")
        if len(self.dice) not in (2, 4) or any(not 1 <= die <= 6 for die in self.dice):
            raise ValueError("dice must contain two values or four values for doubles")
        if len(self.dice) == 4 and len(set(self.dice)) != 1:
            raise ValueError("four dice values must represent a double")
        if not 0 <= self.head_moves <= 2:
            raise ValueError("head_moves must be in [0, 2]")
        if not isinstance(self.allow_two_from_head, bool):
            raise TypeError("allow_two_from_head must be bool")
        if not self.candidates:
            raise ValueError("at least one legal full-turn candidate is required")
        ids = [candidate.candidate_id for candidate in self.candidates]
        if len(ids) != len(set(ids)):
            raise ValueError("candidate_id values must be unique within a request")


@dataclass(frozen=True, slots=True)
class StrategyResult:
    strategy_name: str
    strategy_version: str
    # Candidate equity, from side-to-move perspective; higher is better.
    scores: Mapping[str, float]
    diagnostics: Mapping[str, str]

    def __post_init__(self) -> None:
        if not self.strategy_name or not self.strategy_version:
            raise ValueError("strategy name and version are required")
        for candidate_id, score in self.scores.items():
            if not candidate_id:
                raise ValueError("score candidate IDs cannot be empty")
            if not isinstance(score, (int, float)):
                raise TypeError("candidate scores must be numeric")
            if not -1.0 <= float(score) <= 1.0:
                raise ValueError("candidate equity scores must be in [-1, 1]")
