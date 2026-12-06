"""Versioned, deterministic state-action feature encoding for Mega Teacher.

The encoder describes a candidate using the immutable position, dice and full
move sequence. It does not generate, validate or apply game moves; Rules.kt
remains the only authority for legality and game transitions.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from typing import Sequence

from .contracts import PositionSnapshot
from .training_data import PairwisePreference, TrainingDataBundle

FEATURE_SCHEMA = "cosmos-mega-teacher-state-action"
FEATURE_SCHEMA_VERSION = 1
MAX_TURN_MOVES = 4
POSITION_FEATURES = 58
FEATURES_PER_MOVE = 56
FEATURE_COUNT = POSITION_FEATURES + MAX_TURN_MOVES * FEATURES_PER_MOVE


@dataclass(frozen=True, slots=True)
class EncodedPreference:
    position_id: str
    game_id: str
    split: str
    preferred_features: tuple[float, ...]
    other_features: tuple[float, ...]
    score_margin: float
    schema: str = FEATURE_SCHEMA
    schema_version: int = FEATURE_SCHEMA_VERSION

    def __post_init__(self) -> None:
        if len(self.preferred_features) != FEATURE_COUNT or len(self.other_features) != FEATURE_COUNT:
            raise ValueError(f"each state-action vector must contain exactly {FEATURE_COUNT} features")
        if self.schema != FEATURE_SCHEMA or self.schema_version != FEATURE_SCHEMA_VERSION:
            raise ValueError("unsupported feature schema")


def encode_candidate(
    position: PositionSnapshot,
    side_to_move: str,
    dice: Sequence[int],
    head_moves: int,
    allow_two_from_head: bool,
    moves: Sequence[tuple[int, int, int]],
) -> tuple[float, ...]:
    """Encode one complete legal candidate from the mover's relative perspective."""
    if side_to_move not in ("WHITE", "BLACK"):
        raise ValueError("side_to_move must be WHITE or BLACK")
    dice = tuple(dice)
    if len(dice) not in (2, 4) or any(type(die) is not int or not 1 <= die <= 6 for die in dice):
        raise ValueError("dice must contain two valid values or four values for doubles")
    if len(dice) == 4 and len(set(dice)) != 1:
        raise ValueError("four dice values must represent a double")
    if type(head_moves) is not int or not 0 <= head_moves <= 2:
        raise ValueError("head_moves must be in [0, 2]")
    if not isinstance(allow_two_from_head, bool):
        raise TypeError("allow_two_from_head must be bool")
    if not moves or len(moves) > MAX_TURN_MOVES or len(moves) > len(dice):
        raise ValueError("candidate must contain between one and four moves, bounded by the dice count")

    sign = 1 if side_to_move == "WHITE" else -1
    head = 0 if side_to_move == "WHITE" else 12
    own = [0.0] * 24
    opponent = [0.0] * 24
    for absolute_point, value in enumerate(position.board):
        relative_point = (absolute_point - head) % 24
        own[relative_point] = max(value * sign, 0) / 15.0
        opponent[relative_point] = max(-value * sign, 0) / 15.0

    features = own + opponent
    own_off = position.white_off if side_to_move == "WHITE" else position.black_off
    opponent_off = position.black_off if side_to_move == "WHITE" else position.white_off
    features.extend((own_off / 15.0, opponent_off / 15.0))

    dice_counts = Counter(dice)
    features.extend(dice_counts[die] / 4.0 for die in range(1, 7))
    features.extend((head_moves / 2.0, 1.0 if allow_two_from_head else 0.0))

    available_dice = Counter(dice)
    for move in moves:
        if len(move) != 3:
            raise ValueError("each move must be a (from_point, to_point, die) triple")
        from_point, to_point, die = move
        if type(from_point) is not int or not 0 <= from_point < 24:
            raise ValueError("move from_point must be in [0, 23]")
        if type(to_point) is not int or not 0 <= to_point <= 24:
            raise ValueError("move to_point must be in [0, 24]")
        if type(die) is not int or not 1 <= die <= 6:
            raise ValueError("move die must be in [1, 6]")
        if available_dice[die] <= 0:
            raise ValueError("candidate uses a die not present in the roll")
        available_dice[die] -= 1

        from_features = [0.0] * 24
        from_features[(from_point - head) % 24] = 1.0
        to_features = [0.0] * 25
        relative_to = 24 if to_point == 24 else (to_point - head) % 24
        to_features[relative_to] = 1.0
        die_features = [0.0] * 6
        die_features[die - 1] = 1.0
        features.extend(from_features + to_features + die_features + [1.0])

    for _ in range(MAX_TURN_MOVES - len(moves)):
        features.extend([0.0] * FEATURES_PER_MOVE)

    if len(features) != FEATURE_COUNT:
        raise AssertionError("internal feature layout length mismatch")
    return tuple(features)


def encode_preference(example: PairwisePreference) -> EncodedPreference:
    position = PositionSnapshot(example.board, example.white_off, example.black_off)
    common = (
        position,
        example.side_to_move,
        example.dice,
        example.head_moves,
        example.allow_two_from_head,
    )
    preferred = encode_candidate(*common, example.preferred_moves)
    other = encode_candidate(*common, example.other_moves)
    return EncodedPreference(
        position_id=example.position_id,
        game_id=example.game_id,
        split=example.split,
        preferred_features=preferred,
        other_features=other,
        score_margin=example.score_margin,
    )


def encode_training_bundle(bundle: TrainingDataBundle) -> tuple[EncodedPreference, ...]:
    """Encode all prepared examples in their existing deterministic order."""
    return tuple(encode_preference(example) for example in bundle.examples)
