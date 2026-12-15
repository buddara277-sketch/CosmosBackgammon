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
FEATURE_SCHEMA_VERSION = 2
MAX_TURN_MOVES = 4
POSITION_FEATURES = 70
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

    # V2 strategic state features are side-symmetric and candidate-conditioned.
    post = list(position.board)
    for from_point, to_point, _die in moves:
        post[from_point] -= sign
        if to_point != 24:
            post[to_point] += sign

    own_head = head
    opponent_head = 12 if side_to_move == "WHITE" else 0
    opponent_sign = -sign

    def absolute_counts(player_sign: int) -> list[int]:
        return [max(value * player_sign, 0) for value in post]

    def relative(values: Sequence[int], player_head: int) -> list[int]:
        return [values[(player_head + progress) % 24] for progress in range(24)]

    own_absolute = absolute_counts(sign)
    opponent_absolute = absolute_counts(opponent_sign)
    own_relative = relative(own_absolute, own_head)
    opponent_relative = relative(opponent_absolute, opponent_head)
    opponent_on_own_track = relative(opponent_absolute, own_head)
    own_on_opponent_track = relative(own_absolute, opponent_head)

    def max_prime(counts: Sequence[int]) -> int:
        best = run = 0
        for count in counts:
            run = run + 1 if count > 0 else 0
            best = max(best, run)
        return best

    def prime_potential(counts: Sequence[int], enemy: Sequence[int]) -> int:
        best = max_prime(counts)
        for source, amount in enumerate(counts):
            if amount <= 0:
                continue
            for distance in range(1, 7):
                target = source + distance
                if target > 23:
                    continue
                # Match StrategicPositionFeatures.kt: no wraparound and no
                # landing on either side's occupied point in long narde.
                if counts[target] != 0 or enemy[target] != 0:
                    continue
                moved = list(counts)
                moved[source] -= 1
                moved[target] += 1
                best = max(best, max_prime(moved))
        return best

    def blocked_behind(own_track: Sequence[int], enemy_track: Sequence[int]) -> int:
        # A six-point prime is linear in a player's direction, never circular.
        trapped = 0
        for progress, amount in enumerate(own_track):
            if amount <= 0:
                continue
            is_trapped = any(
                progress < start and all(enemy_track[start + offset] > 0 for offset in range(6))
                for start in range(19)
            )
            if is_trapped:
                trapped += amount
        return min(15, trapped)

    def accessible_home_entries(target_head: int, target_sign: int,
                                entering_head: int, entering_sign: int) -> int:
        accessible = 0
        for target_home_progress in range(18, 24):
            target = (target_head + target_home_progress) % 24
            # The destination must be empty, not merely empty for the target side.
            if post[target] != 0:
                continue
            target_progress = (target - entering_head) % 24
            if not 1 <= target_progress <= 23:
                continue
            can_enter = any(
                post[(entering_head + source_progress) % 24] * entering_sign > 0
                and 1 <= target_progress - source_progress <= 6
                for source_progress in range(target_progress)
            )
            if can_enter:
                accessible += 1
        return accessible

    features.extend((
        sum(value > 0 for value in own_relative) / 24.0,
        sum(value > 0 for value in opponent_relative) / 24.0,
        sum(max(0, value - 2) for value in own_relative) / 15.0,
        sum(max(0, value - 2) for value in opponent_relative) / 15.0,
        max_prime(own_relative) / 6.0,
        max_prime(opponent_relative) / 6.0,
        prime_potential(own_relative, opponent_on_own_track) / 6.0,
        prime_potential(opponent_relative, own_on_opponent_track) / 6.0,
        accessible_home_entries(own_head, sign, opponent_head, opponent_sign) / 6.0,
        accessible_home_entries(opponent_head, opponent_sign, own_head, sign) / 6.0,
        blocked_behind(own_relative, opponent_on_own_track) / 15.0,
        blocked_behind(opponent_relative, own_on_opponent_track) / 15.0,
    ))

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
