"""Deterministic JSONL persistence for provenance-aware Mega Teacher datasets.

The module is deliberately file-format-only: it does not generate moves,
validate game rules, train models, or start tournaments.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from typing import Iterable, Iterator, TextIO

from .contracts import AnalysisRequest, LegalCandidate, Move, PositionSnapshot
from .dataset import GameMetadata, PositionRecord, TeacherLabel


@dataclass(frozen=True, slots=True)
class DatasetEntry:
    game: GameMetadata
    position: PositionRecord

    def __post_init__(self) -> None:
        if self.game.game_id != self.position.game_id:
            raise ValueError("dataset entry game_id must match position game_id")


def _entry_to_dict(entry: DatasetEntry) -> dict:
    analysis = entry.position.analysis
    return {
        "schema": "cosmos-mega-teacher-jsonl",
        "schema_version": 1,
        "game": {
            "game_id": entry.game.game_id,
            "source": entry.game.source,
            "source_reference": entry.game.source_reference,
            "engine_version": entry.game.engine_version,
            "source_commit": entry.game.source_commit,
            "white_player_id": entry.game.white_player_id,
            "black_player_id": entry.game.black_player_id,
            "dice_seed": entry.game.dice_seed,
            "result": entry.game.result,
            "completed": entry.game.completed,
            "white_checkpoint_sha256": entry.game.white_checkpoint_sha256,
            "black_checkpoint_sha256": entry.game.black_checkpoint_sha256,
        },
        "position": {
            "schema_version": entry.position.schema_version,
            "record_id": entry.position.record_id,
            "game_id": entry.position.game_id,
            "ply_index": entry.position.ply_index,
            "analysis": {
                "position_id": analysis.position_id,
                "game_id": analysis.game_id,
                "board": list(analysis.position.board),
                "white_off": analysis.position.white_off,
                "black_off": analysis.position.black_off,
                "side_to_move": analysis.side_to_move,
                "dice": list(analysis.dice),
                "seed": analysis.seed,
                "head_moves": analysis.head_moves,
                "allow_two_from_head": analysis.allow_two_from_head,
                "candidates": [
                    {
                        "candidate_id": candidate.candidate_id,
                        "moves": [
                            {
                                "from_point": move.from_point,
                                "to_point": move.to_point,
                                "die": move.die,
                            }
                            for move in candidate.moves
                        ],
                    }
                    for candidate in analysis.candidates
                ],
            },
            "teacher_labels": [
                {
                    "teacher_name": label.teacher_name,
                    "teacher_version": label.teacher_version,
                    "scores": [[candidate_id, score] for candidate_id, score in label.scores],
                    "search_config": label.search_config,
                    "diagnostics": [[key, value] for key, value in label.diagnostics],
                    "status": label.status,
                    "error_type": label.error_type,
                }
                for label in entry.position.teacher_labels
            ],
        },
    }


def _entry_from_dict(data: dict) -> DatasetEntry:
    if data.get("schema") != "cosmos-mega-teacher-jsonl" or data.get("schema_version") != 1:
        raise ValueError("unsupported dataset JSONL schema")
    game_data = data["game"]
    position_data = data["position"]
    analysis_data = position_data["analysis"]

    game = GameMetadata(**game_data)
    analysis = AnalysisRequest(
        position_id=analysis_data["position_id"],
        game_id=analysis_data["game_id"],
        position=PositionSnapshot(
            tuple(analysis_data["board"]),
            analysis_data["white_off"],
            analysis_data["black_off"],
        ),
        side_to_move=analysis_data["side_to_move"],
        dice=tuple(analysis_data["dice"]),
        candidates=tuple(
            LegalCandidate(
                candidate["candidate_id"],
                tuple(
                    Move(move["from_point"], move["to_point"], move["die"])
                    for move in candidate["moves"]
                ),
            )
            for candidate in analysis_data["candidates"]
        ),
        seed=analysis_data["seed"],
        head_moves=analysis_data["head_moves"],
        allow_two_from_head=analysis_data["allow_two_from_head"],
    )
    labels = tuple(
        TeacherLabel(
            teacher_name=item["teacher_name"],
            teacher_version=item["teacher_version"],
            scores=tuple((pair[0], pair[1]) for pair in item["scores"]),
            search_config=item["search_config"],
            diagnostics=tuple((pair[0], pair[1]) for pair in item["diagnostics"]),
            status=item.get("status", "scored"),
            error_type=item.get("error_type"),
        )
        for item in position_data["teacher_labels"]
    )
    position = PositionRecord(
        schema_version=position_data["schema_version"],
        record_id=position_data["record_id"],
        game_id=position_data["game_id"],
        ply_index=position_data["ply_index"],
        analysis=analysis,
        teacher_labels=labels,
    )
    return DatasetEntry(game=game, position=position)


def canonical_json(entry: DatasetEntry) -> str:
    """Return one deterministic JSON object without the trailing JSONL newline."""
    return json.dumps(
        _entry_to_dict(entry),
        ensure_ascii=False,
        allow_nan=False,
        sort_keys=True,
        separators=(",", ":"),
    )


def write_jsonl(entries: Iterable[DatasetEntry], stream: TextIO) -> int:
    """Write canonical JSONL records; return the number of records written."""
    count = 0
    for entry in entries:
        stream.write(canonical_json(entry))
        stream.write("\n")
        count += 1
    return count


def _reject_duplicate_keys(pairs: list[tuple[str, object]]) -> dict:
    """Reject ambiguous JSON objects instead of silently keeping the last key."""
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON object key: {key}")
        result[key] = value
    return result


def _reject_non_finite_constant(value: str):
    raise ValueError(f"non-finite JSON number is not permitted: {value}")


def iter_jsonl(stream: TextIO) -> Iterator[DatasetEntry]:
    """Read and validate strict JSONL records, reporting the exact failing line."""
    for line_number, line in enumerate(stream, start=1):
        if not line.strip():
            raise ValueError(f"blank JSONL record at line {line_number}")
        try:
            payload = json.loads(
                line,
                object_pairs_hook=_reject_duplicate_keys,
                parse_constant=_reject_non_finite_constant,
            )
            yield _entry_from_dict(payload)
        except (KeyError, TypeError, ValueError, json.JSONDecodeError) as error:
            raise ValueError(f"invalid dataset JSONL at line {line_number}: {error}") from error


def dataset_sha256(content: str) -> str:
    """Hash the exact UTF-8 dataset bytes, including line endings."""
    return hashlib.sha256(content.encode("utf-8")).hexdigest()
