"""Read-only adapter for archived, analysis-ready game logs.

Accepted input is the versioned Cosmos Mega Teacher JSONL interchange format.
This adapter never opens a file for writing and never reconstructs missing
positions, dice, legal moves, or game outcomes.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

from .dataset_io import DatasetEntry, dataset_sha256, iter_jsonl
import io


@dataclass(frozen=True, slots=True)
class GameLogImportReport:
    source_path: str
    source_sha256: str
    entries: int
    games: int
    positions_per_game: tuple[tuple[str, int], ...]


def validate_game_log_entries(entries: Iterable[DatasetEntry]) -> tuple[DatasetEntry, ...]:
    """Validate archive-level completeness and ordering without changing records."""
    materialized = tuple(entries)
    if not materialized:
        raise ValueError("game log contains no position records")

    game_metadata = {}
    seen_record_ids = set()
    last_ply_by_game = {}
    counts = {}

    for entry in materialized:
        game = entry.game
        position = entry.position

        if not game.completed or game.result is None:
            raise ValueError(f"game {game.game_id} is incomplete; incomplete games are not importable")
        if game.game_id in game_metadata and game_metadata[game.game_id] != game:
            raise ValueError(f"conflicting metadata for game {game.game_id}")
        game_metadata[game.game_id] = game

        if position.record_id in seen_record_ids:
            raise ValueError(f"duplicate position record_id: {position.record_id}")
        seen_record_ids.add(position.record_id)

        previous_ply = last_ply_by_game.get(game.game_id)
        if previous_ply is not None and position.ply_index <= previous_ply:
            raise ValueError(
                f"ply_index must increase within game {game.game_id}: "
                f"{position.ply_index} follows {previous_ply}"
            )
        last_ply_by_game[game.game_id] = position.ply_index
        counts[game.game_id] = counts.get(game.game_id, 0) + 1

    return materialized


def read_game_log(path: str | Path) -> tuple[tuple[DatasetEntry, ...], GameLogImportReport]:
    """Read an archived JSONL game log without modifying the source file."""
    source = Path(path)
    if not source.exists():
        raise FileNotFoundError(source)
    if not source.is_file():
        raise ValueError(f"game log path is not a regular file: {source}")

    raw = source.read_bytes()
    try:
        content = raw.decode("utf-8")
    except UnicodeDecodeError as error:
        raise ValueError("game log must be UTF-8 encoded") from error

    parsed = tuple(iter_jsonl(io.StringIO(content)))
    entries = validate_game_log_entries(parsed)
    counts = {}
    for entry in entries:
        counts[entry.game.game_id] = counts.get(entry.game.game_id, 0) + 1

    report = GameLogImportReport(
        source_path=str(source.resolve()),
        source_sha256=dataset_sha256(content),
        entries=len(entries),
        games=len(counts),
        positions_per_game=tuple(sorted(counts.items())),
    )
    return entries, report
