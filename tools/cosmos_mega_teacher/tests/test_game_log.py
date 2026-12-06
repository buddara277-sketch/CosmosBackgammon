import tempfile
import unittest
from pathlib import Path

from cosmos_mega_teacher.contracts import (
    AnalysisRequest,
    LegalCandidate,
    Move,
    PositionSnapshot,
)
from cosmos_mega_teacher.dataset import GameMetadata, PositionRecord
from cosmos_mega_teacher.dataset_io import DatasetEntry, write_jsonl
from cosmos_mega_teacher.game_log import read_game_log, validate_game_log_entries


def entry(game_id="game-1", record_id="game-1-ply-1", ply=1, completed=True):
    board = [0] * 24
    board[0] = 15
    board[23] = -15
    game = GameMetadata(
        game_id=game_id,
        source="tournament",
        source_reference="tournament-run-1",
        engine_version="rules-commit-abc",
        source_commit="abc123",
        white_player_id="WhiteBot",
        black_player_id="BlackBot",
        dice_seed=123,
        result="WHITE_WIN" if completed else None,
        completed=completed,
    )
    analysis = AnalysisRequest(
        position_id=record_id,
        game_id=game_id,
        position=PositionSnapshot(tuple(board), 0, 0),
        side_to_move="WHITE",
        dice=(1, 2),
        candidates=(LegalCandidate("path-1", (Move(0, 1, 1),)),),
    )
    position = PositionRecord(
        schema_version=1,
        record_id=record_id,
        game_id=game_id,
        ply_index=ply,
        analysis=analysis,
    )
    return DatasetEntry(game, position)


class GameLogAdapterTests(unittest.TestCase):
    def test_imports_complete_read_only_jsonl_and_reports_hash(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "archive.jsonl"
            original = (entry(), entry(record_id="game-1-ply-3", ply=3))
            with path.open("w", encoding="utf-8", newline="") as stream:
                write_jsonl(original, stream)
            before = path.read_bytes()

            imported, report = read_game_log(path)

            self.assertEqual(imported, original)
            self.assertEqual(path.read_bytes(), before)
            self.assertEqual(report.entries, 2)
            self.assertEqual(report.games, 1)
            self.assertEqual(report.positions_per_game, (("game-1", 2),))
            self.assertEqual(len(report.source_sha256), 64)

    def test_rejects_incomplete_game(self):
        with self.assertRaisesRegex(ValueError, "incomplete"):
            validate_game_log_entries([entry(completed=False)])

    def test_rejects_duplicate_position_ids(self):
        with self.assertRaisesRegex(ValueError, "duplicate position"):
            validate_game_log_entries([entry(), entry(ply=2)])

    def test_rejects_non_increasing_plies(self):
        with self.assertRaisesRegex(ValueError, "ply_index must increase"):
            validate_game_log_entries([
                entry(record_id="g-ply-4", ply=4),
                entry(record_id="g-ply-2", ply=2),
            ])

    def test_rejects_conflicting_game_metadata(self):
        first = entry()
        second = entry(record_id="game-1-ply-2", ply=2)
        changed_game = GameMetadata(
            game_id="game-1",
            source="tournament",
            source_reference="different-run",
            engine_version="rules-commit-abc",
            source_commit="abc123",
            white_player_id="WhiteBot",
            black_player_id="BlackBot",
            dice_seed=123,
            result="WHITE_WIN",
            completed=True,
        )
        conflicting = DatasetEntry(changed_game, second.position)
        with self.assertRaisesRegex(ValueError, "conflicting metadata"):
            validate_game_log_entries([first, conflicting])

    def test_rejects_empty_archive(self):
        with self.assertRaisesRegex(ValueError, "no position records"):
            validate_game_log_entries([])


if __name__ == "__main__":
    unittest.main()
