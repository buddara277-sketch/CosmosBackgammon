import io
import os
import unittest

from cosmos_mega_teacher.contracts import (
    AnalysisRequest,
    LegalCandidate,
    Move,
    PositionSnapshot,
)
from cosmos_mega_teacher.dataset import GameMetadata, PositionRecord, TeacherLabel
from cosmos_mega_teacher.dataset_io import (
    DatasetEntry,
    canonical_json,
    dataset_sha256,
    iter_jsonl,
    write_jsonl,
)


def sample_entry():
    board = [0] * 24
    board[0] = 15
    board[23] = -15
    game = GameMetadata(
        game_id="game-42",
        source="tournament",
        source_reference="run-4769",
        engine_version="rules-commit-abc",
        source_commit="abc123",
        white_player_id="Alice64",
        black_player_id="Nova64",
        dice_seed=20261206,
        result="WHITE_WIN",
        completed=True,
        white_checkpoint_sha256="a" * 64,
        black_checkpoint_sha256="b" * 64,
    )
    analysis = AnalysisRequest(
        position_id="game-42-ply-7",
        game_id="game-42",
        position=PositionSnapshot(tuple(board), 0, 0),
        side_to_move="WHITE",
        dice=(2, 5),
        candidates=(
            LegalCandidate("path-a", (Move(0, 2, 2), Move(0, 5, 5))),
            LegalCandidate("path-b", (Move(0, 5, 5), Move(0, 2, 2))),
        ),
        seed=17,
        head_moves=1,
    )
    label = TeacherLabel(
        teacher_name="ExpertSearch",
        teacher_version="kotlin-v1",
        scores=(("path-a", 0.75),),
        search_config="depth=3;budget_ms=120",
        diagnostics=(("nodes", "123"),),
    )
    position = PositionRecord(
        schema_version=1,
        record_id="game-42-ply-7",
        game_id="game-42",
        ply_index=7,
        analysis=analysis,
        teacher_labels=(label,),
    )
    return DatasetEntry(game, position)


class DatasetIOTests(unittest.TestCase):
    def test_round_trip_preserves_entry(self):
        source = sample_entry()
        stream = io.StringIO()
        self.assertEqual(write_jsonl([source], stream), 1)
        stream.seek(0)
        restored = list(iter_jsonl(stream))
        self.assertEqual(restored, [source])

    def test_serialization_is_deterministic(self):
        entry = sample_entry()
        self.assertEqual(canonical_json(entry), canonical_json(entry))
        first = io.StringIO()
        second = io.StringIO()
        write_jsonl([entry], first)
        write_jsonl([entry], second)
        self.assertEqual(first.getvalue(), second.getvalue())

    def test_hash_is_sha256_of_exact_content(self):
        content = canonical_json(sample_entry()) + "\n"
        self.assertEqual(len(dataset_sha256(content)), 64)
        self.assertNotEqual(dataset_sha256(content), dataset_sha256(content.rstrip("\n")))

    def test_reader_rejects_blank_lines(self):
        with self.assertRaisesRegex(ValueError, "line 2"):
            list(iter_jsonl(io.StringIO(canonical_json(sample_entry()) + "\n\n")))

    def test_reader_rejects_unknown_schema(self):
        with self.assertRaisesRegex(ValueError, "unsupported dataset JSONL schema"):
            list(iter_jsonl(io.StringIO('{"schema":"wrong","schema_version":1}\n')))

    def test_entry_rejects_mismatched_game_ids(self):
        entry = sample_entry()
        other_game = GameMetadata(
            game_id="other",
            source="self_play",
            source_reference="selfplay-1",
            engine_version="rules-v1",
            source_commit="abc",
            white_player_id="A",
            black_player_id="B",
            dice_seed=1,
        )
        with self.assertRaises(ValueError):
            DatasetEntry(other_game, entry.position)

    def test_reader_rejects_duplicate_json_object_keys(self):
        line = canonical_json(sample_entry())
        duplicate_key_payload = line.replace(
            '"schema":"cosmos-mega-teacher-jsonl"',
            '"schema":"wrong","schema":"cosmos-mega-teacher-jsonl"',
            1,
        )
        with self.assertRaisesRegex(ValueError, "duplicate JSON object key: schema"):
            list(iter_jsonl(io.StringIO(duplicate_key_payload + "\\n")))

    def test_reader_rejects_non_finite_json_numbers(self):
        line = canonical_json(sample_entry()).replace('"dice_seed":20261206', '"dice_seed":NaN', 1)
        with self.assertRaisesRegex(ValueError, "non-finite JSON number"):
            list(iter_jsonl(io.StringIO(line + "\\n")))

    def test_kotlin_exporter_fixture_round_trips_through_python(self):
        fixture_path = os.environ.get("COSMOS_KOTLIN_JSONL_FIXTURE")
        if not fixture_path:
            self.skipTest("Kotlin exporter fixture is supplied by the CI bridge job")
        with open(fixture_path, encoding="utf-8") as fixture:
            raw_line = fixture.read().rstrip("\n")
        entries = list(iter_jsonl(io.StringIO(raw_line + "\n")))
        self.assertEqual(len(entries), 1)
        entry = entries[0]
        self.assertEqual(entry.game.game_id, "export-contract-test")
        self.assertEqual(entry.game.source, "generated_test")
        self.assertEqual(entry.position.analysis.side_to_move, "WHITE")
        self.assertTrue(
            any(move.to_point == 24
                for candidate in entry.position.analysis.candidates
                for move in candidate.moves),
            "Kotlin borne-off destination 24 must survive Python import",
        )
        self.assertEqual(canonical_json(entry), raw_line)


if __name__ == "__main__":
    unittest.main()
