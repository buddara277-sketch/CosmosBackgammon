import unittest

from cosmos_mega_teacher.contracts import (
    AnalysisRequest, LegalCandidate, Move, PositionSnapshot, StrategyResult,
)
from cosmos_mega_teacher.dataset import GameMetadata, PositionRecord, TeacherLabel
from cosmos_mega_teacher.dataset_io import DatasetEntry, canonical_json
from cosmos_mega_teacher.label_pipeline import (
    LabelBatch, assess_label_quality, merge_label_batch, run_labeling,
)


def make_entry(position_id="position-1"):
    board = [0] * 24
    board[0] = 15
    board[23] = -15
    game = GameMetadata(
        game_id="game-1", source="generated_test", source_reference="fixture",
        engine_version="rules-test", source_commit="fixture-sha",
        white_player_id="white", black_player_id="black", dice_seed=3,
        result="WHITE_WIN", completed=True,
    )
    analysis = AnalysisRequest(
        position_id=position_id, game_id=game.game_id,
        position=PositionSnapshot(tuple(board), 0, 0), side_to_move="WHITE",
        dice=(1, 2),
        candidates=(
            LegalCandidate("candidate-a", (Move(0, 1, 1),)),
            LegalCandidate("candidate-b", (Move(0, 2, 2),)),
        ),
    )
    record = PositionRecord(
        schema_version=1, record_id=position_id, game_id=game.game_id,
        ply_index=0, analysis=analysis,
    )
    return DatasetEntry(game, record)


class FixedTeacher:
    def __init__(self, name, version, scores=None, diagnostics=None, failure=None):
        self.name, self.version = name, version
        self.scores = scores or {}
        self.diagnostics = diagnostics or {}
        self.failure = failure

    def analyze(self, request):
        if self.failure:
            raise self.failure
        return StrategyResult(self.name, self.version, self.scores, self.diagnostics)


class BatchTeacher:
    name = "batch-teacher"
    version = "v1"

    def __init__(self):
        self.batch_calls = 0
        self.request_count = 0

    def analyze(self, request):
        raise AssertionError("batch-capable teachers must not be invoked one position at a time")

    def analyze_many(self, requests):
        self.batch_calls += 1
        self.request_count += len(requests)
        return [
            StrategyResult(
                self.name, self.version,
                {"candidate-a": 0.8, "candidate-b": 0.2},
                {"batch": "true"},
            )
            for _ in requests
        ]


class LabelPipelineTests(unittest.TestCase):
    def test_batch_capable_teacher_is_called_once_for_all_positions(self):
        teacher = BatchTeacher()
        batch = run_labeling(
            [make_entry("position-1"), make_entry("position-2")],
            [teacher],
            dataset_name="fixture", dataset_version="v1", search_config="depth=3",
        )
        self.assertEqual(teacher.batch_calls, 1)
        self.assertEqual(teacher.request_count, 2)
        self.assertEqual([item.status for item in batch.outcomes], ["scored", "scored"])

    def make_batch(self):
        return run_labeling(
            [make_entry()],
            [
                FixedTeacher("teacher-a", "v1", {"candidate-a": 0.8, "candidate-b": 0.2}),
                FixedTeacher("teacher-b", "v2", {}, {"abstention_reason": "not evaluated"}),
                FixedTeacher("teacher-c", "v1", failure=RuntimeError("engine unavailable")),
            ],
            dataset_name="fixture", dataset_version="v1", search_config="depth=3",
        )

    def test_scored_abstained_and_error_are_distinct(self):
        batch = self.make_batch()
        self.assertEqual([item.status for item in batch.outcomes], ["scored", "abstained", "error"])
        error = next(item for item in batch.outcomes if item.status == "error")
        self.assertEqual(error.error_type, "RuntimeError")
        self.assertEqual(error.scores, ())
        abstained = next(item for item in batch.outcomes if item.status == "abstained")
        self.assertEqual(abstained.scores, ())

    def test_batch_jsonl_round_trip_is_deterministic(self):
        batch = self.make_batch()
        encoded = batch.to_jsonl()
        decoded = LabelBatch.from_jsonl(encoded)
        self.assertEqual(decoded, batch)
        self.assertEqual(decoded.to_jsonl(), encoded)

    def test_merge_preserves_all_outcome_states(self):
        batch = self.make_batch()
        merged = merge_label_batch([make_entry()], batch)
        labels = {label.teacher_name: label for label in merged[0].position.teacher_labels}
        self.assertEqual(labels["teacher-a"].status, "scored")
        self.assertEqual(labels["teacher-b"].status, "abstained")
        self.assertEqual(labels["teacher-c"].status, "error")
        self.assertEqual(labels["teacher-c"].error_type, "RuntimeError")

    def test_merge_is_pure_and_rejects_reapplication(self):
        source = make_entry()
        batch = self.make_batch()
        first = merge_label_batch([source], batch)
        self.assertEqual(source.position.teacher_labels, ())
        with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
            merge_label_batch(first, batch)

    def test_merge_rejects_changed_source_dataset(self):
        batch = self.make_batch()
        changed = make_entry()
        changed_game = GameMetadata(
            game_id="game-1", source="generated_test", source_reference="changed",
            engine_version="rules-test", source_commit="fixture-sha",
            white_player_id="white", black_player_id="black", dice_seed=3,
            result="WHITE_WIN", completed=True,
        )
        with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
            merge_label_batch([DatasetEntry(changed_game, changed.position)], batch)

    def test_merge_rejects_existing_teacher_version(self):
        source = make_entry()
        existing = TeacherLabel(
            "teacher-a", "v1", (("candidate-a", 0.1),), "old-config",
        )
        position = PositionRecord(
            1, source.position.record_id, source.position.game_id, 0,
            source.position.analysis, (existing,),
        )
        labeled_source = DatasetEntry(source.game, position)
        batch = run_labeling(
            [labeled_source], [FixedTeacher("teacher-a", "v1", {"candidate-a": 0.8})],
            dataset_name="fixture", dataset_version="v1", search_config="depth=3",
        )
        with self.assertRaisesRegex(ValueError, "overwrite"):
            merge_label_batch([labeled_source], batch)

    def test_quality_report_does_not_auto_accept(self):
        report = assess_label_quality(
            self.make_batch(), minimum_scored_fraction=0.3, maximum_error_fraction=0.4,
        )
        self.assertEqual((report.scored, report.abstained, report.errors), (1, 1, 1))
        self.assertTrue(report.passes_review_gates)
        self.assertAlmostEqual(report.candidate_score_coverage, 2 / 6)

    def test_invalid_candidate_reference_becomes_auditable_error(self):
        batch = run_labeling(
            [make_entry()], [FixedTeacher("bad", "v1", {"unknown": 0.5})],
            dataset_name="fixture", dataset_version="v1", search_config="depth=1",
        )
        self.assertEqual(batch.outcomes[0].status, "error")
        self.assertEqual(batch.outcomes[0].error_type, "ValueError")

    def test_label_batch_rejects_duplicate_outcomes(self):
        batch = self.make_batch()
        with self.assertRaisesRegex(ValueError, "duplicate"):
            LabelBatch(
                batch.dataset_name, batch.dataset_version, batch.dataset_sha256,
                batch.search_config, batch.teachers,
                batch.outcomes + (batch.outcomes[0],),
            )

    def test_label_batch_rejects_incomplete_coverage(self):
        batch = self.make_batch()
        incomplete = LabelBatch(
            batch.dataset_name, batch.dataset_version, batch.dataset_sha256,
            batch.search_config, batch.teachers, batch.outcomes[:-1],
        )
        with self.assertRaisesRegex(ValueError, "coverage"):
            merge_label_batch([make_entry()], incomplete)

    def test_label_batch_reader_rejects_duplicate_json_keys(self):
        batch = self.make_batch()
        encoded = batch.to_jsonl().replace('"record_type":"header"', '"record_type":"header","record_type":"header"', 1)
        with self.assertRaisesRegex(ValueError, "duplicate JSON key"):
            LabelBatch.from_jsonl(encoded)

    def test_fingerprint_is_independent_of_teacher_run(self):
        batch = self.make_batch()
        self.assertEqual(batch.dataset_sha256, run_labeling(
            [make_entry()], [FixedTeacher("teacher-a", "v1", {"candidate-a": 0.8})],
            dataset_name="fixture", dataset_version="v1", search_config="depth=9",
        ).dataset_sha256)


if __name__ == "__main__":
    unittest.main()
