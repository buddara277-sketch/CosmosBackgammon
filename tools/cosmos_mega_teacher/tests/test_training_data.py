import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

from cosmos_mega_teacher.contracts import AnalysisRequest, LegalCandidate, Move, PositionSnapshot
from cosmos_mega_teacher.dataset import GameMetadata, PositionRecord, TeacherLabel
from cosmos_mega_teacher.dataset_io import DatasetEntry
from cosmos_mega_teacher.training_data import prepare_training_data, write_training_bundle


def make_entry(game_number, ply, scores=(0.8, 0.2), *, status="scored", search_config="depth=3",
               teacher_name="ExpertSearch", teacher_version="v1", candidate_ids=("a", "b")):
    game_id = f"game-{game_number}"
    board = [0] * 24
    board[0] = 15
    board[23] = -15
    game = GameMetadata(
        game_id=game_id, source="generated_test", source_reference=f"fixture-{game_number}",
        engine_version="rules-test", source_commit="fixture-commit",
        white_player_id="white", black_player_id="black", dice_seed=game_number,
        result="WHITE_WIN", completed=True,
    )
    candidates = (
        LegalCandidate(candidate_ids[0], (Move(0, 1, 1),)),
        LegalCandidate(candidate_ids[1], (Move(0, 2, 2),)),
    )
    analysis = AnalysisRequest(
        position_id=f"{game_id}-ply-{ply}", game_id=game_id,
        position=PositionSnapshot(tuple(board), 0, 0), side_to_move="WHITE",
        dice=(1, 2), candidates=candidates,
    )
    labels = ()
    if status == "scored":
        labels = (TeacherLabel(
            teacher_name, teacher_version, tuple(zip(candidate_ids, scores)), search_config,
        ),)
    elif status == "abstained":
        labels = (TeacherLabel(
            teacher_name, teacher_version, (), search_config,
            diagnostics=(("abstention_reason", "fixture"),), status="abstained",
        ),)
    elif status == "error":
        labels = (TeacherLabel(
            teacher_name, teacher_version, (), search_config,
            diagnostics=(("error", "fixture"),), status="error", error_type="RuntimeError",
        ),)
    record = PositionRecord(1, analysis.position_id, game_id, ply, analysis, labels)
    return DatasetEntry(game, record)


def make_dataset(positions_per_game=2):
    return tuple(
        make_entry(game_number, ply)
        for game_number in range(3)
        for ply in range(positions_per_game)
    )


def prepare(entries, **overrides):
    args = dict(
        dataset_name="fixture", dataset_version="v1",
        teacher_name="ExpertSearch", teacher_version="v1",
        search_config="depth=3", split_seed="fixed-seed",
        max_positions_per_game=None,
    )
    args.update(overrides)
    return prepare_training_data(entries, **args)


class TrainingDataPreparationTests(unittest.TestCase):
    def test_pairwise_artifact_is_deterministic_and_game_split_safe(self):
        entries = make_dataset(1)
        first = prepare(entries)
        second = prepare(entries)
        self.assertEqual(first.to_jsonl(), second.to_jsonl())
        self.assertEqual(first.artifact_sha256, second.artifact_sha256)
        splits = dict(first.game_splits)
        self.assertEqual(set(splits.values()), {"train", "validation", "test"})
        for example in first.examples:
            self.assertEqual(example.split, splits[example.game_id])
            self.assertEqual(len(example.board), 24)
            self.assertEqual(example.white_off, 0)
            self.assertEqual(example.black_off, 0)
            self.assertEqual(example.head_moves, 0)
            self.assertFalse(example.allow_two_from_head)
            self.assertGreater(example.score_margin, 0)
            self.assertEqual(example.preferred_candidate_id, "a")
            self.assertEqual(example.other_candidate_id, "b")
        self.assertEqual(first.report.pairwise_examples, 3)

    def test_split_seed_changes_assignments_but_never_leaks_games(self):
        entries = tuple(make_entry(game_number, 0) for game_number in range(10))
        first = prepare(entries, split_seed="seed-a")
        second = prepare(entries, split_seed="seed-b")
        self.assertNotEqual(first.game_splits, second.game_splits)
        for bundle in (first, second):
            assignment = dict(bundle.game_splits)
            self.assertEqual(len(assignment), 10)
            self.assertTrue(all(assignment[item.game_id] == item.split for item in bundle.examples))

    def test_game_splits_are_stratified_by_unordered_player_matchup(self):
        entries = []
        for game_number in range(6):
            entry = make_entry(game_number, 0)
            if game_number < 3:
                game = replace(entry.game, white_player_id="Bot3", black_player_id="Bot5")
            else:
                game = replace(entry.game, white_player_id="Bot4", black_player_id="Bot5")
            entries.append(DatasetEntry(game, entry.position))

        bundle = prepare(entries)
        assignments = dict(bundle.game_splits)
        for matchup_games in (
            range(3),
            range(3, 6),
        ):
            self.assertEqual(
                {assignments[f"game-{game_number}"] for game_number in matchup_games},
                {"train", "validation", "test"},
            )

    def test_position_cap_balances_long_games_deterministically(self):
        bundle = prepare(make_dataset(5), max_positions_per_game=2)
        self.assertEqual(bundle.report.eligible_positions, 15)
        self.assertEqual(bundle.report.selected_positions, 6)
        self.assertEqual(bundle.report.capped_positions, 9)
        self.assertEqual(bundle.report.pairwise_examples, 6)

    def test_incomplete_candidate_coverage_is_excluded_not_negative(self):
        entries = list(make_dataset(2))
        entry = entries[0]
        partial = TeacherLabel("ExpertSearch", "v1", (("a", 0.8),), "depth=3")
        position = PositionRecord(
            1, entry.position.record_id, entry.position.game_id, entry.position.ply_index,
            entry.position.analysis, (partial,),
        )
        entries[0] = DatasetEntry(entry.game, position)
        bundle = prepare(entries)
        self.assertEqual(bundle.report.excluded_incomplete_candidate_coverage, 1)
        self.assertEqual(bundle.report.eligible_positions, 5)

    def test_abstentions_errors_missing_labels_and_wrong_config_are_excluded(self):
        entries = [
            make_entry(0, 0, status="abstained"),
            make_entry(1, 0, status="error"),
            make_entry(2, 0, search_config="depth=9"),
        ]
        missing = make_entry(2, 1)
        no_label = PositionRecord(
            1, missing.position.record_id, missing.position.game_id, 1,
            missing.position.analysis, (),
        )
        entries.append(DatasetEntry(missing.game, no_label))
        entries.extend(make_entry(game, 2) for game in range(3))
        bundle = prepare(entries)
        self.assertEqual(bundle.report.excluded_non_scored_label, 2)
        self.assertEqual(bundle.report.excluded_search_config, 1)
        self.assertEqual(bundle.report.excluded_missing_label, 1)

    def test_tied_scores_do_not_create_arbitrary_preferences(self):
        entries = list(make_dataset(2))
        entry = entries[0]
        tie = TeacherLabel("ExpertSearch", "v1", (("a", 0.5), ("b", 0.5)), "depth=3")
        position = PositionRecord(
            1, entry.position.record_id, entry.position.game_id, entry.position.ply_index,
            entry.position.analysis, (tie,),
        )
        entries[0] = DatasetEntry(entry.game, position)
        bundle = prepare(entries, tie_epsilon=0.0)
        self.assertEqual(bundle.report.excluded_tied_only, 1)
        self.assertEqual(bundle.report.pairwise_examples, 5)

    def test_different_teacher_or_search_config_cannot_be_mixed(self):
        entries = list(make_dataset(2))
        entry = entries[0]
        label = TeacherLabel("OtherTeacher", "v1", (("a", 0.9), ("b", 0.1)), "depth=3")
        position = PositionRecord(
            1, entry.position.record_id, entry.position.game_id, entry.position.ply_index,
            entry.position.analysis, (label,),
        )
        entries[0] = DatasetEntry(entry.game, position)
        bundle = prepare(entries)
        self.assertEqual(bundle.report.excluded_missing_label, 1)

    def test_rejects_too_few_games_for_three_partitions(self):
        with self.assertRaisesRegex(ValueError, "at least three"):
            prepare(make_dataset(1)[:2])

    def test_rejects_split_ratios_that_do_not_sum_to_one(self):
        with self.assertRaisesRegex(ValueError, "sum to 1.0"):
            prepare(make_dataset(1), train_ratio=0.7, validation_ratio=0.2, test_ratio=0.2)

    def test_artifact_writer_never_overwrites(self):
        bundle = prepare(make_dataset(1))
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "prepared" / "training.jsonl"
            digest = write_training_bundle(bundle, path)
            self.assertEqual(digest, bundle.artifact_sha256)
            self.assertEqual(path.read_text(encoding="utf-8"), bundle.to_jsonl())
            with self.assertRaises(FileExistsError):
                write_training_bundle(bundle, path)


if __name__ == "__main__":
    unittest.main()
