import unittest

from cosmos_mega_teacher.contracts import (
    AnalysisRequest,
    LegalCandidate,
    Move,
    PositionSnapshot,
)
from cosmos_mega_teacher.dataset import (
    GameMetadata,
    PositionRecord,
    TeacherLabel,
    validate_game_splits,
)


def analysis_request(game_id="game-1", position_id="position-1"):
    board = [0] * 24
    board[0] = 15
    board[23] = -15
    return AnalysisRequest(
        position_id=position_id,
        game_id=game_id,
        position=PositionSnapshot(tuple(board), 0, 0),
        side_to_move="WHITE",
        dice=(2, 5),
        candidates=(
            LegalCandidate("a", (Move(0, 2, 2),)),
            LegalCandidate("b", (Move(0, 5, 5),)),
        ),
    )


class DatasetContractTests(unittest.TestCase):
    def test_game_metadata_requires_complete_result(self):
        with self.assertRaises(ValueError):
            GameMetadata(
                game_id="g1",
                source="tournament",
                source_reference="run-123",
                engine_version="rules-v1",
                source_commit="abc123",
                white_player_id="Alice64",
                black_player_id="Nova64",
                dice_seed=42,
                completed=True,
            )

    def test_game_metadata_validates_checkpoint_hash(self):
        with self.assertRaises(ValueError):
            GameMetadata(
                game_id="g1",
                source="self_play",
                source_reference="selfplay-1",
                engine_version="rules-v1",
                source_commit="abc123",
                white_player_id="Nova64",
                black_player_id="Orion128",
                dice_seed=42,
                white_checkpoint_sha256="not-a-hash",
            )

    def test_position_record_links_analysis_to_source_game(self):
        with self.assertRaises(ValueError):
            PositionRecord(
                schema_version=1,
                record_id="position-1",
                game_id="different-game",
                ply_index=0,
                analysis=analysis_request(),
            )

    def test_teacher_label_must_reference_legal_candidate(self):
        label = TeacherLabel(
            teacher_name="ExpertSearch",
            teacher_version="v1",
            scores=(("unknown", 0.4),),
            search_config="depth=3;budget_ms=120",
        )
        with self.assertRaises(ValueError):
            PositionRecord(
                schema_version=1,
                record_id="position-1",
                game_id="game-1",
                ply_index=4,
                analysis=analysis_request(),
                teacher_labels=(label,),
            )

    def test_partial_teacher_scores_are_valid_abstentions(self):
        label = TeacherLabel(
            teacher_name="ExpertSearch",
            teacher_version="v1",
            scores=(("a", 0.4),),
            search_config="depth=3;budget_ms=120",
        )
        record = PositionRecord(
            schema_version=1,
            record_id="position-1",
            game_id="game-1",
            ply_index=4,
            analysis=analysis_request(),
            teacher_labels=(label,),
        )
        self.assertEqual(record.teacher_labels[0].scores, (("a", 0.4),))

    def test_game_ids_cannot_leak_across_splits(self):
        with self.assertRaises(ValueError):
            validate_game_splits(
                train_game_ids={"game-1", "game-2"},
                validation_game_ids={"game-2"},
                test_game_ids={"game-3"},
            )

    def test_disjoint_game_splits_are_valid(self):
        validate_game_splits(
            train_game_ids={"game-1"},
            validation_game_ids={"game-2"},
            test_game_ids={"game-3"},
        )


if __name__ == "__main__":
    unittest.main()
