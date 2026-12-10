import unittest

from cosmos_mega_teacher.contracts import PositionSnapshot
from cosmos_mega_teacher.feature_encoding import (
    FEATURE_COUNT,
    FEATURES_PER_MOVE,
    POSITION_FEATURES,
    encode_candidate,
    encode_training_bundle,
)
from cosmos_mega_teacher.training_data import prepare_training_data
from test_training_data import make_dataset


class FeatureEncodingTests(unittest.TestCase):
    def test_feature_layout_is_fixed_and_candidate_specific(self):
        bundle = prepare_training_data(
            make_dataset(1),
            dataset_name="fixture",
            dataset_version="v1",
            teacher_name="ExpertSearch",
            teacher_version="v1",
            search_config="depth=3",
            split_seed="fixed-seed",
            max_positions_per_game=None,
        )
        encoded = encode_training_bundle(bundle)
        self.assertEqual(len(encoded), len(bundle.examples))
        self.assertEqual(len(encoded[0].preferred_features), FEATURE_COUNT)
        self.assertEqual(len(encoded[0].other_features), FEATURE_COUNT)
        self.assertEqual(FEATURE_COUNT, POSITION_FEATURES + 4 * FEATURES_PER_MOVE)
        self.assertEqual(FEATURE_COUNT, 294)
        self.assertNotEqual(encoded[0].preferred_features, encoded[0].other_features)
        self.assertEqual(encoded[0].score_margin, bundle.examples[0].score_margin)

    def test_white_and_black_use_their_own_head_as_relative_origin(self):
        board = [0] * 24
        board[0] = 15
        board[12] = -15
        position = PositionSnapshot(tuple(board), 0, 0)
        white = encode_candidate(position, "WHITE", (1, 2), 0, False, ((0, 1, 1),))
        black = encode_candidate(position, "BLACK", (1, 2), 0, False, ((12, 13, 1),))
        self.assertEqual(white[:24], black[:24])
        self.assertEqual(white[24:48], black[24:48])
        self.assertEqual(white[58 + 0], 1.0)
        self.assertEqual(black[58 + 0], 1.0)

    def test_v2_features_are_diagonally_mirror_symmetric_for_random_positions(self):
        import random

        rng = random.Random(20261210)
        for sample in range(100):
            board = [0] * 24
            # Construct legal 15-checker positions for both sides.
            for _ in range(15):
                board[rng.randrange(24)] += 1
                board[rng.randrange(24)] -= 1
            white_off = rng.randrange(0, 6)
            black_off = rng.randrange(0, 6)
            # Rebalance checker totals without changing the symmetry test.
            while sum(max(v, 0) for v in board) + white_off != 15:
                if sum(max(v, 0) for v in board) + white_off < 15:
                    board[rng.randrange(24)] += 1
                else:
                    index = next(i for i, v in enumerate(board) if v > 0)
                    board[index] -= 1
            while sum(max(-v, 0) for v in board) + black_off != 15:
                if sum(max(-v, 0) for v in board) + black_off < 15:
                    board[rng.randrange(24)] -= 1
                else:
                    index = next(i for i, v in enumerate(board) if v < 0)
                    board[index] += 1

            white_position = PositionSnapshot(tuple(board), white_off, black_off)
            rotated = tuple(-board[(i + 12) % 24] for i in range(24))
            black_position = PositionSnapshot(rotated, black_off, white_off)
            white = encode_candidate(white_position, "WHITE", (1, 2), 0, False,
                                     ((0, 1, 1),))
            # Rotate the same legal action and swap the perspective.
            black = encode_candidate(black_position, "BLACK", (1, 2), 0, False,
                                     ((12, 13, 1),))
            self.assertEqual(len(white), 294)
            self.assertEqual(white, black, f"mirror mismatch in sample {sample}")

    def test_borne_off_destination_has_dedicated_slot(self):
        board = [0] * 24
        board[23] = 15
        board[11] = -15
        position = PositionSnapshot(tuple(board), 0, 0)
        vector = encode_candidate(position, "WHITE", (6, 1), 0, False, ((23, 24, 1),))
        move_start = POSITION_FEATURES
        to_start = move_start + 24
        self.assertEqual(vector[to_start + 24], 1.0)
        self.assertEqual(sum(vector[to_start:to_start + 25]), 1.0)

    def test_dice_histogram_and_move_die_are_separate(self):
        board = [0] * 24
        board[0] = 15
        board[12] = -15
        vector = encode_candidate(PositionSnapshot(tuple(board), 0, 0), "WHITE",
                                  (3, 3, 3, 3), 1, True, ((0, 3, 3),))
        self.assertEqual(vector[50 + 2], 1.0)
        self.assertEqual(vector[56], 0.5)
        self.assertEqual(vector[57], 1.0)

    def test_rejects_move_that_uses_unrolled_die_or_exceeds_turn_capacity(self):
        board = [0] * 24
        board[0] = 15
        board[12] = -15
        position = PositionSnapshot(tuple(board), 0, 0)
        with self.assertRaisesRegex(ValueError, "not present"):
            encode_candidate(position, "WHITE", (1, 2), 0, False, ((0, 3, 3),))
        with self.assertRaisesRegex(ValueError, "between one and four"):
            encode_candidate(position, "WHITE", (1, 2), 0, False,
                             ((0, 1, 1), (1, 2, 1), (2, 3, 1)))

    def test_bundle_encoding_is_deterministic(self):
        bundle = prepare_training_data(
            make_dataset(2),
            dataset_name="fixture",
            dataset_version="v1",
            teacher_name="ExpertSearch",
            teacher_version="v1",
            search_config="depth=3",
            split_seed="fixed-seed",
            max_positions_per_game=None,
        )
        self.assertEqual(encode_training_bundle(bundle), encode_training_bundle(bundle))


if __name__ == "__main__":
    unittest.main()
