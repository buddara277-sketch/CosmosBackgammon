"""Unit tests for the NardeAI student training transforms.

Run manually with: python -m unittest tools/nardeai_teacher/test_train_models.py
"""

import unittest

import numpy as np

from tools.nardeai_teacher.train_models import is_supported_search_mode, mirror_features


class TeacherSearchModeTests(unittest.TestCase):
    def test_accepts_gen2_and_gen3_search_labels(self):
        self.assertTrue(is_supported_search_mode("expecti_depth1_top6_all21_rolls"))
        self.assertTrue(is_supported_search_mode("expecti_depth2_top3_all21_rolls"))

    def test_rejects_static_or_unknown_search_labels(self):
        self.assertFalse(is_supported_search_mode("static_value_network"))
        self.assertFalse(is_supported_search_mode("expecti_depth3_top3_all21_rolls"))
        self.assertFalse(is_supported_search_mode("expecti_depth2_top3_sampled_rolls"))


class MirrorFeatureTests(unittest.TestCase):
    def test_mirror_is_an_involution(self):
        rng = np.random.default_rng(12864)
        features = rng.random((7, 194), dtype=np.float32)
        twice = mirror_features(mirror_features(features))
        np.testing.assert_array_equal(twice, features)

    def test_mirror_swaps_sides_and_borne_off_counts(self):
        features = np.zeros((1, 194), dtype=np.float32)
        features[0, 3] = 0.5
        features[0, 4 * 8 + 1] = 1.0
        features[0, 192] = 0.2
        features[0, 193] = 0.6

        mirrored = mirror_features(features)
        self.assertEqual(mirrored[0, 12 * 8 + 7], 0.5)
        self.assertEqual(mirrored[0, 16 * 8 + 5], 1.0)
        self.assertEqual(mirrored[0, 192], 0.6)
        self.assertEqual(mirrored[0, 193], 0.2)


if __name__ == "__main__":
    unittest.main()
