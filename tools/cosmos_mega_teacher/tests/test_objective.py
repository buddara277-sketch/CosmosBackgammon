import math
import unittest

from cosmos_mega_teacher.objective import (
    mean_pairwise_logistic_loss,
    pairwise_logistic_loss,
    softplus,
)


class PairwiseObjectiveTests(unittest.TestCase):
    def test_preferring_higher_score_has_lower_loss(self):
        self.assertLess(pairwise_logistic_loss(2.0, -1.0), pairwise_logistic_loss(-1.0, 2.0))

    def test_equal_scores_have_log_two_loss(self):
        self.assertAlmostEqual(pairwise_logistic_loss(0.0, 0.0), math.log(2.0))

    def test_softplus_is_stable_for_extreme_values(self):
        self.assertEqual(softplus(1000.0), 1000.0)
        self.assertAlmostEqual(softplus(-1000.0), 0.0)

    def test_mean_requires_pairs(self):
        self.assertAlmostEqual(mean_pairwise_logistic_loss([(1.0, 0.0), (2.0, 0.0)]),
                               (softplus(-1.0) + softplus(-2.0)) / 2)
        with self.assertRaises(ValueError):
            mean_pairwise_logistic_loss([])

    def test_rejects_non_finite_scores(self):
        with self.assertRaises(ValueError):
            pairwise_logistic_loss(float("nan"), 0.0)


if __name__ == "__main__":
    unittest.main()
