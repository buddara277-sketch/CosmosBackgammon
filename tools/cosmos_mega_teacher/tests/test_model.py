import importlib.util
import unittest

from cosmos_mega_teacher.feature_encoding import FEATURE_COUNT
from cosmos_mega_teacher.model import build_model, pairwise_logistic_loss_torch
from cosmos_mega_teacher.training_plan import TrainingRunConfig


@unittest.skipUnless(importlib.util.find_spec("torch"), "optional PyTorch dependency is not installed")
class PairwiseModelTests(unittest.TestCase):
    def test_shared_scorer_returns_one_score_per_candidate(self):
        import torch

        model = build_model(TrainingRunConfig(hidden_layers=(16, 8)), seed=123)
        scores = model(torch.zeros((5, FEATURE_COUNT), dtype=torch.float32))
        self.assertEqual(tuple(scores.shape), (5,))

    def test_pairwise_loss_prefers_larger_preferred_score(self):
        import torch

        good = pairwise_logistic_loss_torch(torch.tensor([2.0]), torch.tensor([-1.0]))
        bad = pairwise_logistic_loss_torch(torch.tensor([-1.0]), torch.tensor([2.0]))
        self.assertLess(float(good), float(bad))

    def test_rejects_wrong_feature_width(self):
        import torch

        model = build_model(TrainingRunConfig(hidden_layers=(8,)), seed=1)
        with self.assertRaisesRegex(ValueError, "expected a"):
            model(torch.zeros((2, FEATURE_COUNT - 1)))


if __name__ == "__main__":
    unittest.main()
