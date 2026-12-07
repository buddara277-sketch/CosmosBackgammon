"""Contract tests for the Alice V2 NardeAI distillation adapter."""
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

from train_alice import AliceValueNet, export_alice, nardeai_to_alice_features
from train_models import mirror_features


class AliceFeatureAdapterTests(unittest.TestCase):
    def test_scaled_overflow_becomes_binary_without_changing_other_features(self):
        raw = np.zeros((1, 194), dtype=np.float32)
        raw[0, 3] = 0.0
        raw[0, 11] = 0.5
        raw[0, 19] = 1.0
        raw[0, 192:] = (0.2, 0.4)
        converted = nardeai_to_alice_features(raw)
        self.assertEqual(converted[0, 3], 0.0)
        self.assertEqual(converted[0, 11], 1.0)
        self.assertEqual(converted[0, 19], 1.0)
        np.testing.assert_array_equal(converted[0, 192:], raw[0, 192:])

    def test_conversion_commutes_with_side_mirror(self):
        rng = np.random.default_rng(64064)
        raw = rng.random((9, 194), dtype=np.float32)
        converted_then_mirrored = mirror_features(nardeai_to_alice_features(raw))
        mirrored_then_converted = nardeai_to_alice_features(mirror_features(raw))
        np.testing.assert_array_equal(converted_then_mirrored, mirrored_then_converted)

    def test_rejects_wrong_shape_and_non_finite_values(self):
        with self.assertRaises(ValueError):
            nardeai_to_alice_features(np.zeros((3, 193), dtype=np.float32))
        bad = np.zeros((1, 194), dtype=np.float32)
        bad[0, 5] = np.nan
        with self.assertRaises(ValueError):
            nardeai_to_alice_features(bad)


class AliceSnapshotContractTests(unittest.TestCase):
    def test_export_matches_alice_v2_parser_layout(self):
        model = AliceValueNet()
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "alice.txt"
            export_alice(model, path)
            lines = path.read_text(encoding="utf-8").strip().splitlines()
        self.assertEqual(lines[:3], ["COSMOS_NARDE_MLP_V2", "64", "SIGMOID_LOGIT"])
        self.assertEqual(len(lines), 3 + 64 + 1 + 64 + 1 + 1 + 1)
        self.assertTrue(all(len(line.split(",")) == 194 for line in lines[3:67]))
        self.assertEqual(len(lines[67].split(",")), 64)
        self.assertTrue(all(len(line.split(",")) == 64 for line in lines[68:132]))
        self.assertEqual(len(lines[132].split(",")), 64)
        self.assertEqual(len(lines[133].split(",")), 64)
        self.assertEqual(len(lines[134].split(",")), 1)
        values = [float(x) for line in lines[3:] for x in line.split(",")]
        self.assertTrue(np.isfinite(np.asarray(values)).all())


if __name__ == "__main__":
    unittest.main()
