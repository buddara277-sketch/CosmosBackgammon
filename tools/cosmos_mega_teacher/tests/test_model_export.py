import unittest

from cosmos_mega_teacher.model_export import serialize_dense_layers


class ModelExportTests(unittest.TestCase):
    def setUp(self):
        self.digest = "a" * 64
        self.layers = [
            ([[1.0] + [0.0] * 281, [0.0, 1.0] + [0.0] * 280], [0.25, -0.5]),
            ([[2.0, -1.0]], [0.125]),
        ]

    def test_serializes_deterministic_row_major_layers(self):
        content = serialize_dense_layers(
            self.layers,
            plan_id=self.digest,
            training_data_sha256="b" * 64,
            checkpoint_sha256="c" * 64,
        )
        self.assertTrue(content.startswith("COSMOS_MEGA_TEACHER_MLP_V1\n"))
        self.assertIn("FEATURE_COUNT=282\n", content)
        self.assertIn("LAYER=282,2\n", content)
        self.assertTrue(content.endswith("W=2,-1\nB=0.125\n"))
        self.assertEqual(
            content,
            serialize_dense_layers(
                self.layers,
                plan_id=self.digest,
                training_data_sha256="b" * 64,
                checkpoint_sha256="c" * 64,
            ),
        )

    def test_rejects_non_sha256_provenance(self):
        with self.assertRaises(ValueError):
            serialize_dense_layers(
                [([[0.0] * 282], [0.0])],
                plan_id="bad",
                training_data_sha256="b" * 64,
                checkpoint_sha256="c" * 64,
            )

    def test_rejects_wrong_input_width(self):
        with self.assertRaises(ValueError):
            serialize_dense_layers(
                [([[0.0, 1.0]], [0.0])],
                plan_id=self.digest,
                training_data_sha256="b" * 64,
                checkpoint_sha256="c" * 64,
            )

    def test_rejects_non_finite_weights(self):
        with self.assertRaises(ValueError):
            serialize_dense_layers(
                [([[float("nan")] * 282], [0.0])],
                plan_id=self.digest,
                training_data_sha256="b" * 64,
                checkpoint_sha256="c" * 64,
            )

    def test_requires_scalar_output(self):
        with self.assertRaises(ValueError):
            serialize_dense_layers(
                [([[0.0] * 282, [1.0] * 282], [0.0, 0.0])],
                plan_id=self.digest,
                training_data_sha256="b" * 64,
                checkpoint_sha256="c" * 64,
            )


if __name__ == "__main__":
    unittest.main()
