import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from cosmos_mega_teacher.training_data import prepare_training_data
from cosmos_mega_teacher.training_engine import load_checkpoint, validate_training_inputs
from cosmos_mega_teacher.training_plan import create_training_plan
from test_training_data import make_dataset


def make_bundle():
    return prepare_training_data(
        make_dataset(2),
        dataset_name="fixture",
        dataset_version="v1",
        teacher_name="ExpertSearch",
        teacher_version="v1",
        search_config="depth=3",
        split_seed="fixed-seed",
        max_positions_per_game=None,
    )


class TrainingEnginePreflightTests(unittest.TestCase):
    def test_accepts_matching_plan_and_data_without_executing_training(self):
        bundle = make_bundle()
        plan = create_training_plan(bundle)
        self.assertIsNone(validate_training_inputs(bundle, plan))

    def test_rejects_plan_for_different_artifact(self):
        bundle = make_bundle()
        other = prepare_training_data(
            make_dataset(2),
            dataset_name="fixture",
            dataset_version="v2",
            teacher_name="ExpertSearch",
            teacher_version="v1",
            search_config="depth=3",
            split_seed="fixed-seed",
            max_positions_per_game=None,
        )
        with self.assertRaisesRegex(ValueError, "fingerprint"):
            validate_training_inputs(other, create_training_plan(bundle))

    def test_checkpoint_loader_rejects_wrong_feature_count_before_importing_torch(self):
        import json

        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            checkpoint = root / "model_state.pt"
            checkpoint.write_bytes(b"fixture")
            metadata_path = root / "metadata.json"
            metadata_path.write_text(json.dumps({
                "schema": "cosmos-mega-teacher-checkpoint",
                "schema_version": 1,
                "feature_schema": "cosmos-mega-teacher-state-action",
                "feature_schema_version": 2,
                "feature_count": 282,
            }), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "feature count"):
                load_checkpoint(checkpoint, metadata_path)

    def test_checkpoint_loader_rejects_tampered_weights_before_importing_torch(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            checkpoint = root / "model_state.pt"
            checkpoint.write_bytes(b"not-a-real-checkpoint")
            metadata = {
                "schema": "cosmos-mega-teacher-checkpoint",
                "schema_version": 1,
                "feature_schema": "cosmos-mega-teacher-state-action",
                "feature_schema_version": 2,
                "feature_count": 294,
                "plan_id": "a" * 64,
                "training_data_sha256": "b" * 64,
                "checkpoint_file": "model_state.pt",
                "checkpoint_sha256": hashlib.sha256(b"original").hexdigest(),
            }
            metadata_path = root / "metadata.json"
            metadata_path.write_text(json.dumps(metadata), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                load_checkpoint(checkpoint, metadata_path)


if __name__ == "__main__":
    unittest.main()

# End of offline preflight tests.
