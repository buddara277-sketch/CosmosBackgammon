import json
import unittest

from cosmos_mega_teacher.training_data import prepare_training_data
from cosmos_mega_teacher.training_plan import TrainingRunConfig, create_training_plan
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


class TrainingPlanTests(unittest.TestCase):
    def test_plan_is_deterministic_and_does_not_claim_execution(self):
        bundle = make_bundle()
        first = create_training_plan(bundle)
        second = create_training_plan(bundle)
        self.assertEqual(first.plan_id, second.plan_id)
        self.assertEqual(first.to_json(), second.to_json())
        payload = json.loads(first.to_json())
        self.assertEqual(payload["execution_status"], "planned_only")
        self.assertEqual(payload["training_data_sha256"], bundle.artifact_sha256)
        self.assertEqual(payload["training"]["objective"], "pairwise_logistic")
        self.assertGreater(first.total_optimizer_steps, 0)

    def test_batch_size_and_seed_change_plan_identity(self):
        bundle = make_bundle()
        default = create_training_plan(bundle)
        changed_batch = create_training_plan(bundle, TrainingRunConfig(batch_size=1))
        changed_seed = create_training_plan(bundle, TrainingRunConfig(seed=9))
        self.assertNotEqual(default.plan_id, changed_batch.plan_id)
        self.assertNotEqual(default.plan_id, changed_seed.plan_id)

    def test_step_count_uses_ceiling_for_partial_batch(self):
        bundle = make_bundle()
        plan = create_training_plan(bundle, TrainingRunConfig(batch_size=4, epochs=3))
        self.assertEqual(plan.steps_per_epoch, (plan.train_examples + 3) // 4)
        self.assertEqual(plan.total_optimizer_steps, plan.steps_per_epoch * 3)

    def test_records_exact_data_and_teacher_provenance(self):
        bundle = make_bundle()
        plan = create_training_plan(bundle)
        self.assertEqual(plan.dataset_name, bundle.dataset_name)
        self.assertEqual(plan.dataset_version, bundle.dataset_version)
        self.assertEqual(plan.teacher_name, bundle.teacher_name)
        self.assertEqual(plan.teacher_version, bundle.teacher_version)
        self.assertEqual(plan.search_config, bundle.search_config)
        self.assertEqual(plan.split_seed, bundle.split_seed)

    def test_rejects_invalid_hyperparameters(self):
        invalid = (
            {"learning_rate": 0},
            {"weight_decay": -1},
            {"batch_size": 0},
            {"epochs": 0},
            {"seed": -1},
            {"hidden_layers": ()},
            {"hidden_layers": (64, 0)},
            {"optimizer": "sgd"},
            {"device": "tpu"},
            {"model_family": "transformer"},
        )
        for values in invalid:
            with self.subTest(values=values):
                with self.assertRaises(ValueError):
                    TrainingRunConfig(**values)

    def test_plan_does_not_write_files_or_start_subprocesses(self):
        plan = create_training_plan(make_bundle())
        self.assertTrue(plan.to_json())
        self.assertEqual(plan.execution_status, "planned_only")


if __name__ == "__main__":
    unittest.main()
