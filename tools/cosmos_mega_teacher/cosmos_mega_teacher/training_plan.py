"""Deterministic, non-executing training-run plans for Mega Teacher.

This module defines and validates experiment configuration. It deliberately
contains no optimizer, model, tensor, filesystem, subprocess, or training loop.
"""
from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from typing import Any

from .training_data import TrainingDataBundle


@dataclass(frozen=True, slots=True)
class TrainingRunConfig:
    """Explicit hyperparameters for a future pairwise-ranking experiment."""

    model_family: str = "pairwise_mlp"
    hidden_layers: tuple[int, ...] = (128, 64)
    optimizer: str = "adamw"
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    batch_size: int = 256
    epochs: int = 20
    seed: int = 20261207
    device: str = "cpu"

    def __post_init__(self) -> None:
        if self.model_family != "pairwise_mlp":
            raise ValueError("unsupported model_family; expected pairwise_mlp")
        if not self.hidden_layers or any(type(width) is not int or width <= 0 for width in self.hidden_layers):
            raise ValueError("hidden_layers must contain positive integers")
        if self.optimizer != "adamw":
            raise ValueError("unsupported optimizer; expected adamw")
        if not math.isfinite(self.learning_rate) or self.learning_rate <= 0:
            raise ValueError("learning_rate must be finite and positive")
        if not math.isfinite(self.weight_decay) or self.weight_decay < 0:
            raise ValueError("weight_decay must be finite and non-negative")
        if type(self.batch_size) is not int or self.batch_size <= 0:
            raise ValueError("batch_size must be a positive integer")
        if type(self.epochs) is not int or self.epochs <= 0:
            raise ValueError("epochs must be a positive integer")
        if type(self.seed) is not int or self.seed < 0:
            raise ValueError("seed must be a non-negative integer")
        if self.device not in ("cpu", "cuda"):
            raise ValueError("device must be cpu or cuda")


@dataclass(frozen=True, slots=True)
class TrainingRunPlan:
    """Auditable plan; creating it does not execute or schedule training."""

    plan_id: str
    training_data_sha256: str
    dataset_name: str
    dataset_version: str
    teacher_name: str
    teacher_version: str
    search_config: str
    split_seed: str
    config: TrainingRunConfig
    train_examples: int
    validation_examples: int
    test_examples: int
    train_games: int
    validation_games: int
    test_games: int
    steps_per_epoch: int
    total_optimizer_steps: int
    objective: str = "pairwise_logistic"
    execution_status: str = "planned_only"
    schema: str = "cosmos-mega-teacher-training-plan"
    schema_version: int = 1

    def to_json(self) -> str:
        payload = {
            "schema": self.schema,
            "schema_version": self.schema_version,
            "plan_id": self.plan_id,
            "execution_status": self.execution_status,
            "training_data_sha256": self.training_data_sha256,
            "dataset": {"name": self.dataset_name, "version": self.dataset_version},
            "teacher": {"name": self.teacher_name, "version": self.teacher_version},
            "search_config": self.search_config,
            "split_seed": self.split_seed,
            "model": {
                "family": self.config.model_family,
                "hidden_layers": list(self.config.hidden_layers),
            },
            "optimizer": {
                "name": self.config.optimizer,
                "learning_rate": self.config.learning_rate,
                "weight_decay": self.config.weight_decay,
            },
            "training": {
                "batch_size": self.config.batch_size,
                "epochs": self.config.epochs,
                "seed": self.config.seed,
                "device": self.config.device,
                "objective": self.objective,
            },
            "data": {
                "train_examples": self.train_examples,
                "validation_examples": self.validation_examples,
                "test_examples": self.test_examples,
                "train_games": self.train_games,
                "validation_games": self.validation_games,
                "test_games": self.test_games,
            },
            "steps_per_epoch": self.steps_per_epoch,
            "total_optimizer_steps": self.total_optimizer_steps,
        }
        return json.dumps(payload, ensure_ascii=False, allow_nan=False, sort_keys=True, separators=(",", ":"))


def create_training_plan(
    bundle: TrainingDataBundle,
    config: TrainingRunConfig | None = None,
) -> TrainingRunPlan:
    """Validate a prepared artifact and return a deterministic plan only."""
    selected = config or TrainingRunConfig()
    if not bundle.examples:
        raise ValueError("training bundle contains no pairwise examples")

    example_counts = {"train": 0, "validation": 0, "test": 0}
    for example in bundle.examples:
        if example.split not in example_counts:
            raise ValueError("training bundle contains an unknown split")
        example_counts[example.split] += 1
    if any(count == 0 for count in example_counts.values()):
        raise ValueError("train, validation and test splits must all contain examples")

    game_counts = {"train": 0, "validation": 0, "test": 0}
    for _, split in bundle.game_splits:
        if split not in game_counts:
            raise ValueError("training bundle contains an unknown game split")
        game_counts[split] += 1
    if any(count == 0 for count in game_counts.values()):
        raise ValueError("train, validation and test splits must all contain source games")

    steps_per_epoch = math.ceil(example_counts["train"] / selected.batch_size)
    identity: dict[str, Any] = {
        "training_data_sha256": bundle.artifact_sha256,
        "config": {
            "model_family": selected.model_family,
            "hidden_layers": list(selected.hidden_layers),
            "optimizer": selected.optimizer,
            "learning_rate": selected.learning_rate,
            "weight_decay": selected.weight_decay,
            "batch_size": selected.batch_size,
            "epochs": selected.epochs,
            "seed": selected.seed,
            "device": selected.device,
        },
    }
    canonical_identity = json.dumps(identity, sort_keys=True, separators=(",", ":"), allow_nan=False)
    plan_id = hashlib.sha256(canonical_identity.encode("utf-8")).hexdigest()

    return TrainingRunPlan(
        plan_id=plan_id,
        training_data_sha256=bundle.artifact_sha256,
        dataset_name=bundle.dataset_name,
        dataset_version=bundle.dataset_version,
        teacher_name=bundle.teacher_name,
        teacher_version=bundle.teacher_version,
        search_config=bundle.search_config,
        split_seed=bundle.split_seed,
        config=selected,
        train_examples=example_counts["train"],
        validation_examples=example_counts["validation"],
        test_examples=example_counts["test"],
        train_games=game_counts["train"],
        validation_games=game_counts["validation"],
        test_games=game_counts["test"],
        steps_per_epoch=steps_per_epoch,
        total_optimizer_steps=steps_per_epoch * selected.epochs,
    )
