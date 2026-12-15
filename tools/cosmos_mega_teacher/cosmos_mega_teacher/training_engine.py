"""Explicit offline training engine for the Mega Teacher pairwise MLP.

Nothing in this module executes on import. Training occurs only when a caller
explicitly invokes train_model(...). The test split is not encoded, loaded,
scored, or used for checkpoint selection by this engine.
"""
from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .contracts import PositionSnapshot
from .feature_encoding import FEATURE_COUNT, FEATURE_SCHEMA, FEATURE_SCHEMA_VERSION, encode_candidate
from .model import build_model, pairwise_logistic_loss_torch
from .training_data import PairwisePreference, TrainingDataBundle
from .training_plan import TrainingRunConfig, TrainingRunPlan


@dataclass(frozen=True, slots=True)
class TrainingExecutionResult:
    plan_id: str
    checkpoint_path: str
    metadata_path: str
    checkpoint_sha256: str
    epochs_completed: int
    best_epoch: int
    best_validation_loss: float
    train_loss_by_epoch: tuple[float, ...]
    validation_loss_by_epoch: tuple[float, ...]

    def to_json(self) -> str:
        return json.dumps(
            {
                "execution_status": "completed",
                "plan_id": self.plan_id,
                "checkpoint_path": self.checkpoint_path,
                "metadata_path": self.metadata_path,
                "checkpoint_sha256": self.checkpoint_sha256,
                "epochs_completed": self.epochs_completed,
                "best_epoch": self.best_epoch,
                "best_validation_loss": self.best_validation_loss,
                "train_loss_by_epoch": list(self.train_loss_by_epoch),
                "validation_loss_by_epoch": list(self.validation_loss_by_epoch),
                "test_split_used": False,
            },
            allow_nan=False, sort_keys=True, separators=(",", ":"),
        )


def encode_unique_candidates(
    examples: tuple[PairwisePreference, ...] | list[PairwisePreference],
) -> tuple[tuple[tuple[float, ...], ...], tuple[int, ...], tuple[int, ...]]:
    """Encode each unique state-action once and return compact pairwise index arrays.

    Pairwise data repeats the same candidate in many comparisons. Caching by
    (position_id, candidate_id) avoids materializing two Python float vectors
    for every pair and keeps training memory proportional to unique candidates.
    """
    feature_by_key: dict[tuple[str, str], tuple[float, ...]] = {}
    pair_keys: list[tuple[tuple[str, str], tuple[str, str]]] = []
    for example in examples:
        position = PositionSnapshot(example.board, example.white_off, example.black_off)
        common = (
            position,
            example.side_to_move,
            example.dice,
            example.head_moves,
            example.allow_two_from_head,
        )
        preferred_key = (example.position_id, example.preferred_candidate_id)
        other_key = (example.position_id, example.other_candidate_id)
        if preferred_key not in feature_by_key:
            feature_by_key[preferred_key] = encode_candidate(*common, example.preferred_moves)
        if other_key not in feature_by_key:
            feature_by_key[other_key] = encode_candidate(*common, example.other_moves)
        pair_keys.append((preferred_key, other_key))

    ordered_keys = tuple(sorted(feature_by_key))
    index_by_key = {key: index for index, key in enumerate(ordered_keys)}
    preferred_indices = tuple(index_by_key[left] for left, _ in pair_keys)
    other_indices = tuple(index_by_key[right] for _, right in pair_keys)
    return (
        tuple(feature_by_key[key] for key in ordered_keys),
        preferred_indices,
        other_indices,
    )


def validate_training_inputs(bundle: TrainingDataBundle, plan: TrainingRunPlan) -> None:
    """Pure preflight validation; does not import PyTorch or execute training."""
    if bundle.artifact_sha256 != plan.training_data_sha256:
        raise ValueError("training plan fingerprint does not match the supplied data bundle")
    expected = (
        bundle.dataset_name, bundle.dataset_version, bundle.teacher_name,
        bundle.teacher_version, bundle.search_config, bundle.split_seed,
    )
    planned = (
        plan.dataset_name, plan.dataset_version, plan.teacher_name,
        plan.teacher_version, plan.search_config, plan.split_seed,
    )
    if expected != planned:
        raise ValueError("training plan provenance does not match the supplied data bundle")
    counts = {name: 0 for name in ("train", "validation", "test")}
    for example in bundle.examples:
        if example.split not in counts:
            raise ValueError("training bundle contains an unknown split")
        counts[example.split] += 1
    if any(value == 0 for value in counts.values()):
        raise ValueError("all three game-isolated splits must contain examples")
    if counts["train"] != plan.train_examples or counts["validation"] != plan.validation_examples or counts["test"] != plan.test_examples:
        raise ValueError("training plan split counts do not match the supplied data bundle")
    game_counts = {name: 0 for name in ("train", "validation", "test")}
    for _, split in bundle.game_splits:
        if split not in game_counts:
            raise ValueError("training bundle contains an unknown game split")
        game_counts[split] += 1
    if game_counts["train"] != plan.train_games or game_counts["validation"] != plan.validation_games or game_counts["test"] != plan.test_games:
        raise ValueError("training plan game counts do not match the supplied data bundle")
    if plan.execution_status != "planned_only":
        raise ValueError("training plan is not in planned_only state")


def train_model(
    bundle: TrainingDataBundle,
    plan: TrainingRunPlan,
    output_root: str | Path,
) -> TrainingExecutionResult:
    """Execute one explicitly requested training run and save a new immutable run directory.

    This function is intentionally never called by CI, import hooks, dataset
    preparation, plan creation, application startup or tournament workflows.
    """
    validate_training_inputs(bundle, plan)
    try:
        import torch
    except ImportError as exc:
        raise RuntimeError(
            "PyTorch is required for training; install the 'training' extra"
        ) from exc

    config = plan.config
    if config.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available")
    device = torch.device(config.device)

    # Encode only train and validation records. Test examples are deliberately
    # not materialized into features or passed to the model. Reuse each unique
    # candidate vector across all pairwise comparisons at the same position.
    train_rows = [item for item in bundle.examples if item.split == "train"]
    validation_rows = [item for item in bundle.examples if item.split == "validation"]
    if not train_rows or not validation_rows:
        raise ValueError("training requires non-empty train and validation splits")

    feature_vectors, preferred_indexes, other_indexes = encode_unique_candidates(
        train_rows + validation_rows
    )
    candidate_features = torch.tensor(feature_vectors, dtype=torch.float32, device=device)
    del feature_vectors
    train_count = len(train_rows)
    train_preferred_indexes = torch.tensor(
        preferred_indexes[:train_count], dtype=torch.long, device=device
    )
    train_other_indexes = torch.tensor(
        other_indexes[:train_count], dtype=torch.long, device=device
    )
    validation_preferred_indexes = torch.tensor(
        preferred_indexes[train_count:], dtype=torch.long, device=device
    )
    validation_other_indexes = torch.tensor(
        other_indexes[train_count:], dtype=torch.long, device=device
    )
    del preferred_indexes, other_indexes

    validation_preferred = candidate_features.index_select(0, validation_preferred_indexes)
    validation_other = candidate_features.index_select(0, validation_other_indexes)

    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(config.seed)
        model = build_model(config, seed=config.seed).to(device)
        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=config.learning_rate,
            weight_decay=config.weight_decay,
        )
        generator = torch.Generator(device="cpu")
        generator.manual_seed(config.seed)
        train_history: list[float] = []
        validation_history: list[float] = []
        best_loss = math.inf
        best_epoch = 0
        best_state: dict[str, Any] | None = None

        for epoch in range(config.epochs):
            model.train()
            permutation = torch.randperm(len(train_rows), generator=generator).tolist()
            total_loss = 0.0
            seen = 0
            for start in range(0, len(permutation), config.batch_size):
                indexes = permutation[start:start + config.batch_size]
                batch_index = torch.tensor(indexes, dtype=torch.long, device=device)
                preferred_indexes = train_preferred_indexes.index_select(0, batch_index)
                other_indexes = train_other_indexes.index_select(0, batch_index)
                preferred = candidate_features.index_select(0, preferred_indexes)
                other = candidate_features.index_select(0, other_indexes)
                optimizer.zero_grad(set_to_none=True)
                loss = pairwise_logistic_loss_torch(model(preferred), model(other))
                if not torch.isfinite(loss):
                    raise FloatingPointError("non-finite training loss; checkpoint was not written")
                loss.backward()
                optimizer.step()
                batch_size = len(indexes)
                total_loss += float(loss.detach().cpu()) * batch_size
                seen += batch_size
            train_history.append(total_loss / seen)

            model.eval()
            with torch.no_grad():
                validation_loss = pairwise_logistic_loss_torch(
                    model(validation_preferred), model(validation_other)
                )
            value = float(validation_loss.cpu())
            if not math.isfinite(value):
                raise FloatingPointError("non-finite validation loss; checkpoint was not written")
            validation_history.append(value)
            if value < best_loss:
                best_loss = value
                best_epoch = epoch + 1
                best_state = {
                    key: tensor.detach().cpu().clone()
                    for key, tensor in model.state_dict().items()
                }

    if best_state is None:
        raise RuntimeError("training completed without a valid validation checkpoint")
    model.load_state_dict(best_state)

    root = Path(output_root)
    root.mkdir(parents=True, exist_ok=True)
    run_dir = root / plan.plan_id
    run_dir.mkdir(exist_ok=False)
    checkpoint = run_dir / "model_state.pt"
    with checkpoint.open("xb") as stream:
        torch.save(best_state, stream)
        stream.flush()
    digest = hashlib.sha256(checkpoint.read_bytes()).hexdigest()

    metadata = {
        "schema": "cosmos-mega-teacher-checkpoint",
        "schema_version": 1,
        "execution_status": "completed",
        "plan_id": plan.plan_id,
        "training_data_sha256": bundle.artifact_sha256,
        "dataset": {"name": bundle.dataset_name, "version": bundle.dataset_version},
        "teacher": {"name": bundle.teacher_name, "version": bundle.teacher_version},
        "search_config": bundle.search_config,
        "split_seed": bundle.split_seed,
        "feature_schema": FEATURE_SCHEMA,
        "feature_schema_version": FEATURE_SCHEMA_VERSION,
        "feature_count": FEATURE_COUNT,
        "model_family": config.model_family,
        "hidden_layers": list(config.hidden_layers),
        "optimizer": config.optimizer,
        "learning_rate": config.learning_rate,
        "weight_decay": config.weight_decay,
        "batch_size": config.batch_size,
        "seed": config.seed,
        "device": config.device,
        "epochs_completed": len(train_history),
        "best_epoch": best_epoch,
        "best_validation_loss": best_loss,
        "train_loss_by_epoch": train_history,
        "validation_loss_by_epoch": validation_history,
        "checkpoint_file": checkpoint.name,
        "checkpoint_sha256": digest,
        "test_split_used": False,
        "promotion_status": "not_evaluated",
    }
    metadata_path = run_dir / "metadata.json"
    with metadata_path.open("x", encoding="utf-8", newline="\n") as stream:
        stream.write(json.dumps(metadata, allow_nan=False, sort_keys=True, separators=(",", ":")) + "\n")

    return TrainingExecutionResult(
        plan_id=plan.plan_id,
        checkpoint_path=str(checkpoint),
        metadata_path=str(metadata_path),
        checkpoint_sha256=digest,
        epochs_completed=len(train_history),
        best_epoch=best_epoch,
        best_validation_loss=best_loss,
        train_loss_by_epoch=tuple(train_history),
        validation_loss_by_epoch=tuple(validation_history),
    )


def _unique_json_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate checkpoint metadata key: {key}")
        result[key] = value
    return result


def _reject_json_constant(value: str):
    raise ValueError(f"non-finite checkpoint metadata value: {value}")


def load_checkpoint(
    checkpoint_path: str | Path,
    metadata_path: str | Path | None = None,
    *,
    expected_plan_id: str | None = None,
    expected_training_data_sha256: str | None = None,
    device: str = "cpu",
):
    """Load a verified research checkpoint using PyTorch's weights-only loader."""
    checkpoint = Path(checkpoint_path)
    metadata_file = Path(metadata_path) if metadata_path is not None else checkpoint.parent / "metadata.json"
    if checkpoint.parent.resolve() != metadata_file.parent.resolve():
        raise ValueError("checkpoint and metadata must be in the same run directory")
    if device not in ("cpu", "cuda"):
        raise ValueError("device must be cpu or cuda")
    with metadata_file.open("r", encoding="utf-8") as stream:
        metadata = json.load(
            stream, object_pairs_hook=_unique_json_object, parse_constant=_reject_json_constant
        )
    if metadata.get("schema") != "cosmos-mega-teacher-checkpoint" or metadata.get("schema_version") != 1:
        raise ValueError("unsupported checkpoint metadata schema")
    if metadata.get("feature_schema") != FEATURE_SCHEMA:
        raise ValueError("checkpoint feature schema is incompatible")
    if metadata.get("feature_schema_version") != FEATURE_SCHEMA_VERSION:
        raise ValueError("checkpoint feature schema version is incompatible")
    if metadata.get("feature_count") != FEATURE_COUNT:
        raise ValueError("checkpoint feature count is incompatible")
    if metadata.get("checkpoint_file") != checkpoint.name or checkpoint.name != "model_state.pt":
        raise ValueError("checkpoint filename does not match the registered metadata")
    plan_id = metadata.get("plan_id")
    digest = metadata.get("checkpoint_sha256")
    data_digest = metadata.get("training_data_sha256")
    if not isinstance(plan_id, str) or len(plan_id) != 64:
        raise ValueError("invalid checkpoint plan ID")
    if not isinstance(digest, str) or len(digest) != 64:
        raise ValueError("invalid checkpoint SHA-256")
    if not isinstance(data_digest, str) or len(data_digest) != 64:
        raise ValueError("invalid training-data SHA-256")
    if expected_plan_id is not None and plan_id != expected_plan_id:
        raise ValueError("checkpoint plan ID does not match the requested plan")
    if expected_training_data_sha256 is not None and data_digest != expected_training_data_sha256:
        raise ValueError("checkpoint training-data fingerprint does not match")
    actual_digest = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    if actual_digest != digest:
        raise ValueError("checkpoint file SHA-256 does not match metadata")

    try:
        import torch
    except ImportError as exc:
        raise RuntimeError(
            "PyTorch is required to load neural checkpoints; install the 'training' extra"
        ) from exc
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available")
    config = TrainingRunConfig(
        model_family=metadata["model_family"],
        hidden_layers=tuple(metadata["hidden_layers"]),
        optimizer=metadata["optimizer"],
        learning_rate=metadata["learning_rate"],
        weight_decay=metadata["weight_decay"],
        batch_size=metadata["batch_size"],
        epochs=metadata["epochs_completed"],
        seed=metadata["seed"],
        device=device,
    )
    model = build_model(config, seed=config.seed)
    state = torch.load(checkpoint, map_location=device, weights_only=True)
    if not isinstance(state, dict):
        raise ValueError("checkpoint payload must be a state dictionary")
    model.load_state_dict(state, strict=True)
    model.to(torch.device(device))
    model.eval()
    return model, metadata
