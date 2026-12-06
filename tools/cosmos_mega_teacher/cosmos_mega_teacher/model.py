"""Optional PyTorch implementation of the shared state-action scoring network.

PyTorch is an optional dependency. Importing the Mega Teacher package remains
possible in environments used only for dataset validation and preparation.
"""
from __future__ import annotations

from collections.abc import Sequence

from .feature_encoding import FEATURE_COUNT
from .training_plan import TrainingRunConfig


def _require_torch():
    try:
        import torch
        from torch import nn
    except ImportError as exc:
        raise RuntimeError(
            "PyTorch is required for neural model execution; install the 'training' extra"
        ) from exc
    return torch, nn


def build_model(config: TrainingRunConfig, *, seed: int = 0):
    """Build one shared scalar scorer for all legal state-action candidates."""
    torch, nn = _require_torch()
    if type(seed) is not int or seed < 0:
        raise ValueError("seed must be a non-negative integer")
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)

        class PairwiseMLP(nn.Module):
            def __init__(self):
                super().__init__()
                layers = []
                input_width = FEATURE_COUNT
                for width in config.hidden_layers:
                    layers.extend((nn.Linear(input_width, width), nn.ReLU()))
                    input_width = width
                layers.append(nn.Linear(input_width, 1))
                self.network = nn.Sequential(*layers)

            def forward(self, features):
                if features.ndim != 2 or features.shape[1] != FEATURE_COUNT:
                    raise ValueError(
                        f"expected a [batch, {FEATURE_COUNT}] state-action tensor"
                    )
                return self.network(features).squeeze(-1)

        return PairwiseMLP()


def pairwise_logistic_loss_torch(preferred_scores, other_scores):
    """Vectorized softplus ranking loss; each pair shares the same scorer."""
    torch, _ = _require_torch()
    if preferred_scores.shape != other_scores.shape or preferred_scores.ndim != 1:
        raise ValueError("preferred and other score tensors must be matching 1-D batches")
    if preferred_scores.numel() == 0:
        raise ValueError("pairwise loss requires a non-empty batch")
    return torch.nn.functional.softplus(other_scores - preferred_scores).mean()


def score_candidates(model, feature_vectors: Sequence[Sequence[float]], *, device: str = "cpu"):
    """Return one scalar score per candidate without changing model weights."""
    torch, _ = _require_torch()
    if device not in ("cpu", "cuda"):
        raise ValueError("device must be cpu or cuda")
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available")
    if not feature_vectors:
        return []
    if any(len(vector) != FEATURE_COUNT for vector in feature_vectors):
        raise ValueError(f"every candidate vector must contain {FEATURE_COUNT} features")
    target = torch.device(device)
    model = model.to(target)
    model.eval()
    with torch.no_grad():
        values = torch.tensor(feature_vectors, dtype=torch.float32, device=target)
        scores = model(values)
    return [float(value) for value in scores.cpu().tolist()]
