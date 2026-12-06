"""Common interface implemented by every experimental strategy."""
from __future__ import annotations

from typing import Protocol

from .contracts import AnalysisRequest, StrategyResult


class Strategy(Protocol):
    @property
    def name(self) -> str:
        """Stable strategy identifier, e.g. 'expectiminimax'."""

    @property
    def version(self) -> str:
        """Immutable implementation or checkpoint version."""

    def analyze(self, request: AnalysisRequest) -> StrategyResult:
        """Score the supplied legal candidates without mutating the request."""
