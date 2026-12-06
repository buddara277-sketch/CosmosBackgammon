"""Transparent first-pass Strategy Council; no uncalibrated score averaging."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Tuple

from .contracts import AnalysisRequest, StrategyResult
from .strategy import Strategy


@dataclass(frozen=True, slots=True)
class StrategyOpinion:
    strategy_name: str
    strategy_version: str
    recommended_candidate_id: str | None
    ranked_candidate_ids: Tuple[str, ...]
    scores: tuple[tuple[str, float], ...]
    diagnostics: tuple[tuple[str, str], ...]


@dataclass(frozen=True, slots=True)
class CouncilReport:
    position_id: str
    opinions: Tuple[StrategyOpinion, ...]


class StrategyCouncil:
    """Runs strategies on the same immutable request and validates their outputs.

    The initial council deliberately does not combine raw scores from different
    algorithms. Their score scales must first be calibrated on held-out positions.
    """

    def __init__(self, strategies: Iterable[Strategy]) -> None:
        self._strategies = tuple(strategies)
        names = [strategy.name for strategy in self._strategies]
        if len(names) != len(set(names)):
            raise ValueError("strategy names must be unique")

    def analyze(self, request: AnalysisRequest) -> CouncilReport:
        valid_ids = {candidate.candidate_id for candidate in request.candidates}
        opinions = []
        for strategy in self._strategies:
            result = strategy.analyze(request)
            if result.strategy_name != strategy.name or result.strategy_version != strategy.version:
                raise ValueError(f"{strategy.name}: result identity does not match strategy")
            unknown = set(result.scores) - valid_ids
            if unknown:
                raise ValueError(f"{strategy.name}: returned unknown candidate IDs: {sorted(unknown)}")
            if not result.scores:
                recommended = None
                ranked: tuple[str, ...] = ()
            else:
                ranked = tuple(
                    candidate_id
                    for candidate_id, _ in sorted(
                        result.scores.items(), key=lambda item: (-float(item[1]), item[0])
                    )
                )
                recommended = ranked[0]
            opinions.append(
                StrategyOpinion(
                    strategy_name=result.strategy_name,
                    strategy_version=result.strategy_version,
                    recommended_candidate_id=recommended,
                    ranked_candidate_ids=ranked,
                    scores=tuple(sorted((key, float(value)) for key, value in result.scores.items())),
                    diagnostics=tuple(sorted((str(k), str(v)) for k, v in result.diagnostics.items())),
                )
            )
        return CouncilReport(position_id=request.position_id, opinions=tuple(opinions))
