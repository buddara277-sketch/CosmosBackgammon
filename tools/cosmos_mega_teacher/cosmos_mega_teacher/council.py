"""Auditable multi-strategy council with explicit abstentions and disagreement.

Raw scores from different strategies are never averaged. A separate plurality
summary is computed from each successful strategy's top-ranked legal candidate.
"""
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
    status: str = "scored"  # scored | abstained | error
    abstention_reason: str | None = None
    error_type: str | None = None


@dataclass(frozen=True, slots=True)
class CouncilReport:
    position_id: str
    opinions: Tuple[StrategyOpinion, ...]
    candidate_vote_counts: tuple[tuple[str, int], ...] = ()
    participating_strategies: int = 0
    abstained_strategies: int = 0
    failed_strategies: int = 0
    agreement_ratio: float = 0.0
    consensus_candidate_id: str | None = None


class StrategyCouncil:
    """Runs strategies against one immutable request and preserves every opinion.

    Candidate votes are a transparent plurality over top rankings only. The
    ratio is max(top-votes) / successful non-abstaining strategies. Ties have no
    consensus candidate. This is not a calibrated equity estimate.
    """

    def __init__(self, strategies: Iterable[Strategy]) -> None:
        self._strategies = tuple(strategies)
        names = [strategy.name for strategy in self._strategies]
        if len(names) != len(set(names)):
            raise ValueError("strategy names must be unique")
        if any(not name for name in names):
            raise ValueError("strategy names cannot be empty")

    def analyze(self, request: AnalysisRequest) -> CouncilReport:
        valid_ids = {candidate.candidate_id for candidate in request.candidates}
        opinions = []
        vote_counts: dict[str, int] = {}
        participating = abstained = failed = 0

        for strategy in self._strategies:
            try:
                result = strategy.analyze(request)
                if result.strategy_name != strategy.name or result.strategy_version != strategy.version:
                    raise ValueError("result identity does not match strategy")
                unknown = set(result.scores) - valid_ids
                if unknown:
                    raise ValueError(f"returned unknown candidate IDs: {sorted(unknown)}")

                if not result.scores:
                    reason = result.diagnostics.get("abstention_reason", "no candidate scores returned")
                    opinions.append(StrategyOpinion(
                        strategy_name=result.strategy_name,
                        strategy_version=result.strategy_version,
                        recommended_candidate_id=None,
                        ranked_candidate_ids=(),
                        scores=(),
                        diagnostics=tuple(sorted((str(k), str(v)) for k, v in result.diagnostics.items())),
                        status="abstained",
                        abstention_reason=str(reason),
                    ))
                    abstained += 1
                    continue

                ranked = tuple(
                    candidate_id
                    for candidate_id, _ in sorted(
                        result.scores.items(), key=lambda item: (-float(item[1]), item[0])
                    )
                )
                recommended = ranked[0]
                vote_counts[recommended] = vote_counts.get(recommended, 0) + 1
                participating += 1
                opinions.append(StrategyOpinion(
                    strategy_name=result.strategy_name,
                    strategy_version=result.strategy_version,
                    recommended_candidate_id=recommended,
                    ranked_candidate_ids=ranked,
                    scores=tuple(sorted((key, float(value)) for key, value in result.scores.items())),
                    diagnostics=tuple(sorted((str(k), str(v)) for k, v in result.diagnostics.items())),
                    status="scored",
                ))
            except Exception as exc:
                opinions.append(StrategyOpinion(
                    strategy_name=strategy.name,
                    strategy_version=strategy.version,
                    recommended_candidate_id=None,
                    ranked_candidate_ids=(),
                    scores=(),
                    diagnostics=(),
                    status="error",
                    error_type=type(exc).__name__,
                ))
                failed += 1

        ordered_votes = tuple(sorted(vote_counts.items()))
        highest = max(vote_counts.values(), default=0)
        leaders = [candidate_id for candidate_id, count in ordered_votes if count == highest and highest]
        consensus = leaders[0] if len(leaders) == 1 else None
        agreement = (highest / participating) if participating else 0.0

        return CouncilReport(
            position_id=request.position_id,
            opinions=tuple(opinions),
            candidate_vote_counts=ordered_votes,
            participating_strategies=participating,
            abstained_strategies=abstained,
            failed_strategies=failed,
            agreement_ratio=agreement,
            consensus_candidate_id=consensus,
        )
