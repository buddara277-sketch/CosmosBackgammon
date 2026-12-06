import unittest

from cosmos_mega_teacher.contracts import (
    AnalysisRequest, LegalCandidate, Move, PositionSnapshot, StrategyResult,
)
from cosmos_mega_teacher.council import StrategyCouncil


def make_request():
    board = [0] * 24
    board[0] = 15
    board[23] = -15
    return AnalysisRequest(
        position_id="p-1", game_id="g-1",
        position=PositionSnapshot(tuple(board), 0, 0),
        side_to_move="WHITE", dice=(1, 2),
        candidates=(
            LegalCandidate("candidate-a", (Move(0, 1, 1),)),
            LegalCandidate("candidate-b", (Move(0, 2, 2),)),
        ),
    )


class FixedStrategy:
    def __init__(self, name, version, scores, diagnostics=None):
        self.name, self.version, self._scores = name, version, scores
        self._diagnostics = diagnostics or {}

    def analyze(self, request):
        return StrategyResult(self.name, self.version, self._scores, self._diagnostics)


class StrategyCouncilTests(unittest.TestCase):
    def test_abstention_is_explicit_and_never_votes_zero(self):
        report = StrategyCouncil([
            FixedStrategy("teacher-a", "v1", {"candidate-a": 0.6}),
            FixedStrategy("teacher-b", "v1", {}, {"abstention_reason": "outside search horizon"}),
        ]).analyze(make_request())
        self.assertEqual(report.opinions[1].status, "abstained")
        self.assertEqual(report.opinions[1].abstention_reason, "outside search horizon")
        self.assertEqual(report.abstained_strategies, 1)
        self.assertEqual(report.candidate_vote_counts, (("candidate-a", 1),))

    def test_disagreement_is_preserved_and_consensus_is_plurality(self):
        report = StrategyCouncil([
            FixedStrategy("teacher-a", "v1", {"candidate-a": 0.9, "candidate-b": 0.1}),
            FixedStrategy("teacher-b", "v2", {"candidate-a": 0.2, "candidate-b": 0.8}),
            FixedStrategy("teacher-c", "v1", {"candidate-a": 0.7}),
        ]).analyze(make_request())
        self.assertEqual([o.recommended_candidate_id for o in report.opinions],
                         ["candidate-a", "candidate-b", "candidate-a"])
        self.assertEqual(report.candidate_vote_counts, (("candidate-a", 2), ("candidate-b", 1)))
        self.assertEqual(report.consensus_candidate_id, "candidate-a")
        self.assertAlmostEqual(report.agreement_ratio, 2 / 3)

    def test_plurality_tie_has_no_consensus(self):
        report = StrategyCouncil([
            FixedStrategy("teacher-a", "v1", {"candidate-a": 1.0}),
            FixedStrategy("teacher-b", "v1", {"candidate-b": 1.0}),
        ]).analyze(make_request())
        self.assertIsNone(report.consensus_candidate_id)
        self.assertEqual(report.agreement_ratio, 0.5)

    def test_unknown_candidate_ids_are_rejected_as_strategy_error(self):
        report = StrategyCouncil([
            FixedStrategy("bad-teacher", "v1", {"not-legal": 1.0}),
        ]).analyze(make_request())
        self.assertEqual(report.opinions[0].status, "error")
        self.assertEqual(report.opinions[0].error_type, "ValueError")
        self.assertEqual(report.failed_strategies, 1)

    def test_strategy_exception_does_not_hide_other_opinions(self):
        class Broken:
            name, version = "broken", "v1"
            def analyze(self, request):
                raise RuntimeError("simulated failure")

        report = StrategyCouncil([
            Broken(), FixedStrategy("healthy", "v1", {"candidate-b": 0.8}),
        ]).analyze(make_request())
        self.assertEqual([o.status for o in report.opinions], ["error", "scored"])
        self.assertEqual(report.consensus_candidate_id, "candidate-b")

    def test_strategy_identity_must_match_result_identity(self):
        class WrongIdentity:
            name, version = "expected", "v1"
            def analyze(self, request):
                return StrategyResult("impostor", "v1", {}, {})

        report = StrategyCouncil([WrongIdentity()]).analyze(make_request())
        self.assertEqual(report.opinions[0].status, "error")
        self.assertEqual(report.opinions[0].error_type, "ValueError")

    def test_duplicate_strategy_names_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "unique"):
            StrategyCouncil([
                FixedStrategy("same", "v1", {}),
                FixedStrategy("same", "v2", {}),
            ])

    def test_rankings_and_reports_are_reproducible(self):
        strategies = [
            FixedStrategy("teacher-a", "v1", {"candidate-a": 0.2, "candidate-b": 0.7}),
            FixedStrategy("teacher-b", "v1", {"candidate-a": 0.8, "candidate-b": 0.1}),
        ]
        first = StrategyCouncil(strategies).analyze(make_request())
        second = StrategyCouncil(strategies).analyze(make_request())
        self.assertEqual(first, second)


if __name__ == "__main__":
    unittest.main()
