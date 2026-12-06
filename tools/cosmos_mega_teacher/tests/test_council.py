import unittest

from cosmos_mega_teacher.contracts import (
    AnalysisRequest,
    LegalCandidate,
    Move,
    PositionSnapshot,
    StrategyResult,
)
from cosmos_mega_teacher.council import StrategyCouncil


def make_request():
    board = [0] * 24
    board[0] = 15
    board[23] = -15
    return AnalysisRequest(
        position_id="p-1",
        game_id="g-1",
        position=PositionSnapshot(tuple(board), 0, 0),
        side_to_move="WHITE",
        dice=(1, 2),
        candidates=(
            LegalCandidate("candidate-a", (Move(0, 1, 1),)),
            LegalCandidate("candidate-b", (Move(0, 2, 2),)),
        ),
    )


class FixedStrategy:
    def __init__(self, name, version, scores):
        self.name = name
        self.version = version
        self._scores = scores

    def analyze(self, request):
        return StrategyResult(
            self.name,
            self.version,
            self._scores,
            {"fixture": "deterministic"},
        )


class StrategyCouncilTests(unittest.TestCase):
    def test_teacher_abstention_is_not_converted_to_zero(self):
        council = StrategyCouncil([
            FixedStrategy("teacher-a", "v1", {"candidate-a": 0.6}),
            FixedStrategy("teacher-b", "v1", {}),
        ])
        report = council.analyze(make_request())
        self.assertEqual(report.opinions[0].recommended_candidate_id, "candidate-a")
        self.assertIsNone(report.opinions[1].recommended_candidate_id)
        self.assertEqual(report.opinions[1].ranked_candidate_ids, ())
        self.assertEqual(report.opinions[1].scores, ())

    def test_disagreement_is_preserved_as_separate_opinions(self):
        council = StrategyCouncil([
            FixedStrategy("teacher-a", "v1", {"candidate-a": 0.9, "candidate-b": 0.1}),
            FixedStrategy("teacher-b", "v2", {"candidate-a": 0.2, "candidate-b": 0.8}),
        ])
        report = council.analyze(make_request())
        self.assertEqual(
            [opinion.recommended_candidate_id for opinion in report.opinions],
            ["candidate-a", "candidate-b"],
        )

    def test_unknown_candidate_ids_are_rejected(self):
        council = StrategyCouncil([
            FixedStrategy("bad-teacher", "v1", {"not-legal": 1.0}),
        ])
        with self.assertRaisesRegex(ValueError, "unknown candidate IDs"):
            council.analyze(make_request())

    def test_strategy_identity_must_match_result_identity(self):
        class WrongIdentity:
            name = "expected"
            version = "v1"

            def analyze(self, request):
                return StrategyResult("impostor", "v1", {}, {})

        with self.assertRaisesRegex(ValueError, "identity does not match"):
            StrategyCouncil([WrongIdentity()]).analyze(make_request())

    def test_council_order_and_rankings_are_reproducible(self):
        strategies = [
            FixedStrategy("teacher-a", "v1", {"candidate-a": 0.2, "candidate-b": 0.7}),
            FixedStrategy("teacher-b", "v1", {"candidate-a": 0.8, "candidate-b": 0.1}),
        ]
        first = StrategyCouncil(strategies).analyze(make_request())
        second = StrategyCouncil(strategies).analyze(make_request())
        self.assertEqual(first, second)


if __name__ == "__main__":
    unittest.main()
