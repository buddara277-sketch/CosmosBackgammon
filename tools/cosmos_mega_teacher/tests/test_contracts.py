import unittest

from cosmos_mega_teacher.contracts import (
    AnalysisRequest,
    LegalCandidate,
    Move,
    PositionSnapshot,
    StrategyResult,
)
from cosmos_mega_teacher.council import StrategyCouncil


def initial_position() -> PositionSnapshot:
    board = [0] * 24
    # 15 checkers per side; illustrative absolute-point snapshot.
    board[0] = 15
    board[23] = -15
    return PositionSnapshot(tuple(board), white_off=0, black_off=0)


def request() -> AnalysisRequest:
    candidates = (
        LegalCandidate("a", (Move(0, 2, 2),)),
        LegalCandidate("b", (Move(0, 5, 5),)),
    )
    return AnalysisRequest(
        position_id="position-1",
        game_id="game-1",
        position=initial_position(),
        side_to_move="WHITE",
        dice=(2, 5),
        candidates=candidates,
    )


class ContractTests(unittest.TestCase):
    def test_position_requires_15_checkers_per_side(self):
        with self.assertRaises(ValueError):
            PositionSnapshot((0,) * 24, 0, 0)

    def test_duplicate_candidate_ids_are_rejected(self):
        req = request()
        with self.assertRaises(ValueError):
            AnalysisRequest(
                position_id=req.position_id,
                game_id=req.game_id,
                position=req.position,
                side_to_move=req.side_to_move,
                dice=req.dice,
                candidates=(req.candidates[0], req.candidates[0]),
            )

    def test_scores_must_be_bounded_equity(self):
        with self.assertRaises(ValueError):
            StrategyResult("dummy", "v1", {"a": 1.5}, {})

    def test_council_reports_each_strategy_without_averaging(self):
        class Dummy:
            name = "dummy"
            version = "v1"

            def analyze(self, analysis_request):
                return StrategyResult("dummy", "v1", {"a": 0.2, "b": 0.7}, {"depth": "1"})

        report = StrategyCouncil([Dummy()]).analyze(request())
        self.assertEqual(report.position_id, "position-1")
        self.assertEqual(report.opinions[0].recommended_candidate_id, "b")
        self.assertEqual(report.opinions[0].ranked_candidate_ids, ("b", "a"))


if __name__ == "__main__":
    unittest.main()
