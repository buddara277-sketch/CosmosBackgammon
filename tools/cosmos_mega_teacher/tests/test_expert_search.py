import os
import subprocess
import unittest
from unittest.mock import patch

from cosmos_mega_teacher.contracts import (
    AnalysisRequest, LegalCandidate, Move, PositionSnapshot,
)
from cosmos_mega_teacher.strategies.expert_search import (
    ExpertSearchBridgeError, ExpertSearchStrategy,
)


def make_request(position_id: str = "position-1") -> AnalysisRequest:
    board = [0] * 24
    board[0] = 15
    board[12] = -15
    return AnalysisRequest(
        position_id=position_id,
        game_id="game-1",
        position=PositionSnapshot(tuple(board), 0, 0),
        side_to_move="WHITE",
        dice=(1, 2),
        candidates=(
            LegalCandidate("candidate-a", (Move(0, 1, 1),)),
            LegalCandidate("candidate-b", (Move(0, 2, 2),)),
        ),
    )


class ExpertSearchBatchTests(unittest.TestCase):
    @unittest.skipUnless(
        os.environ.get("COSMOS_RUN_KOTLIN_BRIDGE_INTEGRATION") == "1",
        "real Gradle bridge integration is enabled only in the bridge CI workflow",
    )
    def test_real_kotlin_bridge_process_handles_multiple_positions(self):
        board = [0] * 24
        board[5] = 1
        board[10] = 14
        board[17] = -15
        request = AnalysisRequest(
            position_id="integration-position",
            game_id="integration-game",
            position=PositionSnapshot(tuple(board), 0, 0),
            side_to_move="WHITE",
            dice=(1, 2),
            candidates=(
                LegalCandidate("path-a", (Move(5, 6, 1), Move(6, 8, 2))),
                LegalCandidate("path-b", (Move(5, 7, 2), Move(7, 8, 1))),
            ),
        )
        results = ExpertSearchStrategy(timeout_seconds=120).analyze_many((request, request))
        self.assertEqual(len(results), 2)
        self.assertTrue(all(not isinstance(result, Exception) for result in results), msg=repr(results))
        self.assertTrue(all(set(result.scores) == {"path-a", "path-b"} for result in results))

    def test_repo_root_resolves_actual_gradle_project(self):
        root = ExpertSearchStrategy._repo_root()
        self.assertTrue((root / "settings.gradle.kts").is_file())

    def test_many_positions_use_one_gradle_process_and_preserve_scores(self):
        strategy = ExpertSearchStrategy()
        stdout = (
            "OK\t2\t100\t2\tc0=0.75|c1=0.25\n"
            "OK\t2\t120\t2\tc0=0.60|c1=0.40\n"
        )
        with patch(
            "cosmos_mega_teacher.strategies.expert_search.subprocess.run",
            return_value=subprocess.CompletedProcess(["gradle"], 0, stdout, ""),
        ) as run:
            results = strategy.analyze_many((make_request("p1"), make_request("p2")))

        run.assert_called_once()
        kwargs = run.call_args.kwargs
        self.assertEqual(kwargs["cwd"], ExpertSearchStrategy._repo_root())
        self.assertEqual(len(kwargs["input"].splitlines()), 2)
        self.assertEqual(results[0].scores, {"candidate-a": 0.75, "candidate-b": 0.25})
        self.assertEqual(results[1].scores, {"candidate-a": 0.60, "candidate-b": 0.40})

    def test_bridge_error_is_kept_for_its_position_only(self):
        strategy = ExpertSearchStrategy()
        stdout = (
            "OK\t2\t100\t2\tc0=0.75|c1=0.25\n"
            "ERROR\tinvalid candidate path\n"
        )
        with patch(
            "cosmos_mega_teacher.strategies.expert_search.subprocess.run",
            return_value=subprocess.CompletedProcess(["gradle"], 0, stdout, ""),
        ):
            results = strategy.analyze_many((make_request("p1"), make_request("p2")))
        self.assertFalse(isinstance(results[0], Exception))
        self.assertIsInstance(results[1], ExpertSearchBridgeError)


if __name__ == "__main__":
    unittest.main()
