"""Adapter delegating candidate scoring to the original Kotlin ExpertSearch."""
from __future__ import annotations

import math
import os
import subprocess
from pathlib import Path
from typing import Sequence

from ..contracts import AnalysisRequest, StrategyResult


class ExpertSearchBridgeError(RuntimeError):
    """Raised when the Kotlin bridge cannot provide a valid response."""


class ExpertSearchStrategy:
    name = "cosmos_expert_search"

    def __init__(self, timeout_seconds: float = 45.0) -> None:
        self.version = "kotlin-expert-search-v1"
        self.timeout_seconds = timeout_seconds

    @staticmethod
    def _repo_root() -> Path:
        # .../tools/cosmos_mega_teacher/cosmos_mega_teacher/strategies/file.py
        return Path(__file__).resolve().parents[4]

    @staticmethod
    def _encode_path(moves: Sequence[object]) -> str:
        return ";".join(
            f"{move.from_point},{move.to_point},{move.die}" for move in moves
        )

    def _command(self) -> list[str]:
        override = os.environ.get("COSMOS_MEGA_TEACHER_GRADLE_COMMAND")
        if override:
            return [override, "-q", ":megaTeacherBridge:run"]
        root = self._repo_root()
        if os.name == "nt":
            return ["cmd.exe", "/c", str(root / "gradlew.bat"), "-q", ":megaTeacherBridge:run"]
        return [str(root / "gradlew"), "-q", ":megaTeacherBridge:run"]

    def _encode_request(self, request: AnalysisRequest):
        candidate_ids = {candidate.candidate_id for candidate in request.candidates}
        bridge_ids = {
            f"c{index}": candidate.candidate_id
            for index, candidate in enumerate(request.candidates)
        }
        candidate_field = "|".join(
            f"c{index}={self._encode_path(candidate.moves)}"
            for index, candidate in enumerate(request.candidates)
        )
        payload = "\t".join((
            request.side_to_move,
            ",".join(map(str, request.dice)),
            str(request.head_moves),
            str(request.allow_two_from_head).lower(),
            ",".join(map(str, request.position.board)),
            str(request.position.white_off),
            str(request.position.black_off),
            candidate_field,
        )) + "\n"
        return payload, candidate_ids, bridge_ids

    def analyze(self, request: AnalysisRequest) -> StrategyResult:
        result = self.analyze_many((request,))[0]
        if isinstance(result, Exception):
            raise result
        return result

    def analyze_many(
        self, requests: Sequence[AnalysisRequest]
    ) -> list[StrategyResult | Exception]:
        """Score many positions in one Gradle/JVM process instead of launching one per position."""
        materialized = tuple(requests)
        if not materialized:
            return []

        encoded = [self._encode_request(request) for request in materialized]
        payload = "".join(item[0] for item in encoded)
        timeout = max(self.timeout_seconds, min(3600.0, len(materialized) * 0.75))

        try:
            completed = subprocess.run(
                self._command(),
                cwd=self._repo_root(),
                input=payload,
                text=True,
                capture_output=True,
                timeout=timeout,
                check=False,
            )
        except (OSError, subprocess.TimeoutExpired) as error:
            raise ExpertSearchBridgeError(
                f"Could not run batched Kotlin ExpertSearch bridge: {error}"
            ) from error

        if completed.returncode != 0:
            raise ExpertSearchBridgeError(
                f"Gradle bridge exited with {completed.returncode}: {completed.stderr.strip()}"
            )

        responses = [
            line for line in completed.stdout.splitlines()
            if line.startswith(("OK\t", "ERROR\t"))
        ]
        if len(responses) != len(materialized):
            raise ExpertSearchBridgeError(
                f"Kotlin bridge returned {len(responses)} responses for "
                f"{len(materialized)} requests. stderr: {completed.stderr.strip()}"
            )

        results: list[StrategyResult | Exception] = []
        for response, (_, candidate_ids, bridge_ids) in zip(responses, encoded):
            if response.startswith("ERROR\t"):
                results.append(ExpertSearchBridgeError(response.split("\t", 1)[1]))
                continue
            try:
                parts = response.split("\t")
                if len(parts) != 5:
                    raise ExpertSearchBridgeError("Malformed Kotlin bridge response")
                _, depth, nodes, considered, scores_text = parts
                scores: dict[str, float] = {}
                if scores_text:
                    for item in scores_text.split("|"):
                        bridge_id, score_text = item.split("=", 1)
                        if bridge_id not in bridge_ids:
                            raise ExpertSearchBridgeError(
                                f"Unknown bridge candidate ID: {bridge_id}"
                            )
                        candidate_id = bridge_ids[bridge_id]
                        score = float(score_text)
                        if not math.isfinite(score) or not -1.0 <= score <= 1.0:
                            raise ExpertSearchBridgeError(
                                f"Invalid score for candidate {candidate_id}"
                            )
                        scores[candidate_id] = score

                diagnostics = {
                    "engine": "original Kotlin ExpertSearch + production Rules.kt",
                    "completed_depth": depth,
                    "nodes": nodes,
                    "root_candidates_considered": considered,
                    "root_branch_limit": "18 distinct resulting positions",
                    "time_budget_ms": "120",
                    "unscored_candidates": str(len(candidate_ids - set(scores))),
                    "normalization": "tanh(raw_equity / 500)",
                }
                results.append(StrategyResult(self.name, self.version, scores, diagnostics))
            except Exception as error:
                results.append(error)

        return results
