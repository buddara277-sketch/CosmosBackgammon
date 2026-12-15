"""Explicit, auditable teacher labeling for already validated datasets.

Calling run_labeling invokes only the strategy objects supplied by the caller.
This module does not generate games, mutate the source archive, train models,
or promote labels. All merges are pure and require an exact source-dataset hash.
"""
from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from typing import Iterable, Mapping, Tuple

from .contracts import StrategyResult
from .dataset import PositionRecord, TeacherLabel
from .dataset_io import DatasetEntry, canonical_json
from .strategy import Strategy


@dataclass(frozen=True, slots=True)
class LabelOutcome:
    position_id: str
    teacher_name: str
    teacher_version: str
    status: str
    scores: Tuple[Tuple[str, float], ...]
    diagnostics: Tuple[Tuple[str, str], ...]
    candidate_count: int
    error_type: str | None = None

    def __post_init__(self) -> None:
        if not self.position_id.strip() or not self.teacher_name.strip() or not self.teacher_version.strip():
            raise ValueError("label outcome position and teacher identity are required")
        if self.status not in {"scored", "abstained", "error"}:
            raise ValueError("label outcome status must be scored, abstained, or error")
        if type(self.candidate_count) is not int or self.candidate_count <= 0:
            raise ValueError("candidate_count must be a positive integer")
        ids = [candidate_id for candidate_id, _ in self.scores]
        if len(ids) > self.candidate_count:
            raise ValueError("score count cannot exceed candidate_count")
        if any(not candidate_id for candidate_id in ids) or len(ids) != len(set(ids)):
            raise ValueError("label outcome candidate IDs must be non-empty and unique")
        for _, score in self.scores:
            if not isinstance(score, (int, float)) or not math.isfinite(float(score)):
                raise ValueError("label outcome scores must be finite")
            if not -1.0 <= float(score) <= 1.0:
                raise ValueError("label outcome scores must be in [-1, 1]")
        if self.status == "scored" and not self.scores:
            raise ValueError("scored outcome must contain at least one score")
        if self.status != "scored" and self.scores:
            raise ValueError("abstained/error outcomes cannot contain scores")
        if self.status == "error" and not self.error_type:
            raise ValueError("error outcome must include error_type")
        if self.status != "error" and self.error_type is not None:
            raise ValueError("only error outcomes may include error_type")


@dataclass(frozen=True, slots=True)
class LabelBatch:
    dataset_name: str
    dataset_version: str
    dataset_sha256: str
    search_config: str
    teachers: Tuple[Tuple[str, str], ...]
    outcomes: Tuple[LabelOutcome, ...]
    schema: str = "cosmos-mega-teacher-label-batch"
    schema_version: int = 1

    def __post_init__(self) -> None:
        if not self.dataset_name.strip() or not self.dataset_version.strip():
            raise ValueError("dataset name and version are required")
        if len(self.dataset_sha256) != 64 or any(c not in "0123456789abcdef" for c in self.dataset_sha256):
            raise ValueError("dataset_sha256 must be a lowercase SHA-256 digest")
        if not self.search_config.strip():
            raise ValueError("search_config is required")
        if self.schema != "cosmos-mega-teacher-label-batch" or self.schema_version != 1:
            raise ValueError("unsupported label batch schema")
        if not self.teachers or len(self.teachers) != len(set(self.teachers)):
            raise ValueError("label batch teachers must be non-empty and unique")
        if any(not name.strip() or not version.strip() for name, version in self.teachers):
            raise ValueError("label batch teacher identities cannot be empty")
        known = set(self.teachers)
        keys = []
        for outcome in self.outcomes:
            if (outcome.teacher_name, outcome.teacher_version) not in known:
                raise ValueError("outcome teacher is not declared in label batch")
            keys.append((outcome.position_id, outcome.teacher_name, outcome.teacher_version))
        if len(keys) != len(set(keys)):
            raise ValueError("duplicate position/teacher outcome in label batch")
        if tuple(sorted(keys)) != tuple(keys):
            raise ValueError("label batch outcomes must be in deterministic sorted order")

    def to_jsonl(self) -> str:
        header = {
            "record_type": "header",
            "schema": self.schema,
            "schema_version": self.schema_version,
            "dataset_name": self.dataset_name,
            "dataset_version": self.dataset_version,
            "dataset_sha256": self.dataset_sha256,
            "search_config": self.search_config,
            "teachers": [list(item) for item in self.teachers],
        }
        lines = [json.dumps(header, ensure_ascii=False, allow_nan=False, sort_keys=True, separators=(",", ":"))]
        for item in self.outcomes:
            payload = {
                "record_type": "outcome",
                "position_id": item.position_id,
                "teacher_name": item.teacher_name,
                "teacher_version": item.teacher_version,
                "status": item.status,
                "scores": [[key, value] for key, value in item.scores],
                "diagnostics": [[key, value] for key, value in item.diagnostics],
                "candidate_count": item.candidate_count,
                "error_type": item.error_type,
            }
            lines.append(json.dumps(payload, ensure_ascii=False, allow_nan=False, sort_keys=True, separators=(",", ":")))
        return "\n".join(lines) + "\n"

    @classmethod
    def from_jsonl(cls, content: str) -> "LabelBatch":
        def reject_duplicates(pairs):
            result = {}
            for key, value in pairs:
                if key in result:
                    raise ValueError("duplicate JSON key: " + key)
                result[key] = value
            return result

        def reject_constant(value):
            raise ValueError("non-finite JSON value: " + value)

        lines = content.splitlines()
        if not lines or any(not line.strip() for line in lines):
            raise ValueError("label batch must contain non-blank JSONL records")
        records = [
            json.loads(line, object_pairs_hook=reject_duplicates, parse_constant=reject_constant)
            for line in lines
        ]
        header = records[0]
        if header.get("record_type") != "header":
            raise ValueError("label batch must start with a header")
        expected_header = {
            "record_type", "schema", "schema_version", "dataset_name", "dataset_version",
            "dataset_sha256", "search_config", "teachers",
        }
        if set(header) != expected_header:
            raise ValueError("label batch header has missing or unknown fields")
        outcomes = []
        expected_outcome = {
            "record_type", "position_id", "teacher_name", "teacher_version",
            "status", "scores", "diagnostics", "candidate_count", "error_type",
        }
        for payload in records[1:]:
            if set(payload) != expected_outcome or payload.get("record_type") != "outcome":
                raise ValueError("invalid label outcome record")
            outcomes.append(LabelOutcome(
                position_id=payload["position_id"],
                teacher_name=payload["teacher_name"],
                teacher_version=payload["teacher_version"],
                status=payload["status"],
                scores=tuple((pair[0], pair[1]) for pair in payload["scores"]),
                diagnostics=tuple((pair[0], pair[1]) for pair in payload["diagnostics"]),
                candidate_count=payload["candidate_count"],
                error_type=payload["error_type"],
            ))
        return cls(
            dataset_name=header["dataset_name"],
            dataset_version=header["dataset_version"],
            dataset_sha256=header["dataset_sha256"],
            search_config=header["search_config"],
            teachers=tuple((pair[0], pair[1]) for pair in header["teachers"]),
            outcomes=tuple(outcomes),
            schema=header["schema"],
            schema_version=header["schema_version"],
        )


@dataclass(frozen=True, slots=True)
class LabelQualityReport:
    total_outcomes: int
    scored: int
    abstained: int
    errors: int
    scored_fraction: float
    error_fraction: float
    candidate_score_coverage: float
    passes_review_gates: bool


def dataset_fingerprint(entries: Iterable[DatasetEntry]) -> str:
    """Hash canonical dataset JSONL, including one LF after each record."""
    digest = hashlib.sha256()
    for entry in entries:
        digest.update((canonical_json(entry) + "\n").encode("utf-8"))
    return digest.hexdigest()


def run_labeling(
    entries: Iterable[DatasetEntry],
    strategies: Iterable[Strategy],
    *,
    dataset_name: str,
    dataset_version: str,
    search_config: str,
) -> LabelBatch:
    """Explicitly label supplied entries with supplied teachers; never called implicitly."""
    materialized = tuple(entries)
    teachers = tuple(strategies)
    if not materialized:
        raise ValueError("cannot label an empty dataset")
    if not teachers:
        raise ValueError("at least one teacher strategy is required")
    position_ids = [entry.position.record_id for entry in materialized]
    if len(position_ids) != len(set(position_ids)):
        raise ValueError("dataset contains duplicate position IDs")
    teacher_ids = [(teacher.name, teacher.version) for teacher in teachers]
    if any(not name or not version for name, version in teacher_ids) or len(teacher_ids) != len(set(teacher_ids)):
        raise ValueError("teacher name/version identities must be non-empty and unique")
    if not search_config.strip():
        raise ValueError("search_config is required")

    outcomes = []
    requests = [entry.position.analysis for entry in materialized]
    for teacher in teachers:
        batch_analyzer = getattr(teacher, "analyze_many", None)
        try:
            if callable(batch_analyzer):
                batch_results = list(batch_analyzer(requests))
                if len(batch_results) != len(materialized):
                    raise ValueError("batch teacher returned the wrong number of results")
            else:
                batch_results = [None] * len(materialized)
        except Exception as error:
            batch_results = [error] * len(materialized)

        for entry, batch_result in zip(materialized, batch_results):
            valid_ids = {candidate.candidate_id for candidate in entry.position.analysis.candidates}
            try:
                if isinstance(batch_result, Exception):
                    raise batch_result
                result = batch_result if batch_result is not None else teacher.analyze(entry.position.analysis)
                if not isinstance(result, StrategyResult):
                    raise TypeError("teacher must return StrategyResult")
                if result.strategy_name != teacher.name or result.strategy_version != teacher.version:
                    raise ValueError("teacher result identity mismatch")
                unknown = set(result.scores) - valid_ids
                if unknown:
                    raise ValueError("teacher returned unknown candidate IDs: " + ", ".join(sorted(unknown)))
                scores = tuple(sorted((key, float(value)) for key, value in result.scores.items()))
                if scores:
                    outcome = LabelOutcome(
                        entry.position.record_id, teacher.name, teacher.version, "scored",
                        scores, tuple(sorted((str(k), str(v)) for k, v in result.diagnostics.items())),
                        len(valid_ids),
                    )
                else:
                    reason = result.diagnostics.get("abstention_reason", "teacher returned no candidate scores")
                    outcome = LabelOutcome(
                        entry.position.record_id, teacher.name, teacher.version, "abstained",
                        (), (("abstention_reason", str(reason)),), len(valid_ids),
                    )
            except Exception as error:
                outcome = LabelOutcome(
                    entry.position.record_id, teacher.name, teacher.version, "error", (),
                    (("error_message", str(error)),), len(valid_ids), type(error).__name__,
                )
            outcomes.append(outcome)

    outcomes.sort(key=lambda item: (item.position_id, item.teacher_name, item.teacher_version))
    return LabelBatch(
        dataset_name=dataset_name,
        dataset_version=dataset_version,
        dataset_sha256=dataset_fingerprint(materialized),
        search_config=search_config,
        teachers=tuple(sorted(teacher_ids)),
        outcomes=tuple(outcomes),
    )


def merge_label_batch(entries: Iterable[DatasetEntry], batch: LabelBatch) -> tuple[DatasetEntry, ...]:
    """Pure, idempotency-guarded merge; any partial/foreign batch is rejected."""
    materialized = tuple(entries)
    if dataset_fingerprint(materialized) != batch.dataset_sha256:
        raise ValueError("label batch source dataset SHA-256 mismatch")
    by_id = {entry.position.record_id: entry for entry in materialized}
    if len(by_id) != len(materialized):
        raise ValueError("source dataset contains duplicate position IDs")
    expected = {(position_id, name, version) for position_id in by_id for name, version in batch.teachers}
    actual = {(item.position_id, item.teacher_name, item.teacher_version) for item in batch.outcomes}
    if actual != expected:
        raise ValueError("label batch coverage is incomplete or contains unknown positions/teachers")

    additions: Mapping[str, list[TeacherLabel]] = {position_id: [] for position_id in by_id}
    for item in batch.outcomes:
        entry = by_id.get(item.position_id)
        if entry is None:
            raise ValueError("label outcome references unknown position: " + item.position_id)
        valid_candidates = {candidate.candidate_id for candidate in entry.position.analysis.candidates}
        unknown = {candidate_id for candidate_id, _ in item.scores} - valid_candidates
        if unknown:
            raise ValueError("label outcome references unknown candidates: " + ", ".join(sorted(unknown)))
        additions[item.position_id].append(TeacherLabel(
            teacher_name=item.teacher_name,
            teacher_version=item.teacher_version,
            scores=item.scores,
            search_config=batch.search_config,
            diagnostics=item.diagnostics,
            status=item.status,
            error_type=item.error_type,
        ))

    merged = []
    for entry in materialized:
        existing = {(label.teacher_name, label.teacher_version) for label in entry.position.teacher_labels}
        incoming = {(label.teacher_name, label.teacher_version) for label in additions[entry.position.record_id]}
        if existing & incoming:
            raise ValueError("label batch would overwrite an existing teacher label")
        position = entry.position
        updated = PositionRecord(
            schema_version=position.schema_version,
            record_id=position.record_id,
            game_id=position.game_id,
            ply_index=position.ply_index,
            analysis=position.analysis,
            teacher_labels=position.teacher_labels + tuple(sorted(
                additions[position.record_id], key=lambda label: (label.teacher_name, label.teacher_version)
            )),
        )
        merged.append(DatasetEntry(entry.game, updated))
    return tuple(merged)


def assess_label_quality(
    batch: LabelBatch,
    *,
    minimum_scored_fraction: float = 0.95,
    maximum_error_fraction: float = 0.01,
) -> LabelQualityReport:
    """Report review gates only; passing never accepts or promotes labels."""
    if not 0.0 <= minimum_scored_fraction <= 1.0:
        raise ValueError("minimum_scored_fraction must be in [0, 1]")
    if not 0.0 <= maximum_error_fraction <= 1.0:
        raise ValueError("maximum_error_fraction must be in [0, 1]")
    total = len(batch.outcomes)
    scored = sum(item.status == "scored" for item in batch.outcomes)
    abstained = sum(item.status == "abstained" for item in batch.outcomes)
    errors = sum(item.status == "error" for item in batch.outcomes)
    candidate_slots = sum(item.candidate_count for item in batch.outcomes)
    observed_scores = sum(len(item.scores) for item in batch.outcomes)
    scored_fraction = scored / total if total else 0.0
    error_fraction = errors / total if total else 0.0
    candidate_score_coverage = observed_scores / candidate_slots if candidate_slots else 0.0
    return LabelQualityReport(
        total_outcomes=total,
        scored=scored,
        abstained=abstained,
        errors=errors,
        scored_fraction=scored_fraction,
        error_fraction=error_fraction,
        candidate_score_coverage=candidate_score_coverage,
        passes_review_gates=(
            total > 0
            and scored_fraction >= minimum_scored_fraction
            and error_fraction <= maximum_error_fraction
        ),
    )
