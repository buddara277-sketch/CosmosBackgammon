"""Append-only registration and verification for validated dataset archives."""
from __future__ import annotations

import hashlib
import json
import re
import shutil
from dataclasses import dataclass
from pathlib import Path

from .game_log import read_game_log

_NAME_RE = re.compile(r"^[a-z0-9][a-z0-9._-]{0,63}$")
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_MANIFEST_SCHEMA = "cosmos-mega-teacher-manifest"
_MANIFEST_VERSION = 1
_ARCHIVE_NAME = "dataset.jsonl"
_MANIFEST_NAME = "manifest.json"


def _validate_component(value: str, field: str) -> str:
    if not isinstance(value, str) or not _NAME_RE.fullmatch(value) or value in {".", ".."}:
        raise ValueError(f"{field} must be a safe 1-64 character lowercase path component")
    return value


def _reject_duplicate_keys(pairs: list[tuple[str, object]]) -> dict:
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate manifest key: {key}")
        result[key] = value
    return result


def _reject_constant(value: str):
    raise ValueError(f"non-finite manifest number: {value}")


@dataclass(frozen=True, slots=True)
class DatasetManifest:
    dataset_name: str
    dataset_version: str
    source_sha256: str
    entries: int
    games: int
    positions_per_game: tuple[tuple[str, int], ...]
    schema: str = _MANIFEST_SCHEMA
    schema_version: int = _MANIFEST_VERSION
    archive_file: str = _ARCHIVE_NAME

    def __post_init__(self) -> None:
        _validate_component(self.dataset_name, "dataset_name")
        _validate_component(self.dataset_version, "dataset_version")
        if self.schema != _MANIFEST_SCHEMA or self.schema_version != _MANIFEST_VERSION:
            raise ValueError("unsupported dataset manifest schema")
        if self.archive_file != _ARCHIVE_NAME:
            raise ValueError("unsupported dataset archive filename")
        if not isinstance(self.source_sha256, str) or not _SHA256_RE.fullmatch(self.source_sha256):
            raise ValueError("source_sha256 must be a lowercase SHA-256 digest")
        if type(self.entries) is not int or type(self.games) is not int:
            raise ValueError("manifest entries and games must be integers")
        if self.entries <= 0 or self.games <= 0:
            raise ValueError("manifest entries and games must be positive")
        if len(self.positions_per_game) != self.games:
            raise ValueError("manifest game count does not match positions_per_game")
        if any(not isinstance(game_id, str) or not game_id for game_id, _ in self.positions_per_game):
            raise ValueError("positions_per_game contains an invalid game ID")
        if any(type(count) is not int or count <= 0 for _, count in self.positions_per_game):
            raise ValueError("each game must contain a positive integer position count")
        game_ids = [game_id for game_id, _ in self.positions_per_game]
        if game_ids != sorted(set(game_ids)):
            raise ValueError("positions_per_game must contain unique sorted game IDs")
        if sum(count for _, count in self.positions_per_game) != self.entries:
            raise ValueError("manifest entry count does not match positions_per_game")

    def to_dict(self) -> dict:
        return {
            "schema": self.schema,
            "schema_version": self.schema_version,
            "dataset_name": self.dataset_name,
            "dataset_version": self.dataset_version,
            "archive_file": self.archive_file,
            "source_sha256": self.source_sha256,
            "entries": self.entries,
            "games": self.games,
            "positions_per_game": [
                {"game_id": game_id, "positions": count}
                for game_id, count in self.positions_per_game
            ],
        }

    def to_json(self) -> str:
        return json.dumps(
            self.to_dict(), ensure_ascii=False, allow_nan=False,
            sort_keys=True, separators=(",", ":")
        ) + "\n"

    @classmethod
    def from_json(cls, content: str) -> "DatasetManifest":
        data = json.loads(
            content, object_pairs_hook=_reject_duplicate_keys, parse_constant=_reject_constant
        )
        if not isinstance(data, dict):
            raise ValueError("dataset manifest must be a JSON object")
        expected = {
            "schema", "schema_version", "dataset_name", "dataset_version",
            "archive_file", "source_sha256", "entries", "games", "positions_per_game"
        }
        if set(data) != expected:
            raise ValueError("dataset manifest has missing or unknown fields")
        pairs = data["positions_per_game"]
        if not isinstance(pairs, list):
            raise ValueError("positions_per_game must be an array")
        normalized = []
        for item in pairs:
            if not isinstance(item, dict) or set(item) != {"game_id", "positions"}:
                raise ValueError("invalid positions_per_game entry")
            normalized.append((item["game_id"], item["positions"]))
        return cls(
            dataset_name=data["dataset_name"],
            dataset_version=data["dataset_version"],
            source_sha256=data["source_sha256"],
            entries=data["entries"],
            games=data["games"],
            positions_per_game=tuple(normalized),
            schema=data["schema"],
            schema_version=data["schema_version"],
            archive_file=data["archive_file"],
        )


@dataclass(frozen=True, slots=True)
class DatasetRegistration:
    directory: Path
    archive_path: Path
    manifest_path: Path
    manifest: DatasetManifest


def register_dataset(
    source_path: str | Path,
    registry_root: str | Path,
    dataset_name: str,
    dataset_version: str,
) -> DatasetRegistration:
    """Validate and register exact archive bytes; never overwrite a dataset version."""
    _validate_component(dataset_name, "dataset_name")
    _validate_component(dataset_version, "dataset_version")
    source = Path(source_path)
    if not source.is_file():
        raise FileNotFoundError(source)

    # Complete archive validation happens before the registry is mutated.
    _, report = read_game_log(source)
    raw = source.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    if digest != report.source_sha256:
        raise ValueError("source archive changed while it was being validated")

    manifest = DatasetManifest(
        dataset_name=dataset_name,
        dataset_version=dataset_version,
        source_sha256=digest,
        entries=report.entries,
        games=report.games,
        positions_per_game=report.positions_per_game,
    )
    directory = Path(registry_root) / dataset_name / dataset_version
    directory.parent.mkdir(parents=True, exist_ok=True)
    # Exclusive mkdir prevents a concurrent or repeated call from replacing a version.
    directory.mkdir(exist_ok=False)
    archive_path = directory / _ARCHIVE_NAME
    manifest_path = directory / _MANIFEST_NAME
    try:
        with archive_path.open("xb") as target:
            target.write(raw)
        # Manifest is written last and acts as the registration commit marker.
        with manifest_path.open("x", encoding="utf-8", newline="\n") as target:
            target.write(manifest.to_json())
    except Exception:
        shutil.rmtree(directory, ignore_errors=True)
        raise
    return DatasetRegistration(directory, archive_path, manifest_path, manifest)


def verify_registered_dataset(directory: str | Path) -> DatasetManifest:
    """Verify identity, exact archive digest, JSONL validity and manifest counts."""
    root = Path(directory)
    manifest_path = root / _MANIFEST_NAME
    archive_path = root / _ARCHIVE_NAME
    if not manifest_path.is_file() or not archive_path.is_file():
        raise ValueError("registered dataset is missing its manifest or archive")
    manifest = DatasetManifest.from_json(manifest_path.read_text(encoding="utf-8"))
    if root.name != manifest.dataset_version or root.parent.name != manifest.dataset_name:
        raise ValueError("registry path does not match manifest identity")
    raw = archive_path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != manifest.source_sha256:
        raise ValueError("registered dataset archive SHA-256 mismatch")
    _, report = read_game_log(archive_path)
    if (
        report.entries != manifest.entries
        or report.games != manifest.games
        or report.positions_per_game != manifest.positions_per_game
    ):
        raise ValueError("registered dataset contents do not match manifest counts")
    return manifest


def list_registered_datasets(registry_root: str | Path) -> tuple[DatasetManifest, ...]:
    """Return verified manifests in stable order; fail closed on damaged registry entries."""
    root = Path(registry_root)
    if not root.exists():
        return ()
    if not root.is_dir():
        raise ValueError("registry root is not a directory")
    manifests = []
    for name_dir in sorted(root.iterdir(), key=lambda item: item.name):
        if not name_dir.is_dir():
            raise ValueError(f"unexpected file in dataset registry: {name_dir.name}")
        for version_dir in sorted(name_dir.iterdir(), key=lambda item: item.name):
            if not version_dir.is_dir():
                raise ValueError(f"unexpected file in dataset registry: {version_dir}")
            manifests.append(verify_registered_dataset(version_dir))
    return tuple(manifests)
