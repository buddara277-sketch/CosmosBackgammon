import tempfile
import unittest
from pathlib import Path

from cosmos_mega_teacher.contracts import AnalysisRequest, LegalCandidate, Move, PositionSnapshot
from cosmos_mega_teacher.dataset import GameMetadata, PositionRecord
from cosmos_mega_teacher.dataset_io import DatasetEntry, write_jsonl
from cosmos_mega_teacher.registry import (
    DatasetManifest, list_registered_datasets, register_dataset, verify_registered_dataset,
)


def make_entry():
    board = [0] * 24
    board[0] = 15
    board[23] = -15
    game = GameMetadata(
        game_id="registry-game-1", source="generated_test", source_reference="fixture-1",
        engine_version="rules-test", source_commit="fixture-commit",
        white_player_id="white", black_player_id="black", dice_seed=7,
        result="WHITE_WIN", completed=True,
    )
    analysis = AnalysisRequest(
        position_id="registry-game-1-ply-1", game_id=game.game_id,
        position=PositionSnapshot(tuple(board), 0, 0), side_to_move="WHITE",
        dice=(2, 5),
        candidates=(LegalCandidate("candidate-1", (Move(0, 2, 2),)),),
    )
    position = PositionRecord(
        schema_version=1, record_id=analysis.position_id, game_id=game.game_id,
        ply_index=1, analysis=analysis,
    )
    return DatasetEntry(game, position)


class DatasetRegistryTests(unittest.TestCase):
    def make_archive(self, root):
        source = Path(root) / "source.jsonl"
        with source.open("w", encoding="utf-8", newline="\n") as stream:
            write_jsonl([make_entry()], stream)
        return source

    def test_registers_and_verifies_a_versioned_archive(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source = self.make_archive(root)
            registration = register_dataset(source, root / "registry", "opening-set", "v1")
            manifest = verify_registered_dataset(registration.directory)
            self.assertEqual(manifest, registration.manifest)
            self.assertEqual(registration.archive_path.read_bytes(), source.read_bytes())
            self.assertEqual(list_registered_datasets(root / "registry"), (manifest,))

    def test_existing_version_is_never_overwritten(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source = self.make_archive(root)
            registry = root / "registry"
            register_dataset(source, registry, "opening-set", "v1")
            with self.assertRaises(FileExistsError):
                register_dataset(source, registry, "opening-set", "v1")

    def test_verifier_detects_archive_tampering(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source = self.make_archive(root)
            registration = register_dataset(source, root / "registry", "opening-set", "v1")
            with registration.archive_path.open("ab") as archive:
                archive.write(b" ")
            with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                verify_registered_dataset(registration.directory)

    def test_manifest_rejects_duplicate_keys_and_unknown_fields(self):
        with self.assertRaisesRegex(ValueError, "duplicate manifest key"):
            DatasetManifest.from_json('{"schema":"x","schema":"y"}')
        with self.assertRaisesRegex(ValueError, "missing or unknown fields"):
            DatasetManifest.from_json('{"schema":"x"}')

    def test_dataset_name_cannot_escape_registry_root(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source = self.make_archive(root)
            with self.assertRaisesRegex(ValueError, "dataset_name"):
                register_dataset(source, root / "registry", "../outside", "v1")


if __name__ == "__main__":
    unittest.main()
