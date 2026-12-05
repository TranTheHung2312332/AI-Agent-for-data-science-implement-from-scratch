import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime, timedelta, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch
from uuid import uuid4

from pydantic import ValidationError

from src.schemas.workspace import ArtifactInfo, ArtifactKind, DatasetInfo, ProjectInfo
from src.workspace.manager import WorkspaceError, WorkspaceManager, atomic_write_json


class TestWorkspaceManager(TestCase):
    def setUp(self) -> None:
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.temp = Path(temporary.name).resolve()
        self.root = self.temp / "workspaces"
        self.manager = WorkspaceManager(self.root)

    def test_creates_and_reloads_project_layout(self) -> None:
        self.assertEqual(self.manager.list_projects(), [])
        first = self.manager.create_project("demo one")
        second = self.manager.create_project("demo two")
        runtime = self.manager.runtime_root(first.id)
        control = self.manager.control_root(first.id)

        self.assertEqual(runtime, self.root / str(first.id) / "runtime")
        self.assertEqual(control, runtime.parent / "control")
        for relative in ("data/raw", "data/processed", "notebooks", "artifacts", "verification"):
            self.assertTrue((runtime / relative).is_dir())
        for relative in ("executions", "verifications"):
            self.assertTrue((control / relative).is_dir())
        for collection in ("notebooks", "artifacts", "datasets"):
            self.assertEqual(
                json.loads((control / f"{collection}.json").read_text(encoding="utf-8")),
                {"schema_version": 1, collection: {}},
            )

        reloaded = WorkspaceManager(self.root)
        self.assertEqual(reloaded.get_project(first.id), first)
        self.assertEqual(reloaded.list_projects(), [first, second])
        with self.assertRaisesRegex(WorkspaceError, "not found") as error:
            reloaded.get_project(uuid4())
        self.assertEqual(error.exception.code, "NOT_FOUND")

    def test_project_metadata_must_match_directory(self) -> None:
        first = self.manager.create_project("first")
        second = self.manager.create_project("second")
        control = self.manager.control_root(first.id)
        atomic_write_json(control / "project.json", second.model_dump(mode="json"))

        with self.assertRaisesRegex(WorkspaceError, "does not match") as error:
            self.manager.get_project(first.id)
        self.assertEqual(error.exception.code, "PERSISTENCE_FAILED")

    def test_rejects_invalid_paths_and_file_parents(self) -> None:
        project = self.manager.create_project("demo")
        runtime = self.manager.runtime_root(project.id)
        for path in (
            "", "/absolute.ipynb", "../outside", "notebooks/../elsewhere", "notebooks//test.ipynb",
            "notebooks/./test.ipynb", "notebooks\\test.ipynb", "C:/test.ipynb",
            "notebooks/C:test.ipynb", "notebooks/", "notebooks/\x00file.ipynb",
        ):
            with self.subTest(path=path), self.assertRaises(WorkspaceError) as error:
                self.manager.resolve_runtime_path(project.id, path)
            self.assertEqual(error.exception.code, "INVALID_PATH")

        present_file = runtime / "notebooks" / "document.ipynb"
        present_file.touch()
        with self.assertRaisesRegex(WorkspaceError, "parent"):
            self.manager.resolve_runtime_path(project.id, "notebooks/document.ipynb/child")
        absent_file = self.manager.resolve_runtime_path(project.id, "notebooks/missing.ipynb")
        self.assertEqual(absent_file, runtime / "notebooks" / "missing.ipynb")
        self.assertFalse(absent_file.exists())

    def test_rejects_symlink_runtime_project_and_dataset_source(self) -> None:
        first = self.manager.create_project("first")
        second = self.manager.create_project("second")
        runtime = self.manager.runtime_root(first.id)
        control = self.manager.control_root(first.id)
        outside_source = self.temp / "source.csv"
        outside_source.write_text("value\n2\n", encoding="utf-8")
        link = runtime / "notebooks" / "foreign"
        linked_source = self.temp / "alias.csv"
        try:
            link.symlink_to(self.manager.runtime_root(second.id), target_is_directory=True)
            linked_source.symlink_to(outside_source)
        except (OSError, NotImplementedError):
            self.skipTest("Symlink creation is unavailable on this host")

        with self.assertRaisesRegex(WorkspaceError, "symbolic link"):
            self.manager.resolve_runtime_path(first.id, "notebooks/foreign/data")
        with self.assertRaises(WorkspaceError) as error:
            self.manager.register_dataset(first.id, linked_source)
        self.assertEqual(error.exception.code, "INVALID_PATH")

        index = control / "datasets.json"
        index.unlink()
        index.symlink_to(self.manager.control_root(second.id) / "datasets.json")
        with self.assertRaisesRegex(WorkspaceError, "symbolic link"):
            self.manager.list_datasets(first.id)

        alias_id = uuid4()
        (self.root / str(alias_id)).symlink_to(runtime.parent, target_is_directory=True)
        with self.assertRaisesRegex(WorkspaceError, "symbolic link"):
            self.manager.get_project(alias_id)

    def test_imports_bytes_with_metadata_and_rejects_collision(self) -> None:
        first = self.manager.create_project("first")
        second = self.manager.create_project("second")
        source = self.temp / "sample.csv"
        content = b"value\n" + b"123\r\n" * 300_000
        source.write_bytes(content)

        dataset = self.manager.register_dataset(first.id, source, filename="import.csv")
        self.assertEqual(dataset.path, "data/raw/import.csv")
        self.assertEqual(dataset.project_id, first.id)
        self.assertEqual(dataset.size_bytes, len(content))
        self.assertEqual(dataset.sha256, hashlib.sha256(content).hexdigest())
        self.assertEqual(dataset.media_type, "text/csv")
        destination = self.manager.resolve_runtime_path(first.id, dataset.path)
        self.assertEqual(destination.read_bytes(), content)
        self.assertEqual(WorkspaceManager(self.root).list_datasets(first.id), [dataset])
        self.assertEqual(self.manager.list_datasets(second.id), [])

        source.write_bytes(b"replacement")
        with self.assertRaises(WorkspaceError) as error:
            self.manager.register_dataset(first.id, source, filename="import.csv")
        self.assertEqual(error.exception.code, "DATASET_CONFLICT")
        self.assertEqual(destination.read_bytes(), content)
        self.assertEqual(self.manager.list_datasets(first.id), [dataset])

    def test_dataset_index_write_failure_rolls_back_the_new_file(self) -> None:
        project = self.manager.create_project("demo")
        source = self.temp / "input.csv"
        source.write_text("value\n2\n", encoding="utf-8")

        with patch("src.workspace.manager.os.replace", side_effect=OSError("write failed")):
            with self.assertRaises(WorkspaceError) as error:
                self.manager.register_dataset(project.id, source)
        self.assertEqual(error.exception.code, "PERSISTENCE_FAILED")
        self.assertEqual(self.manager.list_datasets(project.id), [])
        self.assertEqual(list((self.manager.runtime_root(project.id) / "data" / "raw").iterdir()), [])

    def test_duplicate_imports_are_serialized(self) -> None:
        project = self.manager.create_project("demo")
        source = self.temp / "input.csv"
        source.write_text("value\n2\n", encoding="utf-8")

        def register() -> DatasetInfo | str:
            try:
                return self.manager.register_dataset(project.id, source)
            except WorkspaceError as error:
                return error.code

        with ThreadPoolExecutor(max_workers=2) as executor:
            results = list(executor.map(lambda _: register(), range(2)))
        self.assertEqual(results.count("DATASET_CONFLICT"), 1)
        self.assertEqual(len(self.manager.list_datasets(project.id)), 1)

    def test_workspace_model_invariants(self) -> None:
        timestamp = datetime(2026, 12, 4, 8, tzinfo=timezone(timedelta(hours=7)))
        project = ProjectInfo(id=uuid4(), name="demo", created_at=timestamp)
        self.assertIs(project.created_at.tzinfo, UTC)
        self.assertEqual(ProjectInfo.model_validate_json(project.model_dump_json()), project)
        with self.assertRaises(ValidationError):
            ProjectInfo(id=uuid4(), name="demo", created_at=datetime(2026, 12, 4))
        with self.assertRaises(ValidationError):
            DatasetInfo(
                id=uuid4(), project_id=project.id, path="data/processed/input.csv", size_bytes=0,
                sha256="0" * 64, registered_at=timestamp,
            )
        with self.assertRaises(ValidationError):
            ArtifactInfo(
                id=uuid4(), project_id=project.id, path="artifacts/figure.png", media_type="image/png",
                size_bytes=0, sha256="A" * 64, created_at=timestamp, kind=ArtifactKind.FIGURE,
            )
