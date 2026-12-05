"""Manage project directories, local metadata, and dataset imports."""

import hashlib
import json
import os
import shutil
import stat
from datetime import UTC, datetime
from mimetypes import guess_type
from pathlib import Path, PureWindowsPath
from tempfile import NamedTemporaryFile
from threading import RLock
from typing import Literal
from uuid import UUID, uuid4

from pydantic import BaseModel, ConfigDict, JsonValue, ValidationError

from src.schemas.workspace import DatasetInfo, ProjectInfo, validate_runtime_path


_COPY_CHUNK_BYTES = 1024 * 1024
_PROJECT_DIRECTORIES = (
    "control/executions",
    "control/verifications",
    "runtime/data/raw",
    "runtime/data/processed",
    "runtime/notebooks",
    "runtime/artifacts",
    "runtime/verification",
)


class WorkspaceError(RuntimeError):
    """Rejected workspace operation or failure to persist workspace state."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.retryable = False


class _DatasetIndex(BaseModel):
    model_config = ConfigDict(extra="forbid")

    schema_version: Literal[1]
    datasets: dict[UUID, DatasetInfo]


def atomic_write_json(path: Path, payload: dict[str, JsonValue]) -> None:
    """Replace one control file after writing and flushing its temporary sibling."""
    temporary: Path | None = None
    try:
        with NamedTemporaryFile(
            mode="w", encoding="utf-8", newline="\n", dir=path.parent, delete=False,
        ) as handle:
            temporary = Path(handle.name)
            json.dump(payload, handle, ensure_ascii=False, allow_nan=False, indent=2, sort_keys=True)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def _is_link(path: Path, info: os.stat_result) -> bool:
    return stat.S_ISLNK(info.st_mode) or path.is_junction()


class WorkspaceManager:
    """Manage project state under a configured workspace root.

    Each project has a runtime directory served by Jupyter and a separate
    control directory for backend metadata.
    """
    def __init__(self, root: Path) -> None:
        root = root.expanduser()
        if root.is_symlink() or root.is_junction():
            raise WorkspaceError("INVALID_PATH", "Workspace root cannot be a symbolic link.")
        self._root = root.resolve()
        self._lock = RLock()

    def create_project(self, name: str) -> ProjectInfo:
        """Create the project layout and persist its UUID and display name."""
        try:
            project = ProjectInfo(id=uuid4(), name=name, created_at=datetime.now(UTC))
        except ValidationError as error:
            raise WorkspaceError("INVALID_ARGUMENT", "Project name must not be blank.") from error

        with self._lock:
            project_dir = self._managed_path(str(project.id))
            created = False
            try:
                self._root.mkdir(parents=True, exist_ok=True)
                project_dir.mkdir(mode=0o700)
                created = True
                for relative in _PROJECT_DIRECTORIES:
                    (project_dir / relative).mkdir(parents=True, exist_ok=True)
                control = project_dir / "control"
                for collection in ("notebooks", "artifacts", "datasets"):
                    atomic_write_json(control / f"{collection}.json", {
                        "schema_version": 1, collection: {},
                    })
                atomic_write_json(control / "project.json", project.model_dump(mode="json"))
            except (OSError, ValueError) as error:
                if created:
                    try:
                        shutil.rmtree(project_dir)
                    except OSError as cleanup_error:
                        raise WorkspaceError(
                            "PERSISTENCE_FAILED",
                            f"Project {project.id} was only partially initialized and needs reconciliation.",
                        ) from cleanup_error
                raise WorkspaceError("PERSISTENCE_FAILED", "Could not create the project.") from error
        return project

    def get_project(self, project_id: UUID) -> ProjectInfo:
        """Load metadata and verify it belongs to the requested project."""
        metadata = self._managed_path(self._project_component(project_id), "control", "project.json")
        try:
            project = ProjectInfo.model_validate_json(self._read_control_file(metadata))
        except FileNotFoundError as error:
            raise WorkspaceError("NOT_FOUND", "Project was not found.") from error
        except (OSError, ValidationError) as error:
            raise WorkspaceError("PERSISTENCE_FAILED", "Could not read valid project metadata.") from error
        if project.id != project_id:
            raise WorkspaceError("PERSISTENCE_FAILED", "Project metadata ID does not match its directory.")
        return project

    def list_projects(self) -> list[ProjectInfo]:
        """Return projects in creation order."""
        with self._lock:
            root = self._managed_path()
            try:
                entries = list(root.iterdir())
            except FileNotFoundError:
                return []
            except OSError as error:
                raise WorkspaceError("PERSISTENCE_FAILED", "Could not list projects.") from error

            projects = []
            for entry in entries:
                try:
                    project_id = UUID(entry.name)
                except ValueError:
                    continue
                if entry.name == str(project_id):
                    projects.append(self.get_project(project_id))
            return sorted(projects, key=lambda project: (project.created_at, project.id))

    def runtime_root(self, project_id: UUID) -> Path:
        """Return the directory to serve as this project's Jupyter root."""
        self.get_project(project_id)
        return self._required_directory(self._managed_path(str(project_id), "runtime"))

    def control_root(self, project_id: UUID) -> Path:
        """Return the directory for this project's backend metadata."""
        self.get_project(project_id)
        return self._required_directory(self._managed_path(str(project_id), "control"))

    def resolve_runtime_path(self, project_id: UUID, path: str) -> Path:
        """Resolve a project-relative POSIX path within the runtime directory.

        Validate existing components for symlinks. The leaf may be absent,
        so writers must check that the parent directory exists.
        """
        try:
            parts = validate_runtime_path(path).split("/")
        except ValueError as error:
            raise WorkspaceError("INVALID_PATH", str(error)) from error
        if os.name == "nt" and any(
            ":" in part or part.endswith((".", " ")) or PureWindowsPath(part).is_reserved()
            for part in parts
        ):
            raise WorkspaceError("INVALID_PATH", "Runtime path uses a reserved Windows name.")

        runtime = self.runtime_root(project_id)
        return self._managed_path(str(project_id), "runtime", *parts, within=runtime)

    def register_dataset(
        self, project_id: UUID, source: Path, *, filename: str | None = None,
    ) -> DatasetInfo:
        """Import a regular file into data/raw and record its size and SHA-256.

        The destination must be unused. If the index write fails, roll back
        the newly imported file or report that it needs reconciliation.
        """
        filename = source.name if filename is None else filename
        if not isinstance(filename, str) or "/" in filename:
            raise WorkspaceError("INVALID_PATH", "Dataset filename must be a basename.")
        source = self._dataset_source(source)

        with self._lock:
            relative_path = f"data/raw/{filename}"
            destination = self.resolve_runtime_path(project_id, relative_path)
            self._required_directory(destination.parent)
            index_path = self._dataset_index_path(project_id)
            index = self._read_dataset_index(index_path, project_id)
            if destination.exists() or any(item.path == relative_path for item in index.datasets.values()):
                raise WorkspaceError("DATASET_CONFLICT", "A dataset already exists at that path.")
            return self._copy_dataset(project_id, source, relative_path, destination, index_path, index)

    def list_datasets(self, project_id: UUID) -> list[DatasetInfo]:
        """Return registered datasets for the project in import order."""
        with self._lock:
            index_path = self._dataset_index_path(project_id)
            index = self._read_dataset_index(index_path, project_id)
            return sorted(index.datasets.values(), key=lambda item: (item.registered_at, item.id))

    @staticmethod
    def _project_component(project_id: UUID) -> str:
        if not isinstance(project_id, UUID):
            raise WorkspaceError("INVALID_ARGUMENT", "Project ID must be a UUID.")
        return str(project_id)

    def _managed_path(self, *parts: str, within: Path | None = None) -> Path:
        path = self._root.joinpath(*parts)
        current = self._root
        for index, part in enumerate((None, *parts)):
            if part is not None:
                current /= part
            try:
                info = current.lstat()
                is_link = _is_link(current, info)
            except FileNotFoundError:
                break
            except OSError as error:
                raise WorkspaceError("INVALID_PATH", "Could not inspect the managed path.") from error
            if is_link:
                raise WorkspaceError("INVALID_PATH", "Managed paths cannot traverse symbolic links.")
            if index < len(parts) and not stat.S_ISDIR(info.st_mode):
                raise WorkspaceError("INVALID_PATH", "A managed path parent is not a directory.")
        try:
            resolved = path.resolve()
        except (OSError, RuntimeError) as error:
            raise WorkspaceError("INVALID_PATH", "Could not resolve the managed path.") from error
        if not resolved.is_relative_to(within if within is not None else self._root):
            raise WorkspaceError("INVALID_PATH", "Managed path escapes its workspace directory.")
        return path

    @staticmethod
    def _required_directory(path: Path) -> Path:
        if not path.is_dir():
            raise WorkspaceError("PERSISTENCE_FAILED", "A workspace directory is missing or invalid.")
        return path

    @staticmethod
    def _dataset_source(source: Path) -> Path:
        if "\x00" in str(source):
            raise WorkspaceError("INVALID_PATH", "Dataset source path is invalid.")
        source = source.expanduser().absolute()
        try:
            for parent in reversed(source.parents):
                if _is_link(parent, parent.lstat()):
                    raise WorkspaceError("INVALID_PATH", "Dataset source cannot traverse symbolic links.")
            info = source.lstat()
        except FileNotFoundError as error:
            raise WorkspaceError("NOT_FOUND", "Dataset source was not found.") from error
        except OSError as error:
            raise WorkspaceError("PERSISTENCE_FAILED", "Could not inspect the dataset source.") from error
        if _is_link(source, info) or not stat.S_ISREG(info.st_mode):
            raise WorkspaceError("INVALID_PATH", "Dataset source must be a regular file.")
        return source

    def _dataset_index_path(self, project_id: UUID) -> Path:
        self.control_root(project_id)
        return self._managed_path(str(project_id), "control", "datasets.json")

    @staticmethod
    def _read_control_file(path: Path) -> bytes:
        if not stat.S_ISREG(path.lstat().st_mode):
            raise OSError("Workspace metadata must be a regular file")
        return path.read_bytes()

    @staticmethod
    def _read_dataset_index(path: Path, project_id: UUID) -> _DatasetIndex:
        try:
            index = _DatasetIndex.model_validate_json(WorkspaceManager._read_control_file(path))
        except (OSError, ValidationError) as error:
            raise WorkspaceError("PERSISTENCE_FAILED", "Could not read the dataset index.") from error
        paths = set()
        for dataset_id, item in index.datasets.items():
            if item.id != dataset_id or item.project_id != project_id or item.path in paths:
                raise WorkspaceError("PERSISTENCE_FAILED", "Dataset index contains conflicting entries.")
            paths.add(item.path)
        return index

    @staticmethod
    def _copy_dataset(
        project_id: UUID, source: Path, relative_path: str, destination: Path,
        index_path: Path, index: _DatasetIndex,
    ) -> DatasetInfo:
        temporary: Path | None = None
        published = False
        digest = hashlib.sha256()
        size = 0
        try:
            with source.open("rb") as input_file, NamedTemporaryFile(
                mode="wb", dir=destination.parent, delete=False,
            ) as output_file:
                temporary = Path(output_file.name)
                while chunk := input_file.read(_COPY_CHUNK_BYTES):
                    output_file.write(chunk)
                    digest.update(chunk)
                    size += len(chunk)
                output_file.flush()
                os.fsync(output_file.fileno())

            dataset = DatasetInfo(
                id=uuid4(), project_id=project_id, path=relative_path, size_bytes=size,
                sha256=digest.hexdigest(), registered_at=datetime.now(UTC),
                media_type=guess_type(destination.name)[0],
            )
            try:
                os.link(temporary, destination)
            except FileExistsError as error:
                raise WorkspaceError("DATASET_CONFLICT", "A dataset already exists at that path.") from error
            published = True
            index.datasets[dataset.id] = dataset
            atomic_write_json(index_path, index.model_dump(mode="json"))
        except (OSError, ValueError) as error:
            if published:
                try:
                    if destination.is_symlink() or not destination.samefile(temporary):
                        raise OSError("Dataset destination changed after publication")
                    destination.unlink()
                except FileNotFoundError:
                    pass
                except OSError as cleanup_error:
                    raise WorkspaceError(
                        "PERSISTENCE_FAILED", f"An unregistered dataset at {relative_path!r} needs reconciliation.",
                    ) from cleanup_error
            raise WorkspaceError("PERSISTENCE_FAILED", "Could not import the dataset.") from error
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)
        return dataset
