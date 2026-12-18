from datetime import UTC, datetime, timedelta, timezone
from unittest import TestCase
from uuid import uuid4

from pydantic import ValidationError

from src.schemas.execution import (
    DisplayOutput,
    ExecutionError,
    ExecutionRecord,
    ExecutionRequest,
    ExecutionResult,
    ExecutionStatus,
    KernelHealth,
    NotebookRunResult,
    PersistenceStatus,
    StreamOutput,
    VerificationResult,
    VerificationStatus,
)


REVISION = "a" * 64
TIMESTAMP = datetime(2026, 12, 4, tzinfo=UTC)


def execution(**changes: object) -> ExecutionResult:
    return ExecutionResult.model_validate(
        {
            "execution_id": uuid4(),
            "kernel_id": "kernel-1",
            "kernel_generation": 1,
            "request_msg_id": "request-1",
            "status": ExecutionStatus.SUCCESS,
            "kernel_health": KernelHealth.READY,
            "started_at": TIMESTAMP,
            "finished_at": TIMESTAMP,
            "duration_ms": 0.0,
            **changes,
        }
    )


def record(**changes: object) -> ExecutionRecord:
    return ExecutionRecord.model_validate(
        {
            "execution_id": uuid4(),
            "project_id": uuid4(),
            "notebook_id": uuid4(),
            "cell_id": "cell-1",
            "notebook_revision_before": REVISION,
            "source_sha256": REVISION,
            "created_at": TIMESTAMP,
            "updated_at": TIMESTAMP,
            **changes,
        }
    )


class ExecutionSchemaTests(TestCase):
    def test_request_validation(self) -> None:
        base = {"project_id": uuid4(), "notebook_id": uuid4(), "cell_id": "cell-1"}
        self.assertIsNone(ExecutionRequest.model_validate(base).timeout_seconds)
        for changes in (
            {"project_id": "not-a-uuid"},
            {"cell_id": " "},
            {"expected_revision": "A" * 64},
            {"timeout_seconds": 0},
            {"timeout_seconds": float("inf")},
            {"code": "print(1 + 1)"},
        ):
            with self.subTest(changes=changes), self.assertRaises(ValidationError):
                ExecutionRequest.model_validate({**base, **changes})
        with self.assertRaises(ValidationError):
            ExecutionRequest.model_validate({"project_id": uuid4(), "cell_id": "cell-1"})

    def test_paths_and_timestamps(self) -> None:
        values = {
            "verification_id": uuid4(),
            "project_id": uuid4(),
            "notebook_id": uuid4(),
            "source_revision": REVISION,
            "status": VerificationStatus.PASSED,
            "started_at": "2026-12-04T07:00:00+07:00",
            "finished_at": TIMESTAMP,
            "duration_ms": 0,
            "verified_notebook_path": "notebooks/analysis.ipynb",
            "executed_cells": 1,
        }
        verification = VerificationResult.model_validate(values)
        self.assertEqual(verification.started_at, TIMESTAMP)
        self.assertIs(verification.started_at.tzinfo, UTC)

        for path in (
            "/analysis.ipynb",
            "notebooks/../analysis.ipynb",
            "notebooks/./analysis.ipynb",
            "notebooks\\analysis.ipynb",
            "notebooks//analysis.ipynb",
            "C:analysis.ipynb",
            "notebooks/C:analysis.ipynb",
            "notebooks/analysis.py",
            "notebooks/analysis\x00.ipynb",
        ):
            with self.subTest(path=path), self.assertRaises(ValidationError):
                VerificationResult.model_validate({**values, "verified_notebook_path": path})
        with self.assertRaises(ValidationError):
            VerificationResult.model_validate({**values, "started_at": datetime(2026, 12, 4)})

    def test_outputs_roundtrip_as_json(self) -> None:
        result = execution(
            outputs=[
                {"output_type": "stream", "name": "stdout", "text": "2\n"},
                {
                    "output_type": "display_data",
                    "data": {"application/json": {"n": [1, None]}, "text/plain": "value"},
                },
            ]
        )
        self.assertIsInstance(result.outputs[0], StreamOutput)
        self.assertIsInstance(result.outputs[1], DisplayOutput)
        self.assertEqual(ExecutionResult.model_validate_json(result.model_dump_json()), result)

    def test_rejects_wire_fields_and_non_json_output(self) -> None:
        for raw in (
            {"output_type": "display_data", "data": {"application/json": b"text"}},
            {"output_type": "display_data", "data": {"application/json": [float("nan")]}},
            {"output_type": "display_data", "data": {}, "transient": {"display_id": "d"}},
            {"output_type": "stream", "name": "unknown", "text": "2"},
            {"output_type": "stream", "name": "stdout", "text": "2", "channel": "iopub"},
        ):
            with self.subTest(raw=raw), self.assertRaises(ValidationError):
                execution(outputs=[raw])

    def test_checks_outcome_and_nonnegative_values(self) -> None:
        error = ExecutionError(code="PYTHON_ERROR", message="division by zero")
        for changes in (
            {"error": error},
            {"status": ExecutionStatus.ERROR},
            {"duration_ms": -0.5},
            {"kernel_generation": 0},
            {"execution_count": -1},
            {"output_bytes": -1},
            {"finished_at": TIMESTAMP - timedelta(milliseconds=1)},
        ):
            with self.subTest(changes=changes), self.assertRaises(ValidationError):
                execution(**changes)
        result = execution(
            status=ExecutionStatus.ERROR,
            error=error,
            finished_at=TIMESTAMP.astimezone(timezone(timedelta(hours=7))),
        )
        self.assertEqual(result.finished_at, TIMESTAMP)

    def test_saved_python_error_is_still_a_saved_record(self) -> None:
        error = ExecutionError(code="PYTHON_ERROR", message="division by zero")
        result = execution(status=ExecutionStatus.ERROR, error=error)
        entry = record(
            result=result,
            execution_id=result.execution_id,
            persistence_status=PersistenceStatus.SAVED,
            notebook_revision_after=REVISION,
        )
        self.assertEqual(ExecutionRecord.model_validate_json(entry.model_dump_json()), entry)
        self.assertFalse(
            NotebookRunResult(notebook_id=entry.notebook_id, records=[entry], completed=False).completed
        )
        with self.assertRaises(ValidationError):
            NotebookRunResult(notebook_id=entry.notebook_id, records=[entry], completed=True)

    def test_persistence_constraints(self) -> None:
        for changes in (
            {"persistence_status": PersistenceStatus.SAVED},
            {"persistence_status": PersistenceStatus.CONFLICT},
            {"persistence_status": PersistenceStatus.FAILED},
            {"result": execution()},
        ):
            with self.subTest(changes=changes), self.assertRaises(ValidationError):
                record(**changes)
        self.assertIsNone(record().result)
        self.assertTrue(NotebookRunResult(notebook_id=uuid4(), records=[], completed=True).completed)

    def test_verification_pass_requires_a_nonempty_run(self) -> None:
        values = {
            "verification_id": uuid4(),
            "project_id": uuid4(),
            "notebook_id": uuid4(),
            "source_revision": REVISION,
            "status": VerificationStatus.PASSED,
            "started_at": TIMESTAMP,
            "finished_at": TIMESTAMP,
            "duration_ms": 0,
            "executed_cells": 0,
        }
        with self.assertRaises(ValidationError):
            VerificationResult.model_validate(values)
        passed = VerificationResult.model_validate({**values, "executed_cells": 1})
        self.assertEqual(VerificationResult.model_validate_json(passed.model_dump_json()), passed)
