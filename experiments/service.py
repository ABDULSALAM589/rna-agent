"""Experiment lifecycle, failure capture, retry policy, and artifacts."""

from __future__ import annotations

import json
from pathlib import Path

from app.config import Settings
from app.schemas import (
    ExperimentCreateRequest,
    ExperimentModelResponse,
    ExperimentResponse,
)
from database import crud
from database.models import Experiment
from experiments.registry import ModelRegistry
from experiments.runners import SubprocessRunner
from tools.rcsb import normalize_rna_sequence


class ExperimentConflictError(RuntimeError):
    pass


class ExperimentService:
    def __init__(
        self,
        settings: Settings,
        *,
        registry: ModelRegistry | None = None,
        runner: SubprocessRunner | None = None,
    ):
        self.settings = settings
        self.registry = registry or ModelRegistry(settings)
        self.runner = runner or SubprocessRunner(settings.experiment_log_max_chars)

    def models(self) -> list[ExperimentModelResponse]:
        responses = []
        for item in self.registry.list():
            available, message = item.availability()
            responses.append(ExperimentModelResponse(
                name=item.name,
                version=item.version,
                description=item.description,
                execution_mode=item.execution_mode,
                parameters=item.parameter_schema,
                available=available,
                availability_message=message,
                resource_note=item.resource_note,
                required_features=list(getattr(item, "required_features", ())),
                optional_features=list(getattr(item, "optional_features", ())),
                input_note=getattr(item, "input_note", None),
            ))
        return responses

    async def create_and_run(self, request: ExperimentCreateRequest) -> ExperimentResponse:
        sequence = normalize_rna_sequence(request.sequence, minimum_length=3)
        if len(sequence) > 9_999:
            raise ValueError("The Phase 4 PDB artifact supports at most 9,999 nucleotides.")
        adapter = self.registry.get(request.model_name)
        adapter.ensure_available()
        parameters = adapter.validate_parameters(request.parameters)
        retries = (
            self.settings.experiment_max_retries
            if request.max_retries is None
            else request.max_retries
        )
        experiment = crud.create_experiment(
            name=request.name.strip(),
            model_name=adapter.name,
            model_version=adapter.version,
            execution_mode=adapter.execution_mode,
            sequence=sequence,
            parameters=parameters,
            max_retries=retries,
            execution_backend="local",
        )
        return await self._run(experiment, retry=False)

    def create_remote_record(self, request: ExperimentCreateRequest, backend: str) -> Experiment:
        """Validate model inputs without requiring the model to be installed locally."""
        sequence = normalize_rna_sequence(request.sequence, minimum_length=3)
        if len(sequence) > 9_999:
            raise ValueError("The PDB artifact contract supports at most 9,999 nucleotides.")
        adapter = self.registry.get(request.model_name)
        parameters = adapter.validate_parameters(request.parameters)
        return crud.create_experiment(
            name=request.name.strip(), model_name=adapter.name,
            model_version=adapter.version, execution_mode="remote",
            execution_backend=backend, sequence=sequence, parameters=parameters,
            max_retries=request.max_retries or 0,
        )

    def finish_remote_prediction(
        self, experiment_id: int, source: Path, result_manifest: dict
    ) -> ExperimentResponse:
        experiment = crud.get_experiment(experiment_id)
        if experiment is None:
            raise LookupError("Experiment not found.")
        destination = self._workdir(experiment_id) / "predicted_structure.pdb"
        destination.write_bytes(source.read_bytes())
        self._validate_artifact(destination)
        finished = crud.finish_experiment(
            experiment_id, status="completed", exit_code=0,
            stdout="Remote artifact synchronized and checksum-validated.", stderr="",
            error_message=None, output_path=str(destination.resolve()),
            runtime_seconds=result_manifest.get("runtime_seconds"),
            peak_memory_mb=result_manifest.get("peak_memory_mb"),
        )
        return self.to_response(finished)

    def fail_remote_prediction(self, experiment_id: int, error: str) -> ExperimentResponse:
        item = crud.get_experiment(experiment_id)
        if item is None:
            raise LookupError("Experiment not found.")
        if item.status in {"failed", "completed"}:
            return self.to_response(item)
        return self.to_response(crud.finish_experiment(
            experiment_id, status="failed", exit_code=None, stdout="", stderr="",
            error_message=error, output_path=None,
        ))

    async def retry(self, experiment_id: int) -> ExperimentResponse:
        experiment = crud.get_experiment(experiment_id)
        if experiment is None:
            raise LookupError("Experiment not found.")
        return await self._run(experiment, retry=True)

    async def _run(self, experiment: Experiment, *, retry: bool) -> ExperimentResponse:
        if experiment.status == "running":
            raise ExperimentConflictError("The experiment is already running.")
        if retry:
            if experiment.status not in {"failed", "timed_out"}:
                raise ExperimentConflictError("Only failed or timed-out experiments can be retried.")
            if experiment.attempt_count > experiment.max_retries:
                raise ExperimentConflictError("The configured retry allowance is exhausted.")
        elif experiment.status != "queued":
            raise ExperimentConflictError("Only queued experiments can be started.")

        adapter = self.registry.get(experiment.model_name)
        parameters = json.loads(experiment.parameters_json)
        workdir = self._workdir(experiment.id)
        prepared = adapter.prepare(workdir, experiment.sequence, parameters)
        running = crud.mark_experiment_running(experiment.id)
        try:
            result = await self.runner.run(
                prepared.command,
                cwd=workdir,
                timeout_seconds=(
                    adapter.timeout_seconds
                    if adapter.timeout_seconds is not None
                    else self.settings.experiment_timeout_seconds
                ),
            )
            self._write_attempt_logs(workdir, running.attempt_count, result.stdout, result.stderr)
            if result.timed_out:
                finished = crud.finish_experiment(
                    experiment.id,
                    status="timed_out",
                    exit_code=None,
                    stdout=result.stdout,
                    stderr=result.stderr,
                    error_message=(
                        "Execution exceeded the configured model timeout."
                    ),
                    output_path=None,
                    runtime_seconds=result.duration_seconds,
                    peak_memory_mb=result.peak_memory_mb,
                )
            elif not result.succeeded:
                finished = crud.finish_experiment(
                    experiment.id,
                    status="failed",
                    exit_code=result.exit_code,
                    stdout=result.stdout,
                    stderr=result.stderr,
                    error_message=f"Model process exited with code {result.exit_code}.",
                    output_path=None,
                    runtime_seconds=result.duration_seconds,
                    peak_memory_mb=result.peak_memory_mb,
                )
            else:
                self._validate_artifact(prepared.output_path)
                finished = crud.finish_experiment(
                    experiment.id,
                    status="completed",
                    exit_code=result.exit_code,
                    stdout=result.stdout,
                    stderr=result.stderr,
                    error_message=None,
                    output_path=str(prepared.output_path.resolve()),
                    runtime_seconds=result.duration_seconds,
                    peak_memory_mb=result.peak_memory_mb,
                )
        except Exception as exc:
            finished = crud.finish_experiment(
                experiment.id,
                status="failed",
                exit_code=None,
                stdout="",
                stderr="",
                error_message=f"{type(exc).__name__}: {exc}",
                output_path=None,
            )
        return self.to_response(finished)

    def get(self, experiment_id: int) -> ExperimentResponse:
        experiment = crud.get_experiment(experiment_id)
        if experiment is None:
            raise LookupError("Experiment not found.")
        return self.to_response(experiment)

    def list(self) -> list[ExperimentResponse]:
        return [self.to_response(item) for item in crud.list_experiments()]

    def artifact(self, experiment_id: int) -> Path:
        experiment = crud.get_experiment(experiment_id)
        if experiment is None:
            raise LookupError("Experiment not found.")
        if experiment.status != "completed" or not experiment.output_path:
            raise LookupError("This experiment has no completed structure artifact.")
        path = Path(experiment.output_path).resolve()
        root = self.settings.experiment_dir.resolve()
        if root not in path.parents or path.name != "predicted_structure.pdb" or not path.is_file():
            raise LookupError("The structure artifact is unavailable.")
        return path

    def to_response(self, item: Experiment) -> ExperimentResponse:
        return ExperimentResponse(
            id=item.id,
            name=item.name,
            model_name=item.model_name,
            model_version=item.model_version,
            execution_mode=item.execution_mode,
            execution_backend=getattr(item, "execution_backend", "local") or "local",
            sequence=item.sequence,
            sequence_length=len(item.sequence),
            parameters=json.loads(item.parameters_json),
            status=item.status,
            attempt_count=item.attempt_count,
            max_retries=item.max_retries,
            exit_code=item.exit_code,
            error_message=item.error_message,
            stdout=item.stdout_text,
            stderr=item.stderr_text,
            structure_url=(
                f"/experiments/{item.id}/structure"
                if item.status == "completed" and item.output_path
                else None
            ),
            runtime_seconds=getattr(item, "runtime_seconds", None),
            peak_memory_mb=getattr(item, "peak_memory_mb", None),
            started_at=item.started_at,
            completed_at=item.completed_at,
            created_at=item.created_at,
            updated_at=item.updated_at,
        )

    def _workdir(self, experiment_id: int) -> Path:
        path = (self.settings.experiment_dir / str(experiment_id)).resolve()
        root = self.settings.experiment_dir.resolve()
        if root not in path.parents:
            raise ValueError("Invalid experiment path.")
        path.mkdir(parents=True, exist_ok=True)
        return path

    def _validate_artifact(self, path: Path) -> None:
        if not path.is_file():
            raise RuntimeError("The model completed without producing a structure artifact.")
        if path.stat().st_size > self.settings.experiment_max_output_mb * 1024 * 1024:
            raise RuntimeError("The structure artifact exceeds the configured size limit.")
        first_line = path.open(errors="replace").readline().strip()
        if not first_line.startswith(("HEADER", "ATOM", "HETATM", "MODEL")):
            raise RuntimeError("The generated artifact is not recognizable PDB text.")

    @staticmethod
    def _write_attempt_logs(workdir: Path, attempt: int, stdout: str, stderr: str) -> None:
        (workdir / f"attempt-{attempt}.stdout.log").write_text(stdout)
        (workdir / f"attempt-{attempt}.stderr.log").write_text(stderr)
