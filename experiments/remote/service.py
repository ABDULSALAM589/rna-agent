"""Persistent remote prediction/evaluation submission and artifact sync."""

from __future__ import annotations

from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path

from app.config import Settings
from app.schemas import RemoteBackendCapability, RemoteJobResponse
from database import crud
from database.models import RemoteJob
from experiments.remote.backends import KaggleBackend, SimulatorBackend
from experiments.remote.packaging import RemoteJobPackager
from experiments.runners import SubprocessRunner


class RemoteExecutionService:
    def __init__(self, settings: Settings):
        self.settings = settings
        runner = SubprocessRunner(settings.experiment_log_max_chars)
        self.backends = {
            "kaggle": KaggleBackend(settings, runner),
            "simulator": SimulatorBackend(settings, runner),
        }
        self.packager = RemoteJobPackager(settings)

    def capabilities(self) -> list[RemoteBackendCapability]:
        rows = []
        for backend in self.backends.values():
            available, message = backend.capability()
            rows.append(RemoteBackendCapability(
                name=backend.name, available=available, message=message,
                production=backend.production,
            ))
        return rows

    async def submit_prediction(
        self, *, backend_name: str, accelerator: str, experiment_id: int,
        benchmark_run_id: int | None, benchmark_result_id: int | None,
        target_id: int | None, model_name: str, model_version: str,
        sequence: str, parameters: dict, feature_paths: list[Path] | None = None,
    ) -> RemoteJobResponse:
        backend = self._backend(backend_name)
        ready, message = backend.capability()
        if not ready:
            raise RuntimeError(message)
        runtime = self.settings.remote_model_runtime(model_name)
        if model_name != "mock-rna-helix" and (
            not runtime["sources"] or not runtime["command"]
        ):
            raise ValueError(
                f"Remote model {model_name!r} has no complete fixed runtime. "
                "Configure KAGGLE_MODEL_SOURCES and KAGGLE_MODEL_COMMANDS first."
            )
        placeholder = crud.create_remote_job(
            experiment_id=experiment_id, benchmark_run_id=benchmark_run_id,
            benchmark_result_id=benchmark_result_id, target_id=target_id,
            parent_job_id=None, stage="prediction", backend=backend_name,
            status="packaging", accelerator=accelerator, package_path="pending",
            max_retries=1,
        )
        package, manifest = self.packager.prediction(
            job_id=placeholder.id, model_name=model_name, model_version=model_version,
            sequence=sequence, parameters=parameters, accelerator=accelerator,
            feature_paths=feature_paths,
        )
        output = package.parent / "output"
        job = crud.update_remote_job(
            placeholder.id, status="packaged", package_path=str(package),
            output_path=str(output), request_manifest_json=json.dumps(manifest),
        )
        try:
            remote_ref = await backend.submit(package, output, accelerator)
            job = crud.update_remote_job(
                job.id, status="submitted", remote_ref=remote_ref,
                attempt_count=job.attempt_count + 1,
                submitted_at=datetime.now(timezone.utc),
            )
        except Exception as exc:
            job = crud.update_remote_job(
                job.id, status="failed", error_message=f"{type(exc).__name__}: {exc}",
                completed_at=datetime.now(timezone.utc),
            )
        return self.response(job)

    async def submit_evaluation(
        self, *, backend_name: str, accelerator: str, experiment_id: int,
        benchmark_run_id: int, benchmark_result_id: int, target_id: int,
        parent_job_id: int, predicted_path: Path, reference_path: Path,
        reference_filename: str, reference_chain: str, atom_name: str,
    ) -> RemoteJobResponse:
        backend = self._backend(backend_name)
        ready, message = backend.capability()
        if not ready:
            raise RuntimeError(message)
        placeholder = crud.create_remote_job(
            experiment_id=experiment_id, benchmark_run_id=benchmark_run_id,
            benchmark_result_id=benchmark_result_id, target_id=target_id,
            parent_job_id=parent_job_id, stage="evaluation", backend=backend_name,
            status="packaging", accelerator=accelerator, package_path="pending",
            max_retries=1,
        )
        package, manifest = self.packager.evaluation(
            job_id=placeholder.id, predicted_path=predicted_path,
            reference_path=reference_path, reference_filename=reference_filename,
            reference_chain=reference_chain, atom_name=atom_name,
            accelerator=accelerator,
        )
        output = package.parent / "output"
        job = crud.update_remote_job(
            placeholder.id, status="packaged", package_path=str(package),
            output_path=str(output), request_manifest_json=json.dumps(manifest),
        )
        try:
            remote_ref = await backend.submit(package, output, accelerator)
            job = crud.update_remote_job(
                job.id, status="submitted", remote_ref=remote_ref,
                attempt_count=job.attempt_count + 1,
                submitted_at=datetime.now(timezone.utc),
            )
        except Exception as exc:
            job = crud.update_remote_job(
                job.id, status="failed", error_message=f"{type(exc).__name__}: {exc}",
                completed_at=datetime.now(timezone.utc),
            )
        return self.response(job)

    async def sync(self, job_id: int) -> RemoteJobResponse:
        job = crud.get_remote_job(job_id)
        if job is None:
            raise LookupError("Remote job not found.")
        if job.status in {"completed", "failed", "cancelled"} and job.synced_at:
            return self.response(job)
        backend = self._backend(job.backend)
        output = Path(job.output_path or "")
        output.mkdir(parents=True, exist_ok=True)
        try:
            state = await backend.state(job.remote_ref or "", output)
            values = {"status": state.status, "logs_text": state.logs}
            if state.status == "running" and job.started_at is None:
                values["started_at"] = datetime.now(timezone.utc)
            if state.status == "failed":
                if job.attempt_count <= job.max_retries:
                    remote_ref = await backend.submit(
                        Path(job.package_path), output, job.accelerator
                    )
                    values.update(
                        status="submitted", remote_ref=remote_ref,
                        attempt_count=job.attempt_count + 1,
                        submitted_at=datetime.now(timezone.utc),
                        error_message=(state.error or "Remote attempt failed.") + " Retrying once.",
                    )
                else:
                    values.update(error_message=state.error, completed_at=datetime.now(timezone.utc))
            if state.status == "completed":
                await backend.download(job.remote_ref or "", output)
                result = self._validate_output(job, output)
                values.update(
                    result_manifest_json=json.dumps(result),
                    completed_at=datetime.now(timezone.utc),
                    synced_at=datetime.now(timezone.utc), error_message=None,
                )
            job = crud.update_remote_job(job.id, **values)
        except Exception as exc:
            job = crud.update_remote_job(
                job.id,
                status=(job.status if job.status in {"submitted", "queued", "running"} else "submitted"),
                error_message=(
                    f"Transient synchronization error ({type(exc).__name__}): {exc}. "
                    "The remote job was not marked terminal; sync again."
                ),
            )
        return self.response(job)

    def list(
        self, *, benchmark_run_id: int | None = None, experiment_id: int | None = None
    ) -> list[RemoteJobResponse]:
        return [self.response(item) for item in crud.list_remote_jobs(
            benchmark_run_id=benchmark_run_id, experiment_id=experiment_id
        )]

    def output_artifact(self, job_id: int, filename: str) -> Path:
        job = crud.get_remote_job(job_id)
        if job is None or job.status != "completed" or not job.output_path:
            raise LookupError("Completed remote job artifact is unavailable.")
        allowed = {"predicted_structure.pdb", "metrics.json", "result_manifest.json"}
        if filename not in allowed:
            raise LookupError("Remote artifact is not part of the public contract.")
        path = (Path(job.output_path) / filename).resolve()
        root = self.settings.remote_job_dir.resolve()
        if root not in path.parents or not path.is_file():
            raise LookupError("Remote artifact is unavailable.")
        return path

    def _validate_output(self, job: RemoteJob, output: Path) -> dict:
        manifest_path = output / "result_manifest.json"
        if not manifest_path.is_file():
            raise RuntimeError("Remote output has no result_manifest.json.")
        result = json.loads(manifest_path.read_text())
        request = json.loads(job.request_manifest_json)
        if result.get("stage") != job.stage or result.get("status") != "completed":
            raise RuntimeError("Remote result contract stage/status mismatch.")
        if result.get("request_checksum") != request.get("request_checksum"):
            raise RuntimeError("Remote result does not match the submitted request.")
        for filename, expected in result.get("artifacts", {}).items():
            if Path(filename).name != filename:
                raise RuntimeError("Remote result contains an unsafe artifact name.")
            artifact = output / filename
            if not artifact.is_file() or sha256(artifact.read_bytes()).hexdigest() != expected:
                raise RuntimeError(f"Remote artifact checksum failed: {filename}.")
        required = "predicted_structure.pdb" if job.stage == "prediction" else "metrics.json"
        if required not in result.get("artifacts", {}):
            raise RuntimeError(f"Remote output is missing {required}.")
        return result

    def _backend(self, name: str):
        try:
            return self.backends[name]
        except KeyError as exc:
            raise ValueError(f"Unknown remote backend {name!r}.") from exc

    @staticmethod
    def response(item: RemoteJob) -> RemoteJobResponse:
        return RemoteJobResponse(
            id=item.id, experiment_id=item.experiment_id,
            benchmark_run_id=item.benchmark_run_id,
            benchmark_result_id=item.benchmark_result_id, target_id=item.target_id,
            parent_job_id=item.parent_job_id, stage=item.stage, backend=item.backend,
            status=item.status, accelerator=item.accelerator,
            remote_ref=item.remote_ref, error_message=item.error_message,
            attempt_count=item.attempt_count, max_retries=item.max_retries,
            request_manifest=json.loads(item.request_manifest_json or "{}"),
            result_manifest=json.loads(item.result_manifest_json or "{}"),
            logs=item.logs_text, submitted_at=item.submitted_at,
            started_at=item.started_at, completed_at=item.completed_at,
            synced_at=item.synced_at, created_at=item.created_at,
            updated_at=item.updated_at,
        )
