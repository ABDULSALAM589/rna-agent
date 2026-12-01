"""Database operations kept outside agent nodes."""

from datetime import datetime, timezone
import json

from sqlalchemy import select

from app.schemas import ChatResponse
from database.models import (
    APICache, BenchmarkResult, BenchmarkRun, BenchmarkTarget,
    Evaluation, Experiment, FeatureArtifact, RemoteJob, ResearchQuery,
)
from database.session import session_factory


def save_research_query(response: ChatResponse, query: str) -> None:
    with session_factory() as session:
        session.add(
            ResearchQuery(
                session_id=response.session_id,
                query=query,
                intent=response.intent,
                response=response.answer,
            )
        )
        session.commit()


def get_cached_json(provider: str, cache_key: str) -> dict | None:
    now = datetime.now(timezone.utc)
    with session_factory() as session:
        item = session.scalar(
            select(APICache).where(
                APICache.provider == provider, APICache.cache_key == cache_key
            )
        )
        if item is None:
            return None
        expires_at = item.expires_at
        if expires_at.tzinfo is None:
            expires_at = expires_at.replace(tzinfo=timezone.utc)
        if expires_at <= now:
            session.delete(item)
            session.commit()
            return None
        return json.loads(item.response_json)


def set_cached_json(
    provider: str, cache_key: str, value: dict, expires_at: datetime
) -> None:
    with session_factory() as session:
        item = session.scalar(select(APICache).where(APICache.cache_key == cache_key))
        if item is None:
            item = APICache(
                provider=provider,
                cache_key=cache_key,
                response_json=json.dumps(value),
                expires_at=expires_at,
            )
            session.add(item)
        else:
            item.provider = provider
            item.response_json = json.dumps(value)
            item.expires_at = expires_at
        session.commit()


def create_experiment(
    *,
    name: str,
    model_name: str,
    model_version: str,
    execution_mode: str,
    sequence: str,
    parameters: dict,
    max_retries: int,
    execution_backend: str = "local",
) -> Experiment:
    with session_factory() as session:
        experiment = Experiment(
            name=name,
            model_name=model_name,
            model_version=model_version,
            execution_mode=execution_mode,
            execution_backend=execution_backend,
            sequence=sequence,
            parameters_json=json.dumps(parameters, sort_keys=True),
            max_retries=max_retries,
        )
        session.add(experiment)
        session.commit()
        session.refresh(experiment)
        return experiment


def get_experiment(experiment_id: int) -> Experiment | None:
    with session_factory() as session:
        return session.get(Experiment, experiment_id)


def list_experiments() -> list[Experiment]:
    with session_factory() as session:
        return list(
            session.scalars(select(Experiment).order_by(Experiment.created_at.desc()))
        )


def mark_experiment_running(experiment_id: int) -> Experiment:
    now = datetime.now(timezone.utc)
    with session_factory() as session:
        experiment = session.get(Experiment, experiment_id)
        if experiment is None:
            raise LookupError("Experiment not found.")
        experiment.status = "running"
        experiment.attempt_count += 1
        experiment.started_at = now
        experiment.completed_at = None
        experiment.exit_code = None
        experiment.error_message = None
        experiment.stdout_text = None
        experiment.stderr_text = None
        session.commit()
        session.refresh(experiment)
        return experiment


def finish_experiment(
    experiment_id: int,
    *,
    status: str,
    exit_code: int | None,
    stdout: str,
    stderr: str,
    error_message: str | None,
    output_path: str | None,
    runtime_seconds: float | None = None,
    peak_memory_mb: float | None = None,
) -> Experiment:
    if status not in {"completed", "failed", "timed_out"}:
        raise ValueError("Invalid terminal experiment status.")
    with session_factory() as session:
        experiment = session.get(Experiment, experiment_id)
        if experiment is None:
            raise LookupError("Experiment not found.")
        experiment.status = status
        experiment.exit_code = exit_code
        experiment.stdout_text = stdout
        experiment.stderr_text = stderr
        experiment.error_message = error_message
        experiment.output_path = output_path
        experiment.runtime_seconds = runtime_seconds
        experiment.peak_memory_mb = peak_memory_mb
        experiment.completed_at = datetime.now(timezone.utc)
        session.commit()
        session.refresh(experiment)
        return experiment


def create_evaluation(**values) -> Evaluation:
    with session_factory() as session:
        evaluation = Evaluation(**values)
        session.add(evaluation)
        session.commit()
        session.refresh(evaluation)
        return evaluation


def get_evaluation(evaluation_id: int) -> Evaluation | None:
    with session_factory() as session:
        return session.get(Evaluation, evaluation_id)


def list_evaluations() -> list[Evaluation]:
    with session_factory() as session:
        return list(
            session.scalars(select(Evaluation).order_by(Evaluation.created_at.desc()))
        )


def create_benchmark_target(**values) -> BenchmarkTarget:
    with session_factory() as session:
        item = BenchmarkTarget(**values)
        session.add(item)
        session.commit()
        session.refresh(item)
        return item


def get_benchmark_target(target_id: int) -> BenchmarkTarget | None:
    with session_factory() as session:
        return session.get(BenchmarkTarget, target_id)


def list_benchmark_targets() -> list[BenchmarkTarget]:
    with session_factory() as session:
        return list(session.scalars(select(BenchmarkTarget).order_by(BenchmarkTarget.created_at.desc())))


def update_benchmark_template_assessment(target_id: int, **values) -> BenchmarkTarget:
    with session_factory() as session:
        item = session.get(BenchmarkTarget, target_id)
        if item is None:
            raise LookupError("Benchmark target not found.")
        for key, value in values.items():
            setattr(item, key, value)
        session.commit()
        session.refresh(item)
        return item


def delete_benchmark_target(target_id: int) -> None:
    with session_factory() as session:
        item = session.get(BenchmarkTarget, target_id)
        if item is None:
            raise LookupError("Benchmark target not found.")
        session.delete(item)
        session.commit()


def create_benchmark_run(**values) -> BenchmarkRun:
    with session_factory() as session:
        item = BenchmarkRun(**values)
        session.add(item)
        session.commit()
        session.refresh(item)
        return item


def get_benchmark_run(run_id: int) -> BenchmarkRun | None:
    with session_factory() as session:
        return session.get(BenchmarkRun, run_id)


def list_benchmark_runs() -> list[BenchmarkRun]:
    with session_factory() as session:
        return list(session.scalars(select(BenchmarkRun).order_by(BenchmarkRun.created_at.desc())))


def create_benchmark_result(**values) -> BenchmarkResult:
    with session_factory() as session:
        item = BenchmarkResult(**values)
        session.add(item)
        session.commit()
        session.refresh(item)
        return item


def get_benchmark_result(result_id: int) -> BenchmarkResult | None:
    with session_factory() as session:
        return session.get(BenchmarkResult, result_id)


def update_benchmark_result(result_id: int, **values) -> BenchmarkResult:
    with session_factory() as session:
        item = session.get(BenchmarkResult, result_id)
        if item is None:
            raise LookupError("Benchmark result not found.")
        for key, value in values.items():
            setattr(item, key, value)
        session.commit()
        session.refresh(item)
        return item


def list_benchmark_results(run_id: int) -> list[BenchmarkResult]:
    with session_factory() as session:
        query = select(BenchmarkResult).where(BenchmarkResult.benchmark_run_id == run_id).order_by(BenchmarkResult.id)
        return list(session.scalars(query))


def find_completed_benchmark_result(
    target_id: int, model_name: str
) -> BenchmarkResult | None:
    """Return the newest fully evaluated result suitable for demo reuse."""
    with session_factory() as session:
        query = (
            select(BenchmarkResult)
            .where(
                BenchmarkResult.target_id == target_id,
                BenchmarkResult.model_name == model_name,
                BenchmarkResult.status == "completed",
                BenchmarkResult.evaluation_id.is_not(None),
            )
            .order_by(BenchmarkResult.id.desc())
        )
        return session.scalars(query).first()


def create_remote_job(**values) -> RemoteJob:
    with session_factory() as session:
        item = RemoteJob(**values)
        session.add(item)
        session.commit()
        session.refresh(item)
        return item


def get_remote_job(job_id: int) -> RemoteJob | None:
    with session_factory() as session:
        return session.get(RemoteJob, job_id)


def list_remote_jobs(
    *, benchmark_run_id: int | None = None, experiment_id: int | None = None
) -> list[RemoteJob]:
    with session_factory() as session:
        query = select(RemoteJob).order_by(RemoteJob.created_at.desc())
        if benchmark_run_id is not None:
            query = query.where(RemoteJob.benchmark_run_id == benchmark_run_id)
        if experiment_id is not None:
            query = query.where(RemoteJob.experiment_id == experiment_id)
        return list(session.scalars(query))


def update_remote_job(job_id: int, **values) -> RemoteJob:
    with session_factory() as session:
        item = session.get(RemoteJob, job_id)
        if item is None:
            raise LookupError("Remote job not found.")
        for key, value in values.items():
            setattr(item, key, value)
        session.commit()
        session.refresh(item)
        return item


def update_benchmark_run(run_id: int, **values) -> BenchmarkRun:
    with session_factory() as session:
        item = session.get(BenchmarkRun, run_id)
        if item is None:
            raise LookupError("Benchmark run not found.")
        for key, value in values.items():
            setattr(item, key, value)
        session.commit()
        session.refresh(item)
        return item


def create_feature_artifact(**values) -> FeatureArtifact:
    with session_factory() as session:
        item = FeatureArtifact(**values)
        session.add(item)
        session.commit()
        session.refresh(item)
        return item


def list_feature_artifacts(target_id: int | None = None) -> list[FeatureArtifact]:
    with session_factory() as session:
        query = select(FeatureArtifact).order_by(FeatureArtifact.created_at.desc())
        if target_id is not None:
            query = query.where(FeatureArtifact.target_id == target_id)
        return list(session.scalars(query))


def finish_benchmark_run(run_id: int, *, completed_jobs: int, failed_jobs: int) -> BenchmarkRun:
    with session_factory() as session:
        item = session.get(BenchmarkRun, run_id)
        if item is None:
            raise LookupError("Benchmark run not found.")
        item.completed_jobs = completed_jobs
        item.failed_jobs = failed_jobs
        item.status = "completed" if failed_jobs == 0 else "completed_with_failures"
        item.completed_at = datetime.now(timezone.utc)
        session.commit()
        session.refresh(item)
        return item


def update_benchmark_run_trace(run_id: int, trace: list[dict]) -> BenchmarkRun:
    with session_factory() as session:
        item = session.get(BenchmarkRun, run_id)
        if item is None:
            raise LookupError("Benchmark run not found.")
        item.agent_trace_json = json.dumps(trace)
        session.commit()
        session.refresh(item)
        return item
