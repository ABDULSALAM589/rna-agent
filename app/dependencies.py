"""FastAPI dependency providers."""

from functools import lru_cache

from agents.pdb_agent import PDBAgent
from agents.experiment_agent import ExperimentAgent
from agents.evaluation_agent import EvaluationAgent
from agents.feature_agent import FeatureAgent
from app.config import get_settings
from graph.workflow import ResearchWorkflow
from experiments.service import ExperimentService
from evaluation.service import EvaluationService
from benchmarks.service import BenchmarkService
from benchmarks.remote_service import RemoteBenchmarkService
from experiments.remote.service import RemoteExecutionService
from dataset_pipeline.stanford import StanfordDatasetService


@lru_cache(maxsize=1)
def _get_workflow_cached() -> ResearchWorkflow:
    return ResearchWorkflow(
        pdb_agent=_get_pdb_agent_cached(),
        experiment_agent=ExperimentAgent(_get_experiment_service_cached()),
        evaluation_agent=EvaluationAgent(_get_evaluation_service_cached()),
        benchmark_service=_get_benchmark_service_cached(),
    )


async def get_workflow() -> ResearchWorkflow:
    """Return the singleton without dispatching a sync dependency to a thread."""
    return _get_workflow_cached()


@lru_cache(maxsize=1)
def _get_pdb_agent_cached() -> PDBAgent:
    return PDBAgent(get_settings())


async def get_pdb_agent() -> PDBAgent:
    return _get_pdb_agent_cached()


@lru_cache(maxsize=1)
def _get_experiment_service_cached() -> ExperimentService:
    return ExperimentService(get_settings())


async def get_experiment_service() -> ExperimentService:
    return _get_experiment_service_cached()


@lru_cache(maxsize=1)
def _get_evaluation_service_cached() -> EvaluationService:
    return EvaluationService(get_settings(), _get_experiment_service_cached())


async def get_evaluation_service() -> EvaluationService:
    return _get_evaluation_service_cached()


@lru_cache(maxsize=1)
def _get_benchmark_service_cached() -> BenchmarkService:
    return BenchmarkService(
        get_settings(), _get_experiment_service_cached(),
        _get_evaluation_service_cached(), _get_pdb_agent_cached().client,
        _get_feature_agent_cached(),
    )


async def get_benchmark_service() -> BenchmarkService:
    return _get_benchmark_service_cached()


@lru_cache(maxsize=1)
def _get_remote_execution_service_cached() -> RemoteExecutionService:
    return RemoteExecutionService(get_settings())


async def get_remote_execution_service() -> RemoteExecutionService:
    return _get_remote_execution_service_cached()


@lru_cache(maxsize=1)
def _get_remote_benchmark_service_cached() -> RemoteBenchmarkService:
    return RemoteBenchmarkService(
        _get_benchmark_service_cached(), _get_experiment_service_cached(),
        _get_remote_execution_service_cached(), _get_feature_agent_cached(),
    )


async def get_remote_benchmark_service() -> RemoteBenchmarkService:
    return _get_remote_benchmark_service_cached()


@lru_cache(maxsize=1)
def _get_feature_agent_cached() -> FeatureAgent:
    return FeatureAgent(get_settings())


async def get_feature_agent() -> FeatureAgent:
    return _get_feature_agent_cached()


@lru_cache(maxsize=1)
def _get_dataset_service_cached() -> StanfordDatasetService:
    return StanfordDatasetService(get_settings())


async def get_dataset_service() -> StanfordDatasetService:
    return _get_dataset_service_cached()
