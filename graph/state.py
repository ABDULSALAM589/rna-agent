"""State passed between LangGraph nodes."""

from typing import Any, TypedDict

from tools.models import PaperResult
from tools.pdb_models import PDBMatch
from app.schemas import BenchmarkRunResponse, ExperimentResponse


class AgentState(TypedDict, total=False):
    user_query: str
    session_id: str
    intent: str
    selected_agents: list[str]
    tools_used: list[str]
    papers: list[PaperResult]
    rna_sequence: str | None
    identity_cutoff: float | None
    pdb_limit: int | None
    pdb_results: list[PDBMatch]
    template_availability: str
    template_reasoning: str
    experiment_model: str | None
    experiment_name: str
    experiment_parameters: dict[str, int | float | str | bool]
    experiment_max_retries: int | None
    experiment_result: ExperimentResponse | None
    pipeline_run: bool
    benchmark_target_ids: list[int]
    benchmark_model_names: list[str]
    benchmark_cutoff: str
    benchmark_identity_cutoff: float
    benchmark_search_limit: int
    benchmark_refresh_template_assessment: bool
    benchmark_exclude_template_rich: bool
    benchmark_result: BenchmarkRunResponse | None
    evaluation_results: list[dict[str, Any]]
    evaluation_sources: list[str]
    final_answer: str
    step_count: int
    errors: list[str]
    warnings: list[str]
    debug: list[dict[str, Any]]
