"""Public API schemas."""

from typing import Any

from datetime import datetime

from pydantic import BaseModel, Field


class UserQuery(BaseModel):
    message: str = Field(min_length=2, max_length=8_000)
    session_id: str | None = None
    rna_sequence: str | None = Field(default=None, max_length=20_000)
    identity_cutoff: float | None = Field(default=None, ge=0.0, le=1.0)
    pdb_limit: int | None = Field(default=None, ge=1, le=50)
    experiment_model: str | None = Field(default=None, min_length=1, max_length=80)
    experiment_name: str = Field(default="RNA prediction", min_length=1, max_length=120)
    experiment_parameters: dict[str, int | float | str | bool] = Field(
        default_factory=dict, max_length=20
    )
    experiment_max_retries: int | None = Field(default=None, ge=0, le=5)
    # Optional Chat-front-door benchmark execution. The normal Chat path only
    # answers from persisted evaluations; a run is started only when this flag
    # is explicitly enabled with registered benchmark targets and models.
    pipeline_run: bool = False
    benchmark_target_ids: list[int] = Field(default_factory=list, max_length=20)
    benchmark_model_names: list[str] = Field(default_factory=list, max_length=10)
    benchmark_cutoff: str = Field(default="2022-05-27", pattern=r"^\d{4}-\d{2}-\d{2}$")
    benchmark_identity_cutoff: float = Field(default=0.3, ge=0.0, le=1.0)
    benchmark_search_limit: int = Field(default=50, ge=1, le=50)
    benchmark_refresh_template_assessment: bool = False
    benchmark_exclude_template_rich: bool = True


class Source(BaseModel):
    title: str
    url: str | None = None
    doi: str | None = None
    year: int | None = None
    provider: str


class ChatResponse(BaseModel):
    session_id: str
    answer: str
    intent: str
    agents_used: list[str]
    tools_used: list[str]
    sources: list[Source]
    warnings: list[str] = Field(default_factory=list)
    debug: list[dict[str, Any]] | None = None


class HealthResponse(BaseModel):
    status: str
    phase: int
    llm_configured: bool


class PDBSearchRequest(BaseModel):
    sequence: str = Field(min_length=1, max_length=20_000)
    identity_cutoff: float | None = Field(default=None, ge=0.0, le=1.0)
    limit: int | None = Field(default=None, ge=1, le=50)


class PDBMatchResponse(BaseModel):
    pdb_id: str
    entity_id: str
    score: float | None = None
    identity: float | None = None
    evalue: float | None = None
    bit_score: float | None = None
    title: str | None = None
    organism: str | None = None
    method: str | None = None
    resolution: float | None = None
    release_date: str | None = None
    chains: list[str] = Field(default_factory=list)
    polymer_type: str | None = None
    url: str


class PDBSearchResponse(BaseModel):
    query_sequence_length: int
    identity_cutoff: float
    matches: list[PDBMatchResponse]
    template_availability: str
    reasoning_summary: str
    warnings: list[str] = Field(default_factory=list)


class PDBMetadataResponse(BaseModel):
    pdb_id: str
    title: str | None = None
    method: str | None = None
    resolution: float | None = None
    release_date: str | None = None
    url: str


class ExperimentCreateRequest(BaseModel):
    name: str = Field(default="RNA prediction", min_length=1, max_length=120)
    model_name: str = Field(default="mock-rna-helix", min_length=1, max_length=80)
    sequence: str = Field(min_length=1, max_length=20_000)
    parameters: dict[str, int | float | str | bool] = Field(
        default_factory=dict, max_length=20
    )
    max_retries: int | None = Field(default=None, ge=0, le=5)


class ExperimentResponse(BaseModel):
    id: int
    name: str
    model_name: str
    model_version: str
    execution_mode: str
    execution_backend: str = "local"
    sequence: str
    sequence_length: int
    parameters: dict[str, int | float | str | bool]
    status: str
    attempt_count: int
    max_retries: int
    exit_code: int | None = None
    error_message: str | None = None
    stdout: str | None = None
    stderr: str | None = None
    structure_url: str | None = None
    runtime_seconds: float | None = None
    peak_memory_mb: float | None = None
    started_at: datetime | None = None
    completed_at: datetime | None = None
    created_at: datetime
    updated_at: datetime


class ExperimentModelResponse(BaseModel):
    name: str
    version: str
    description: str
    execution_mode: str
    parameters: dict[str, dict[str, int | float | str]]
    available: bool = True
    availability_message: str = "Ready"
    resource_note: str | None = None
    required_features: list[str] = Field(default_factory=list)
    optional_features: list[str] = Field(default_factory=list)
    input_note: str | None = None


class EvaluationResponse(BaseModel):
    id: int
    experiment_id: int
    experiment_name: str
    model_name: str
    reference_filename: str
    atom_name: str
    predicted_chain: str
    reference_chain: str
    matched_atoms: int
    predicted_atoms: int
    reference_atoms: int
    coverage: float
    sequence_identity: float
    rmsd: float
    p_lddt: float
    gdt_ts: float
    tm_score: float | None = None
    notes: list[str] = Field(default_factory=list)
    predicted_structure_url: str
    reference_structure_url: str
    report_url: str
    created_at: datetime


class LeaderboardEntry(BaseModel):
    model_name: str
    atom_name: str
    evaluation_count: int
    average_rmsd: float
    best_rmsd: float
    average_p_lddt: float
    average_gdt_ts: float
    average_tm_score: float | None = None
    average_coverage: float


class BenchmarkTargetResponse(BaseModel):
    id: int
    name: str
    pdb_id: str | None = None
    chain: str
    atom_name: str
    sequence: str
    sequence_length: int
    template_class: str
    template_cutoff: str | None = None
    template_assessed_at: datetime | None = None
    best_template_pdb_id: str | None = None
    best_template_entity_id: str | None = None
    best_template_identity: float | None = None
    best_template_coverage: float | None = None
    best_template_release_date: str | None = None
    template_evidence: list[dict] = Field(default_factory=list)
    reference_filename: str
    method: str | None = None
    resolution: float | None = None
    release_date: str | None = None
    notes: str | None = None
    reference_url: str
    created_at: datetime


class BenchmarkImportRequest(BaseModel):
    pdb_id: str = Field(min_length=4, max_length=12)
    chain: str | None = Field(default=None, max_length=8)
    name: str | None = Field(default=None, max_length=120)
    template_class: str = Field(default="unknown", pattern="^(no-template|sparse|rich|unknown)$")
    notes: str | None = Field(default=None, max_length=2_000)


class BenchmarkRunRequest(BaseModel):
    name: str = Field(default="Benchmark run", min_length=1, max_length=120)
    target_ids: list[int] = Field(min_length=1, max_length=100)
    model_names: list[str] = Field(min_length=1, max_length=10)


class AgenticBenchmarkRunRequest(BenchmarkRunRequest):
    cutoff: str = Field(pattern=r"^\d{4}-\d{2}-\d{2}$")
    identity_cutoff: float = Field(default=0.3, ge=0.0, le=1.0)
    search_limit: int = Field(default=50, ge=1, le=50)
    refresh_template_assessment: bool = False
    exclude_template_rich: bool = True


class RemoteAgenticBenchmarkRunRequest(AgenticBenchmarkRunRequest):
    execution_backend: str = Field(default="kaggle", pattern="^(kaggle|simulator)$")
    accelerator: str = Field(default="gpu", pattern="^(none|gpu|tpu)$")
    # Demo mode deliberately narrows the target set and can reuse a previously
    # completed result.  It never changes the normal benchmark defaults.
    demo_mode: bool = False
    reuse_completed_results: bool = False


class RemoteJobResponse(BaseModel):
    id: int
    experiment_id: int | None = None
    benchmark_run_id: int | None = None
    benchmark_result_id: int | None = None
    target_id: int | None = None
    parent_job_id: int | None = None
    stage: str
    backend: str
    status: str
    accelerator: str
    remote_ref: str | None = None
    error_message: str | None = None
    attempt_count: int
    max_retries: int
    request_manifest: dict[str, Any] = Field(default_factory=dict)
    result_manifest: dict[str, Any] = Field(default_factory=dict)
    logs: str | None = None
    submitted_at: datetime | None = None
    started_at: datetime | None = None
    completed_at: datetime | None = None
    synced_at: datetime | None = None
    created_at: datetime
    updated_at: datetime


class RemoteBackendCapability(BaseModel):
    name: str
    available: bool
    message: str
    production: bool


class TemplateClassificationRequest(BaseModel):
    target_ids: list[int] = Field(default_factory=list, max_length=100)
    cutoff: str = Field(pattern=r"^\d{4}-\d{2}-\d{2}$")
    identity_cutoff: float = Field(default=0.3, ge=0.0, le=1.0)
    search_limit: int = Field(default=50, ge=1, le=50)


class BenchmarkResultResponse(BaseModel):
    id: int
    target_id: int
    target_name: str
    model_name: str
    experiment_id: int | None = None
    evaluation_id: int | None = None
    status: str
    error_message: str | None = None
    rmsd: float | None = None
    p_lddt: float | None = None
    gdt_ts: float | None = None
    tm_score: float | None = None
    coverage: float | None = None
    model_version: str | None = None
    runtime_seconds: float | None = None
    peak_memory_mb: float | None = None
    candidate_index: int = 1


class BenchmarkRunResponse(BaseModel):
    id: int
    name: str
    target_ids: list[int]
    model_names: list[str]
    status: str
    total_jobs: int
    completed_jobs: int
    failed_jobs: int
    mode: str = "standard"
    execution_backend: str = "local"
    remote_stage: str | None = None
    remote_jobs: list[RemoteJobResponse] = Field(default_factory=list)
    cutoff: str | None = None
    excluded_targets: list[dict] = Field(default_factory=list)
    feature_snapshot: list[dict] = Field(default_factory=list)
    agent_trace: list[dict] = Field(default_factory=list)
    llm_report: str | None = None
    results: list[BenchmarkResultResponse] = Field(default_factory=list)
    report_url: str
    csv_url: str
    created_at: datetime
    completed_at: datetime | None = None


class FeatureArtifactResponse(BaseModel):
    id: int
    target_id: int
    target_name: str
    kind: str
    source_name: str
    source_url: str | None = None
    database_version: str | None = None
    retrieval_date: str
    filename: str
    checksum: str
    metadata: dict[str, Any] = Field(default_factory=dict)
    created_at: datetime


class StanfordDatasetImportResponse(BaseModel):
    id: str
    name: str
    competition: str
    split: str
    cutoff: str | None = None
    target_count: int
    labeled_target_count: int
    coordinate_rows: int
    training_target_count: int
    temporal_leakage_count: int
    leakage_target_ids: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    manifest_url: str
    created_at: datetime


class DatasetBenchmarkConversionRequest(BaseModel):
    target_ids: list[str] = Field(default_factory=list, max_length=100)
    template_class: str = Field(default="sparse", pattern="^(sparse|rich|unknown)$")
