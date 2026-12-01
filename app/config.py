"""Environment-backed application configuration."""

from functools import lru_cache
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Validated settings loaded from environment variables and ``.env``."""

    model_config = SettingsConfigDict(
        env_file=".env", env_file_encoding="utf-8", extra="ignore"
    )

    app_env: str = "development"
    log_level: str = "INFO"
    debug_agent: bool = False

    groq_api_key: str | None = Field(default=None, repr=False)
    groq_model: str | None = None
    semantic_scholar_api_key: str | None = Field(default=None, repr=False)
    ncbi_api_key: str | None = Field(default=None, repr=False)
    ncbi_email: str | None = None
    ncbi_tool_name: str = "rna-agent"

    database_url: str = "sqlite:///./data/rna_agent.db"
    experiment_dir: Path = Path("data/experiments")
    evaluation_dir: Path = Path("data/evaluations")
    usalign_path: Path = Path("tools/usalign/USalign")
    benchmark_dir: Path = Path("data/benchmarks")
    dataset_dir: Path = Path("data/datasets")
    feature_dir: Path = Path("data/features")
    remote_job_dir: Path = Path("data/remote_jobs")

    max_agent_steps: int = Field(default=8, ge=2, le=30)
    http_timeout_seconds: float = Field(default=30, gt=0, le=120)
    max_api_retries: int = Field(default=3, ge=1, le=8)
    literature_result_limit: int = Field(default=8, ge=1, le=50)
    llm_max_output_tokens: int = Field(default=1200, ge=200, le=8_000)
    llm_max_evidence_chars: int = Field(default=18_000, ge=2_000, le=100_000)
    pdb_default_identity_cutoff: float = Field(default=0.3, ge=0.0, le=1.0)
    pdb_default_limit: int = Field(default=10, ge=1, le=50)
    pdb_cache_ttl_hours: int = Field(default=24, ge=1, le=720)
    experiment_timeout_seconds: int = Field(default=300, ge=5, le=86_400)
    experiment_max_retries: int = Field(default=2, ge=0, le=5)
    experiment_log_max_chars: int = Field(default=20_000, ge=1_000, le=1_000_000)
    experiment_max_output_mb: int = Field(default=50, ge=1, le=5_000)
    evaluation_max_upload_mb: int = Field(default=25, ge=1, le=200)
    dataset_max_upload_mb: int = Field(default=25, ge=1, le=1_000)
    docker_memory_limit: str = "4g"
    docker_cpu_limit: float = Field(default=2.0, gt=0, le=64)
    drfold_dir: Path = Path("data/models/DRfold")
    drfold_python: Path = Path("data/models/drfold-env/bin/python")
    drfold_petfold: Path = Path("data/models/drfold-tools/bin/PETfold")
    drfold_rnafold: Path = Path("data/models/drfold-tools/bin/RNAfold")
    drfold_timeout_seconds: int = Field(default=10_800, ge=300, le=86_400)
    kaggle_username: str | None = None
    kaggle_key: str | None = Field(default=None, repr=False)
    kaggle_api_token: str | None = Field(default=None, repr=False)
    kaggle_cli_path: Path | None = None
    kaggle_enable_internet: bool = False
    kaggle_model_sources: dict[str, list[str]] = Field(default_factory=dict)
    kaggle_model_commands: dict[str, list[str]] = Field(default_factory=dict)
    kaggle_model_runtime_versions: dict[str, str] = Field(default_factory=dict)
    demo_max_sequence_length: int = Field(default=40, ge=1, le=10_000)
    evaluation_runtime_version: str = "rna-agent-evaluator-v1"
    remote_job_timeout_seconds: int = Field(default=21_600, ge=300, le=86_400)

    @property
    def llm_configured(self) -> bool:
        return bool(self.groq_api_key and self.groq_model)

    def remote_model_runtime(self, model_name: str) -> dict[str, object]:
        """Return the immutable server-controlled runtime contract for a model."""
        return {
            "sources": list(self.kaggle_model_sources.get(model_name, [])),
            "command": list(self.kaggle_model_commands.get(model_name, [])),
            "version": self.kaggle_model_runtime_versions.get(model_name, "unversioned"),
        }

    def create_storage_directories(self) -> None:
        for path in (
            self.experiment_dir,
            self.evaluation_dir,
            self.benchmark_dir,
            self.dataset_dir,
            self.feature_dir,
            self.remote_job_dir,
            self.drfold_dir.parent,
        ):
            path.mkdir(parents=True, exist_ok=True)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
