"""SQLite engine and session lifecycle."""

from functools import lru_cache

from sqlalchemy import create_engine, inspect, text
from sqlalchemy.orm import Session, sessionmaker

from app.config import get_settings
from database.models import Base


@lru_cache(maxsize=1)
def get_engine():
    settings = get_settings()
    if settings.database_url.startswith("sqlite:///./"):
        settings.create_storage_directories()
    connect_args = {"check_same_thread": False} if settings.database_url.startswith("sqlite") else {}
    return create_engine(settings.database_url, connect_args=connect_args)


def init_db() -> None:
    engine = get_engine()
    Base.metadata.create_all(engine)
    # Lightweight forward migration for repositories created before C1' support.
    columns = {item["name"] for item in inspect(engine).get_columns("benchmark_targets")}
    if "atom_name" not in columns:
        with engine.begin() as connection:
            connection.execute(text(
                "ALTER TABLE benchmark_targets ADD COLUMN atom_name VARCHAR(8) NOT NULL DEFAULT 'P'"
            ))
    benchmark_additions = {
        "template_cutoff": "VARCHAR(40)",
        "template_assessed_at": "DATETIME",
        "best_template_pdb_id": "VARCHAR(12)",
        "best_template_entity_id": "VARCHAR(20)",
        "best_template_identity": "FLOAT",
        "best_template_coverage": "FLOAT",
        "best_template_release_date": "VARCHAR(40)",
        "template_evidence_json": "TEXT NOT NULL DEFAULT '[]'",
    }
    columns = {item["name"] for item in inspect(engine).get_columns("benchmark_targets")}
    for name, sql_type in benchmark_additions.items():
        if name not in columns:
            with engine.begin() as connection:
                connection.execute(text(
                    f"ALTER TABLE benchmark_targets ADD COLUMN {name} {sql_type}"
                ))
    evaluation_columns = {item["name"] for item in inspect(engine).get_columns("evaluations")}
    if "tm_score" not in evaluation_columns:
        with engine.begin() as connection:
            connection.execute(text(
                "ALTER TABLE evaluations ADD COLUMN tm_score FLOAT"
            ))
    run_additions = {
        "mode": "VARCHAR(30) NOT NULL DEFAULT 'standard'",
        "cutoff": "VARCHAR(40)",
        "excluded_targets_json": "TEXT NOT NULL DEFAULT '[]'",
        "feature_snapshot_json": "TEXT NOT NULL DEFAULT '[]'",
        "agent_trace_json": "TEXT NOT NULL DEFAULT '[]'",
        "llm_report_text": "TEXT",
    }
    run_columns = {item["name"] for item in inspect(engine).get_columns("benchmark_runs")}
    for name, sql_type in run_additions.items():
        if name not in run_columns:
            with engine.begin() as connection:
                connection.execute(text(
                    f"ALTER TABLE benchmark_runs ADD COLUMN {name} {sql_type}"
                ))
    result_additions = {
        "model_version": "VARCHAR(80)",
        "runtime_seconds": "FLOAT",
        "candidate_index": "INTEGER NOT NULL DEFAULT 1",
    }
    result_columns = {item["name"] for item in inspect(engine).get_columns("benchmark_results")}
    for name, sql_type in result_additions.items():
        if name not in result_columns:
            with engine.begin() as connection:
                connection.execute(text(
                    f"ALTER TABLE benchmark_results ADD COLUMN {name} {sql_type}"
                ))
    experiment_additions = {
        "runtime_seconds": "FLOAT",
        "peak_memory_mb": "FLOAT",
        "execution_backend": "VARCHAR(30) NOT NULL DEFAULT 'local'",
    }
    experiment_columns = {item["name"] for item in inspect(engine).get_columns("experiments")}
    for name, sql_type in experiment_additions.items():
        if name not in experiment_columns:
            with engine.begin() as connection:
                connection.execute(text(
                    f"ALTER TABLE experiments ADD COLUMN {name} {sql_type}"
                ))
    run_columns = {item["name"] for item in inspect(engine).get_columns("benchmark_runs")}
    for name, sql_type in {
        "execution_backend": "VARCHAR(30) NOT NULL DEFAULT 'local'",
        "remote_stage": "VARCHAR(30)",
    }.items():
        if name not in run_columns:
            with engine.begin() as connection:
                connection.execute(text(
                    f"ALTER TABLE benchmark_runs ADD COLUMN {name} {sql_type}"
                ))


def session_factory() -> Session:
    return sessionmaker(bind=get_engine(), expire_on_commit=False)()
