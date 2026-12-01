from datetime import datetime, timezone
from pathlib import Path

from agents.feature_agent import FeatureAgent
from app.config import Settings
from app.schemas import RemoteAgenticBenchmarkRunRequest
from benchmarks.remote_service import RemoteBenchmarkService
from benchmarks.service import BenchmarkService
from database import crud
from database.session import get_engine, init_db
from evaluation.service import EvaluationService
from experiments.mock_predictor import render_mock_pdb
from experiments.remote.packaging import RemoteJobPackager
from experiments.remote.service import RemoteExecutionService
from experiments.service import ExperimentService


def test_prediction_bundle_never_contains_ground_truth(tmp_path):
    settings = Settings(remote_job_dir=tmp_path / "remote", kaggle_username="qa")
    package, manifest = RemoteJobPackager(settings).prediction(
        job_id=1, model_name="mock-rna-helix", model_version="1.0",
        sequence="ACGU", parameters={"radius": 8.0, "rise": 2.8, "twist": 32.7},
        accelerator="none",
    )
    assert manifest["stage"] == "prediction"
    assert not list(package.rglob("*reference*"))
    assert "reference" not in (package / "job_manifest.json").read_text().lower()
    assert not (package.parent / "output").exists()


def test_prediction_bundle_declares_fixed_model_runtime(tmp_path):
    settings = Settings(
        remote_job_dir=tmp_path / "remote", kaggle_username="qa",
        kaggle_model_sources={"drfold": ["qa/drfold-runtime"]},
        kaggle_model_commands={"drfold": ["python", "run.py", "{input}", "{output}", "{features}"]},
        kaggle_model_runtime_versions={"drfold": "drfold-runtime-test-v1"},
    )
    package, manifest = RemoteJobPackager(settings).prediction(
        job_id=2, model_name="drfold", model_version="1.0",
        sequence="ACGU", parameters={}, accelerator="none",
    )
    assert manifest["runtime_sources"] == ["qa/drfold-runtime"]
    assert manifest["runtime_version"] == "drfold-runtime-test-v1"
    assert len(manifest["entrypoint_sha256"]) == 64
    assert (package / "run_remote.py").is_file()


def test_kaggle_kernel_slug_matches_job_title(tmp_path):
    settings = Settings(remote_job_dir=tmp_path / "remote", kaggle_username="qa")
    package, _ = RemoteJobPackager(settings).prediction(
        job_id=27, model_name="mock-rna-helix", model_version="1.0",
        sequence="ACGU", parameters={"radius": 8.0, "rise": 2.8, "twist": 32.7},
        accelerator="none",
    )
    metadata = __import__("json").loads((package / "kernel-metadata.json").read_text())
    assert metadata["id"] == "qa/rna-agent-prediction-job-27"
    assert metadata["title"] == "RNA-Agent prediction job 27"


async def test_two_stage_simulator_completes_and_preserves_leakage_boundary(
    tmp_path, monkeypatch
):
    database_url = f"sqlite:///{tmp_path / 'qa.db'}"
    settings = Settings(
        database_url=database_url,
        experiment_dir=tmp_path / "experiments",
        evaluation_dir=tmp_path / "evaluations",
        benchmark_dir=tmp_path / "benchmarks",
        feature_dir=tmp_path / "features",
        remote_job_dir=tmp_path / "remote",
        usalign_path=Path("tools/usalign/USalign").resolve(),
    )
    import database.session as session_module
    get_engine.cache_clear()
    monkeypatch.setattr(session_module, "get_settings", lambda: settings)
    init_db()
    try:
        experiments = ExperimentService(settings)
        evaluations = EvaluationService(settings, experiments)
        features = FeatureAgent(settings)
        benchmarks = BenchmarkService(settings, experiments, evaluations, object(), features)
        remote = RemoteExecutionService(settings)
        class NoLLM:
            async def synthesize_benchmark_report(self, evidence):
                return "QA interpretation from persisted metrics."

        coordinator = RemoteBenchmarkService(
            benchmarks, experiments, remote, features, reasoner=NoLLM()
        )

        target = benchmarks.create_target(
            name="QA synthetic", filename="qa.pdb",
            content=render_mock_pdb(
                "ACGUAC", radius=8.0, rise=2.8, twist=32.7
            ).encode(),
            chain="A", atom_name="P", template_class="sparse",
        )
        crud.update_benchmark_template_assessment(
            target.id, template_class="sparse", template_cutoff="2022-05-27",
            template_assessed_at=datetime.now(timezone.utc),
            template_evidence_json="[]",
        )
        submitted = await coordinator.submit(RemoteAgenticBenchmarkRunRequest(
            name="Remote QA", target_ids=[target.id],
            model_names=["mock-rna-helix"], cutoff="2022-05-27",
            execution_backend="simulator", accelerator="none",
        ))
        prediction_job = submitted.remote_jobs[0]
        prediction_package = Path(
            crud.get_remote_job(prediction_job.id).package_path
        )
        assert not (prediction_package / "reference_structure.pdb").exists()

        completed = await coordinator.sync(submitted.id)
        assert completed.status == "completed"
        assert completed.completed_jobs == 1
        assert completed.results[0].tm_score is not None
        assert completed.llm_report == "QA interpretation from persisted metrics."
        assert {job.stage for job in completed.remote_jobs} == {"prediction", "evaluation"}
        evaluation_job = next(job for job in completed.remote_jobs if job.stage == "evaluation")
        assert (Path(crud.get_remote_job(evaluation_job.id).package_path) / "reference_structure.pdb").is_file()

        cached = await coordinator.submit(RemoteAgenticBenchmarkRunRequest(
            name="Cached demo", target_ids=[target.id],
            model_names=["mock-rna-helix"], cutoff="2022-05-27",
            execution_backend="simulator", accelerator="none",
            demo_mode=True, reuse_completed_results=True,
        ))
        assert cached.results[0].status == "completed"
        assert cached.remote_jobs == []
        cached_done = await coordinator.sync(cached.id)
        assert cached_done.status == "completed"
        assert any(item["action"] == "cached_prediction_reused" for item in cached_done.agent_trace)
    finally:
        get_engine.cache_clear()
