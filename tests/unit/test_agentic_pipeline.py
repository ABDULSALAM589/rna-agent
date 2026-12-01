from datetime import datetime, timezone
from types import SimpleNamespace

import pytest

from app.config import Settings
from app.schemas import AgenticBenchmarkRunRequest
from agents.feature_agent import FeatureAgent
from benchmarks.service import BenchmarkService


class Registry:
    def get(self, name):
        return SimpleNamespace(
            name=name, version="1", required_features=(), optional_features=(),
            input_note="sequence only",
        )


@pytest.mark.asyncio
async def test_agentic_gate_excludes_template_rich_target(tmp_path, monkeypatch):
    service = BenchmarkService(
        Settings(feature_dir=tmp_path / "features"),
        SimpleNamespace(registry=Registry()), SimpleNamespace(), SimpleNamespace(),
    )
    targets = [
        SimpleNamespace(id=1, name="accepted", template_class="sparse", template_cutoff="2022-05-27", template_assessed_at=datetime.now(timezone.utc)),
        SimpleNamespace(id=2, name="excluded", template_class="rich", template_cutoff="2022-05-27", template_assessed_at=datetime.now(timezone.utc)),
    ]
    monkeypatch.setattr(service, "_resolve_targets", lambda _: targets)
    monkeypatch.setattr(
        service.feature_agent, "prepare_model_inputs",
        lambda target_id, adapters: {
            "target_id": target_id, "artifacts": [],
            "models": [{"model": "mock", "ready": True, "missing_required_features": []}],
        },
    )
    captured = {}

    async def execute(**kwargs):
        captured.update(kwargs)
        return "done"

    monkeypatch.setattr(service, "_execute_run", execute)
    result = await service.run_agentic(AgenticBenchmarkRunRequest(
        name="qa", target_ids=[1, 2], model_names=["mock"], cutoff="2022-05-27"
    ))
    assert result == "done"
    assert [item.id for item in captured["targets"]] == [1]
    assert captured["excluded_targets"][0]["target_id"] == 2
    assert captured["mode"] == "agentic"


def test_feature_agent_registers_external_provenance(tmp_path, monkeypatch):
    agent = FeatureAgent(Settings(feature_dir=tmp_path / "features"))
    target = SimpleNamespace(id=7, name="R-test")
    stored = {}
    monkeypatch.setattr("agents.feature_agent.crud.get_benchmark_target", lambda _: target)

    def create(**values):
        stored.update(values)
        return SimpleNamespace(id=3, created_at=datetime.now(timezone.utc), **values)

    monkeypatch.setattr("agents.feature_agent.crud.create_feature_artifact", create)
    response = agent.register(
        target_id=7, kind="msa", source_name="Rfam", source_url="https://rfam.org/",
        database_version="14.10", retrieval_date="2026-11-23", filename="target.a3m",
        content=b">query\nACGU\n", metadata={"family": "RFTEST"},
    )
    assert response.source_name == "Rfam"
    assert response.database_version == "14.10"
    assert response.metadata["family"] == "RFTEST"
    assert stored["checksum"]
    assert (tmp_path / "features" / "target-7").is_dir()
