from datetime import datetime, timezone
from types import SimpleNamespace

import pytest

from app.config import Settings
from benchmarks.service import BenchmarkService, _template_class
from experiments.mock_predictor import render_mock_pdb


class Unused:
    pass


def test_create_benchmark_target_parses_and_stores_reference(tmp_path, monkeypatch):
    settings = Settings(benchmark_dir=tmp_path / "benchmarks")
    service = BenchmarkService(settings, Unused(), Unused(), Unused())
    captured = {}

    def create(**values):
        captured.update(values)
        return SimpleNamespace(id=7, created_at=datetime.now(timezone.utc), **values)

    monkeypatch.setattr("benchmarks.service.crud.create_benchmark_target", create)
    response = service.create_target(
        name="Target A", filename="reference.pdb",
        content=render_mock_pdb(
            "ACGUAC", radius=8.0, rise=2.8, twist=32.7
        ).encode(), chain="A",
        template_class="sparse", pdb_id="1ABC", notes="held out",
    )
    assert response.id == 7
    assert response.sequence == "ACGUAC"
    assert response.sequence_length == 6
    assert response.template_class == "sparse"
    assert list((tmp_path / "benchmarks").glob("target-*.pdb"))
    assert captured["reference_checksum"]


def test_benchmark_rejects_invalid_template_class(tmp_path):
    service = BenchmarkService(Settings(benchmark_dir=tmp_path), Unused(), Unused(), Unused())
    with pytest.raises(ValueError, match="template_class"):
        service.create_target(
            name="Bad", filename="bad.pdb",
            content=render_mock_pdb(
                "ACGU", radius=8.0, rise=2.8, twist=32.7
            ).encode(), chain="A",
            template_class="maybe",
        )


def test_template_classification_thresholds():
    assert _template_class(None) == "no-template"
    assert _template_class({"identity": 0.91, "coverage": 0.85}) == "rich"
    assert _template_class({"identity": 0.91, "coverage": None}) == "sparse"
    assert _template_class({"identity": 0.65, "coverage": 1.0}) == "sparse"
