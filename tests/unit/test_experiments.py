import json
from pathlib import Path
import sys

import pytest

from app.config import Settings
from experiments.drfold_adapter import DRfoldAdapter
from experiments.drfold_driver import dot_bracket_matrix
from experiments.registry import MockRNAHelixAdapter
from experiments.registry import ModelUnavailableError
from experiments.runners import SubprocessRunner
from evaluation.structure import parse_rna_backbone


def test_mock_adapter_validates_parameters(tmp_path):
    adapter = MockRNAHelixAdapter()
    parameters = adapter.validate_parameters({"radius": 10})
    assert parameters == {"radius": 10.0, "rise": 2.8, "twist": 32.7}
    with pytest.raises(ValueError, match="Unsupported"):
        adapter.validate_parameters({"shell_command": "anything"})


def test_mock_adapter_prepares_allowlisted_command(tmp_path):
    adapter = MockRNAHelixAdapter()
    prepared = adapter.prepare(
        tmp_path, "ACGUACGU", adapter.validate_parameters({})
    )
    assert Path(prepared.command[0]).is_absolute()
    assert prepared.command[1].endswith("mock_predictor.py")
    assert (tmp_path / "input.fasta").read_text().endswith("ACGUACGU\n")


def test_mock_prediction_supports_p_and_c1_prime_backbones():
    from experiments.mock_predictor import render_mock_pdb

    structure = render_mock_pdb("ACGU", radius=8.0, rise=2.8, twist=32.7)
    assert len(parse_rna_backbone(structure, atom_name="P").sequence) == 4
    assert len(parse_rna_backbone(structure, atom_name="C1'").sequence) == 4


def test_drfold_adapter_reports_missing_installation(tmp_path):
    adapter = DRfoldAdapter(
        Settings(
            drfold_dir=tmp_path / "DRfold",
            drfold_python=tmp_path / "env/bin/python",
            drfold_petfold=tmp_path / "tools/PETfold",
            drfold_rnafold=tmp_path / "tools/RNAfold",
        )
    )
    available, message = adapter.availability()
    assert not available
    assert "Missing:" in message
    with pytest.raises(ModelUnavailableError, match="DRfold is not ready"):
        adapter.ensure_available()


def test_drfold_dot_bracket_parser():
    matrix = dot_bracket_matrix("((..))")
    assert matrix[0, 5] == 1
    assert matrix[1, 4] == 1
    with pytest.raises(RuntimeError, match="unbalanced"):
        dot_bracket_matrix("(()")


async def test_subprocess_runner_captures_success_and_failure(tmp_path):
    runner = SubprocessRunner(log_max_chars=1_000)
    success = await runner.run(
        [str(Path(sys.executable).resolve()), "-c", "print('complete')"],
        cwd=tmp_path,
        timeout_seconds=5,
    )
    assert success.succeeded
    assert "complete" in success.stdout

    failure = await runner.run(
        [str(Path(sys.executable).resolve()), "-c", "raise SystemExit(7)"],
        cwd=tmp_path,
        timeout_seconds=5,
    )
    assert failure.exit_code == 7
    assert not failure.succeeded


async def test_subprocess_runner_times_out(tmp_path):
    runner = SubprocessRunner()
    result = await runner.run(
        [
            str(Path(sys.executable).resolve()),
            "-c",
            "import time; time.sleep(2)",
        ],
        cwd=tmp_path,
        timeout_seconds=1,
    )
    assert result.timed_out
    assert result.exit_code is None
