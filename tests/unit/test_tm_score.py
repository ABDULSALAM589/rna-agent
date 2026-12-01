from pathlib import Path

import pytest

from evaluation.metrics import EvaluationError
from evaluation.tm_score import calculate_rna_tm_score


def test_uses_reference_normalized_us_align_score(tmp_path: Path):
    executable = tmp_path / "USalign"
    executable.write_text(
        "#!/bin/sh\n"
        "echo 'TM-score= 0.80000 (normalized by length of Structure_1: L=30, d0=0.76)'\n"
        "echo 'TM-score= 0.61234 (normalized by length of Structure_2: L=29, d0=0.70)'\n"
    )
    executable.chmod(0o755)
    predicted = tmp_path / "predicted.pdb"
    reference = tmp_path / "reference.pdb"
    predicted.write_text("END\n")
    reference.write_text("END\n")

    score = calculate_rna_tm_score(executable, predicted, reference, "C1'")

    assert score == pytest.approx(0.61234)


def test_reports_missing_us_align(tmp_path: Path):
    with pytest.raises(EvaluationError, match="US-align is unavailable"):
        calculate_rna_tm_score(
            tmp_path / "missing", tmp_path / "predicted.pdb",
            tmp_path / "reference.pdb", "P",
        )
