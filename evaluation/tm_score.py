"""Official US-align based RNA TM-score calculation."""

from __future__ import annotations

from pathlib import Path
import re
import subprocess

from evaluation.metrics import EvaluationError


_REFERENCE_SCORE = re.compile(
    r"TM-score=\s*([0-9.]+)\s*\(normalized by length of Structure_2:"
)


def calculate_rna_tm_score(
    executable: Path,
    predicted_path: Path,
    reference_path: Path,
    atom_name: str,
) -> float:
    """Run sequence-independent US-align and return the reference-normalized score."""
    executable = executable.resolve()
    if not executable.is_file():
        raise EvaluationError(
            f"US-align is unavailable at {executable}. Build tools/usalign/USalign first."
        )
    atom = " C1'" if atom_name == "C1'" else f" {atom_name:<3}"
    try:
        completed = subprocess.run(
            [str(executable), str(predicted_path), str(reference_path),
             "-mol", "RNA", "-atom", atom],
            capture_output=True,
            text=True,
            timeout=120,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise EvaluationError(f"US-align could not calculate TM-score: {exc}") from exc
    output = completed.stdout + "\n" + completed.stderr
    match = _REFERENCE_SCORE.search(output)
    if completed.returncode != 0 or match is None:
        detail = output.strip().splitlines()[-1] if output.strip() else "no output"
        raise EvaluationError(f"US-align TM-score calculation failed: {detail}")
    return float(match.group(1))
