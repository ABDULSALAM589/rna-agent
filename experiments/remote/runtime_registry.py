"""Fixed remote runtime contracts.

The LLM never writes or edits these entrypoints.  A remote request supplies
sequence/features only; the server packages this reviewed code and the
configured private model runtime dataset.
"""

from __future__ import annotations

from hashlib import sha256
from pathlib import Path


ROOT = Path(__file__).resolve().parent
PREDICTION_ENTRYPOINT = ROOT / "run_prediction.py"
EVALUATION_ENTRYPOINT = ROOT / "run_evaluation.py"
EVALUATION_MODULES = (
    "__init__.py",
    "metrics.py",
    "structure.py",
    "tm_score.py",
)


def file_digest(path: Path) -> str:
    return sha256(path.read_bytes()).hexdigest()


def evaluation_runtime_digest(evaluation_dir: Path, usalign_path: Path) -> str:
    """Digest every fixed evaluator input, including the scoring executable."""
    digest = sha256()
    for path in (
        EVALUATION_ENTRYPOINT,
        *(evaluation_dir / name for name in EVALUATION_MODULES),
        usalign_path,
    ):
        digest.update(path.name.encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()
