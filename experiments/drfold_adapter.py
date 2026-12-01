"""Adapter for the official 2023 DRfold standalone package."""

from __future__ import annotations

import os
from pathlib import Path
import subprocess

from app.config import Settings
from experiments.registry import ModelUnavailableError, PreparedRun


class DRfoldAdapter:
    name = "drfold"
    version = "2023-official"
    description = (
        "Official DRfold ab initio RNA 3D predictor using learned end-to-end and "
        "geometric potentials. Requires separately installed tools and weights."
    )
    execution_mode = "subprocess"
    parameter_schema: dict = {}
    resource_note = (
        "CPU-only execution is supported by the official code but may take about "
        "an hour for a typical 50-nt RNA; this host has no usable NVIDIA GPU."
    )
    required_features: tuple[str, ...] = ()
    optional_features: tuple[str, ...] = ("msa", "secondary_structure")
    input_note = (
        "The official adapter accepts sequence input. Registered external MSA and "
        "secondary-structure artifacts are preserved for provenance but this upstream "
        "DRfold release does not accept them through its public command interface."
    )

    def __init__(self, settings: Settings):
        self.settings = settings

    def availability(self) -> tuple[bool, str]:
        root = self.settings.drfold_dir.resolve()
        python = _absolute_without_resolving_symlink(self.settings.drfold_python)
        petfold = self.settings.drfold_petfold.resolve()
        rnafold = self.settings.drfold_rnafold.resolve()
        required_paths = [
            (root / "DeepE2EPotential" / "predict.py", "DRfold source"),
            (root / "DeepGeoPotential" / "config1" / "predict.py", "DRfold source"),
            (root / "PotentialFold" / "Fold.py", "DRfold source"),
            (root / "scripts" / "refine.py", "DRfold source"),
            (root / "bin" / "Arena", "Arena"),
            (python, "DRfold Python environment"),
            (petfold, "PETfold"),
            (rnafold, "RNAfold"),
        ]
        missing = [label for path, label in required_paths if not path.is_file()]
        weight_dirs = [
            root / "DeepE2EPotential" / "model",
            root / "DeepGeoPotential" / "config1" / "model",
            root / "DeepGeoPotential" / "config2" / "model",
            root / "DeepGeoPotential" / "config3" / "model",
        ]
        if any(not path.is_dir() or not any(path.iterdir()) for path in weight_dirs):
            missing.append("trained model weights")
        executables = [
            (python, "DRfold Python"), (petfold, "PETfold"),
            (rnafold, "RNAfold"), (root / "bin" / "Arena", "Arena"),
        ]
        missing.extend(
            f"executable {label}" for path, label in executables
            if path.is_file() and not os.access(path, os.X_OK)
        )
        if missing:
            return False, "Missing: " + ", ".join(dict.fromkeys(missing)) + "."
        check = subprocess.run(
            [
                str(python),
                "-c",
                "import numpy, scipy, torch; import simtk.openmm",
            ],
            capture_output=True,
            text=True,
            timeout=20,
            check=False,
        )
        if check.returncode != 0:
            return False, "The DRfold Python environment is missing NumPy, SciPy, PyTorch, or the simtk OpenMM compatibility API."
        return True, "Ready for official DRfold inference."

    def ensure_available(self) -> None:
        available, message = self.availability()
        if not available:
            raise ModelUnavailableError(f"DRfold is not ready. {message}")

    def validate_parameters(self, supplied: dict) -> dict:
        if supplied:
            raise ValueError("The current DRfold adapter does not expose tunable parameters.")
        return {}

    def prepare(self, workdir: Path, sequence: str, parameters: dict) -> PreparedRun:
        self.ensure_available()
        workdir.mkdir(parents=True, exist_ok=True)
        input_path = workdir / "input.fasta"
        output_path = workdir / "predicted_structure.pdb"
        drfold_output = workdir / "drfold_output"
        input_path.write_text(f">rna_agent_experiment\n{sequence}\n")
        driver = Path(__file__).with_name("drfold_driver.py").resolve()
        return PreparedRun(
            command=[
                str(_absolute_without_resolving_symlink(self.settings.drfold_python)),
                str(driver),
                "--root", str(self.settings.drfold_dir.resolve()),
                "--petfold", str(self.settings.drfold_petfold.resolve()),
                "--rnafold", str(self.settings.drfold_rnafold.resolve()),
                "--input", str(input_path.resolve()),
                "--workdir", str(drfold_output.resolve()),
                "--final", str(output_path.resolve()),
            ],
            output_path=output_path,
        )

    @property
    def timeout_seconds(self) -> int:
        return self.settings.drfold_timeout_seconds


def _absolute_without_resolving_symlink(path: Path) -> Path:
    """Keep virtual-environment executable symlinks so Python discovers its venv."""
    return path if path.is_absolute() else Path.cwd() / path
