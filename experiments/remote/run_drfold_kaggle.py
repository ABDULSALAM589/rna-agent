"""Kaggle entrypoint for the official DRfold release and pretrained weights."""

from __future__ import annotations

import os
from pathlib import Path
import shutil
import subprocess
import sys


def _copy_executable(source: Path, destination: Path) -> Path:
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, destination)
    destination.chmod(destination.stat().st_mode | 0o111)
    return destination


def _prepare_runtime(source_root: Path, working_root: Path) -> tuple[Path, Path, Path]:
    """Keep large weights on the input mount and copy only writable components."""
    source_drfold = source_root / "DRfold"
    drfold = working_root / "DRfold"
    drfold.mkdir(parents=True, exist_ok=True)
    for name in ("DeepE2EPotential", "DeepGeoPotential", "PotentialFold"):
        destination = drfold / name
        if not destination.exists():
            destination.symlink_to(source_drfold / name, target_is_directory=True)

    # Scripts must be writable because current OpenMM uses the `openmm` namespace,
    # while the 2022 DRfold release imports its former `simtk` namespace.
    scripts = drfold / "scripts"
    shutil.copytree(source_drfold / "scripts", scripts, dirs_exist_ok=True)
    refine = scripts / "refine.py"
    source = refine.read_text()
    source = source.replace(
        "from simtk.openmm.app import *\nfrom simtk.openmm import *\n"
        "from simtk.unit import *\nimport simtk.openmm as mm",
        "try:\n"
        "    from openmm.app import *\n"
        "    from openmm import *\n"
        "    from openmm.unit import *\n"
        "    import openmm as mm\n"
        "except ImportError:\n"
        "    from simtk.openmm.app import *\n"
        "    from simtk.openmm import *\n"
        "    from simtk.unit import *\n"
        "    import simtk.openmm as mm",
    )
    refine.write_text(source)

    arena = _copy_executable(source_drfold / "bin" / "Arena", drfold / "bin" / "Arena")
    tools = working_root / "drfold-tools" / "bin"
    shutil.copytree(source_root / "drfold-tools" / "bin", tools, dirs_exist_ok=True)
    petfold = tools / "PETfold"
    rnafold = tools / "RNAfold"
    petfold.chmod(petfold.stat().st_mode | 0o111)
    rnafold.chmod(rnafold.stat().st_mode | 0o111)
    arena.chmod(arena.stat().st_mode | 0o111)
    return drfold, petfold, rnafold


def main() -> None:
    if len(sys.argv) not in (3, 4):
        raise SystemExit("Usage: run_drfold_kaggle.py INPUT_FASTA OUTPUT_PDB [FEATURES_DIR]")
    source_root = Path(__file__).resolve().parent
    working_root = Path("/kaggle/working/rna_agent_drfold_runtime")
    working_root.mkdir(parents=True, exist_ok=True)
    drfold, petfold, rnafold = _prepare_runtime(source_root, working_root)

    wheel_target = working_root / "python-packages"
    wheels = sorted((source_root / "wheels").glob(f"*-cp{sys.version_info.major}{sys.version_info.minor}-*.whl"))
    if wheels:
        for wheel in wheels:
            subprocess.run(
                [sys.executable, "-m", "pip", "install", "--no-deps", "--target", str(wheel_target), str(wheel)],
                check=True,
            )
        os.environ["PYTHONPATH"] = str(wheel_target) + os.pathsep + os.environ.get("PYTHONPATH", "")

    os.environ["PETFOLDBIN"] = str(petfold.parent)
    print(f"Python: {sys.version.split()[0]}", flush=True)
    try:
        import torch
        print(
            f"PyTorch: {torch.__version__}; CUDA available: {torch.cuda.is_available()}",
            flush=True,
        )
    except ImportError as error:
        raise RuntimeError("The Kaggle image does not provide PyTorch.") from error

    driver = source_root / "drfold_driver.py"
    output = Path(sys.argv[2]).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            sys.executable,
            str(driver),
            "--root", str(drfold),
            "--petfold", str(petfold),
            "--rnafold", str(rnafold),
            "--input", str(Path(sys.argv[1]).resolve()),
            "--workdir", "/kaggle/working/drfold_run",
            "--final", str(output),
        ],
        check=True,
    )


if __name__ == "__main__":
    main()
