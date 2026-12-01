"""Path-safe driver for the official DRfold pipeline.

This runs inside the dedicated DRfold Python environment. It replaces the
upstream shell script's hard-coded paths while preserving its model stages.
"""

from __future__ import annotations

import argparse
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np


def run(command: list[str], *, cwd: Path | None = None, stdout_path: Path | None = None) -> None:
    print("Running:", " ".join(Path(item).name if index == 0 else item for index, item in enumerate(command)), flush=True)
    if stdout_path is None:
        subprocess.run(command, cwd=cwd, check=True)
        return
    with stdout_path.open("a") as output:
        subprocess.run(command, cwd=cwd, check=True, stdout=output, stderr=subprocess.STDOUT)


def dot_bracket_matrix(structure: str) -> np.ndarray:
    matrix = np.zeros((len(structure), len(structure)))
    pairs = {"(": ")", "[": "]", "{": "}", "<": ">"}
    opening = set(pairs)
    closing = {value: key for key, value in pairs.items()}
    stacks = {symbol: [] for symbol in opening}
    for index, symbol in enumerate(structure):
        if symbol in opening:
            stacks[symbol].append(index)
        elif symbol in closing:
            opener = closing[symbol]
            if not stacks[opener]:
                raise RuntimeError("Secondary-structure output has unbalanced brackets.")
            partner = stacks[opener].pop()
            matrix[index, partner] = matrix[partner, index] = 1
        elif symbol not in {".", "-"}:
            raise RuntimeError(f"Unsupported secondary-structure symbol: {symbol}")
    if any(stacks.values()):
        raise RuntimeError("Secondary-structure output has unbalanced brackets.")
    return matrix


def secondary_structure_features(
    input_fasta: Path, workdir: Path, petfold: Path, rnafold: Path
) -> tuple[Path, Path]:
    sequence = "".join(
        line.strip() for line in input_fasta.read_text().splitlines()
        if line.strip() and not line.startswith(">")
    )
    pet_probabilities = workdir / "petfold.probabilities"
    # PETfold 2.2 enforces an alignment of at least three sequences, whereas
    # the DRfold release targeted PETfold 2.0 and passed one query. Repeating
    # the query preserves the single-sequence information while satisfying
    # the newer executable's alignment contract.
    petfold_input = workdir / "petfold_alignment.fasta"
    petfold_input.write_text("".join(
        f">rna_agent_copy_{index}\n{sequence}\n" for index in range(1, 4)
    ))
    petfold_environment = os.environ.copy()
    petfold_environment["PETFOLDBIN"] = str(petfold.parent)
    pet_result = subprocess.run(
        [str(petfold), "-f", str(petfold_input), "-r", str(pet_probabilities)],
        capture_output=True, text=True, check=False, env=petfold_environment,
    )
    if pet_result.returncode:
        detail = (pet_result.stderr or pet_result.stdout).strip()
        raise RuntimeError(f"PETfold failed: {detail or 'no diagnostic output'}")
    pet_lines = [line.strip() for line in pet_result.stdout.splitlines() if line.strip()]
    structure_lines = [line for line in pet_lines if line.startswith("PETfold RNA structure:")]
    if not structure_lines:
        raise RuntimeError("PETfold did not return a parseable secondary structure.")
    pet_structure = structure_lines[-1].split()[-1]
    pet_binary = dot_bracket_matrix(pet_structure)
    pet_scores = np.genfromtxt(pet_probabilities, skip_header=1, skip_footer=1)
    if pet_scores.shape != (len(sequence), len(sequence)):
        raise RuntimeError("PETfold probability matrix length does not match the RNA sequence.")

    vienna_input = workdir / "vienna_input.fasta"
    vienna_input.write_text(f">rna_agent_vienna\n{sequence}\n")
    vienna_output = workdir / "vienna.out"
    try:
        run(
            [str(rnafold), f"--outfile={vienna_output.name}", "-p", "--noPS", str(vienna_input)],
            cwd=workdir,
        )
        vienna_lines = vienna_output.read_text().splitlines()
        if len(vienna_lines) < 3:
            raise RuntimeError("RNAfold did not return a parseable secondary structure.")
        vienna_binary = dot_bracket_matrix(vienna_lines[2].split()[0])
        dot_plot = workdir / "rna_agent_vienna_dp.ps"
        vienna_scores = np.zeros((len(sequence), len(sequence)))
        for line in dot_plot.read_text().splitlines():
            words = line.strip().split()
            if len(words) == 4 and words[-1] == "ubox" and words[0].isdigit():
                i, j, score = int(words[0]) - 1, int(words[1]) - 1, float(words[2])
                vienna_scores[i, j] = vienna_scores[j, i] = score
    except (OSError, subprocess.CalledProcessError) as error:
        # Kaggle images can use an older glibc than a locally obtained RNAfold
        # executable. The official ViennaRNA Python wheel exposes the same
        # folding library and is bundled with the private runtime for this case.
        print(f"RNAfold executable unavailable ({error}); using ViennaRNA Python API.", flush=True)
        try:
            import RNA
        except ImportError as import_error:
            raise RuntimeError("RNAfold failed and the ViennaRNA Python fallback is unavailable.") from import_error
        fold = RNA.fold_compound(sequence)
        structure, mfe = fold.mfe()
        fold.exp_params_rescale(mfe)
        fold.pf()
        vienna_binary = dot_bracket_matrix(structure)
        vienna_scores = np.zeros((len(sequence), len(sequence)))
        probabilities = fold.bpp()
        for i in range(len(sequence)):
            for j in range(i + 1, len(sequence)):
                probability = float(probabilities[i + 1][j + 1])
                vienna_scores[i, j] = vienna_scores[j, i] = math.sqrt(max(probability, 0.0))

    features = np.concatenate(
        [pet_binary[..., None], pet_scores[..., None], vienna_binary[..., None], vienna_scores[..., None]],
        axis=-1,
    )
    feature_path = workdir / "seq_ss.npy"
    np.save(feature_path, features)

    normalized = list(sequence)
    complements = {"A": "U", "U": "A", "G": "C", "C": "G"}
    for index, base in enumerate(normalized):
        if base not in complements:
            partners = np.flatnonzero(pet_binary[index])
            normalized[index] = (
                complements.get(sequence[int(partners[0])], "U")
                if len(partners) else "U"
            )
    normalized_fasta = workdir / "seq.fasta"
    normalized_fasta.write_text(">rna_agent_drfold\n" + "".join(normalized) + "\n")
    return normalized_fasta, feature_path


def require_file(path: Path, label: str) -> None:
    if not path.is_file() or path.stat().st_size == 0:
        raise RuntimeError(f"DRfold stage did not produce {label}: {path}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--petfold", type=Path, required=True)
    parser.add_argument("--rnafold", type=Path, required=True)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--workdir", type=Path, required=True)
    parser.add_argument("--final", type=Path, required=True)
    args = parser.parse_args()
    root = args.root.resolve()
    workdir = args.workdir.resolve()
    workdir.mkdir(parents=True, exist_ok=True)
    stage_log = workdir / "running.log"
    sequence_fasta, features = secondary_structure_features(
        args.input.resolve(), workdir, args.petfold.resolve(), args.rnafold.resolve()
    )
    # Keep the venv entry point intact. Resolving its symlink selects the base
    # interpreter and drops the DRfold environment's site-packages.
    python = sys.executable

    geo_files = []
    for config in ("config1", "config2", "config3"):
        prefix = workdir / f"geo_{config[-1]}"
        run(
            [python, str(root / "DeepGeoPotential" / config / "predict.py"), str(sequence_fasta), str(features), str(prefix)],
            cwd=root, stdout_path=stage_log,
        )
        geo_file = prefix.with_suffix(".npy")
        require_file(geo_file, config)
        geo_files.append(geo_file)

    geo = workdir / "geo"
    run(
        [python, str(root / "scripts" / "combine.py"), str(geo), *(str(path) for path in geo_files)],
        cwd=root, stdout_path=stage_log,
    )
    geo_file = geo.with_suffix(".npy")
    require_file(geo_file, "combined geometry potentials")

    e2e_prefix = workdir / "e2e"
    run(
        [python, str(root / "DeepE2EPotential" / "predict.py"), str(sequence_fasta), str(features), str(e2e_prefix)],
        cwd=root, stdout_path=stage_log,
    )
    e2e_files = [workdir / f"e2e_{index}.npy" for index in range(6)]
    for index, path in enumerate(e2e_files):
        require_file(path, f"end-to-end prediction {index}")

    cg_prefix = workdir / "DPRcg"
    run(
        [python, str(root / "PotentialFold" / "Fold.py"), str(sequence_fasta), str(geo_file), str(cg_prefix), *(str(path) for path in e2e_files)],
        cwd=root, stdout_path=stage_log,
    )
    arena = str((root / "bin" / "Arena").resolve())
    for index in range(6):
        run([arena, str(workdir / f"DPRcg_{index}.pdb"), str(workdir / f"DPR_{index}.pdb"), "6"], stdout_path=stage_log)
    relaxed_input = workdir / "DPRr1.pdb"
    run([arena, str(workdir / "DPRcg.pdb"), str(relaxed_input), "6"], stdout_path=stage_log)
    require_file(relaxed_input, "full-atom structure")

    official_final = workdir / "DPR.pdb"
    run(
        [python, str(root / "scripts" / "refine.py"), str(relaxed_input), str(official_final), "0.6"],
        cwd=root, stdout_path=stage_log,
    )
    require_file(official_final, "final refined structure")
    shutil.copy2(official_final, args.final.resolve())
    print(f"DRfold completed: {args.final.resolve()}", flush=True)


if __name__ == "__main__":
    main()
