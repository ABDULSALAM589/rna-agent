"""Portable evaluation entrypoint copied into ground-truth-only job bundles."""

from __future__ import annotations

from hashlib import sha256
import json
import os
from pathlib import Path
import sys
import zipfile
import shutil


def main() -> None:
    root = input_root()
    sys.path.insert(0, str(root))
    from evaluation.metrics import evaluate_structures
    from evaluation.structure import parse_rna_backbone
    from evaluation.tm_score import calculate_rna_tm_score
    output = Path(os.environ.get("RNA_AGENT_OUTPUT_DIR", "/kaggle/working"))
    output.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((root / "job_manifest.json").read_text())
    predicted_path = root / "predicted_structure.pdb"
    reference_path = root / "reference_structure.pdb"
    atom = manifest["atom_name"]
    predicted = parse_rna_backbone(predicted_path.read_text(errors="replace"), atom_name=atom)
    reference = parse_rna_backbone(
        reference_path.read_text(errors="replace"),
        chain=manifest.get("reference_chain"), atom_name=atom,
    )
    values = evaluate_structures(predicted, reference)
    executable = output / "USalign"
    shutil.copy2(root / "USalign", executable)
    executable.chmod(0o755)
    tm_score = calculate_rna_tm_score(executable, predicted_path, reference_path, atom)
    metrics = {
        **values.__dict__, "tm_score": tm_score,
        "reference_filename": manifest["reference_filename"],
        "reference_checksum": sha256(reference_path.read_bytes()).hexdigest(),
    }
    (output / "metrics.json").write_text(json.dumps(metrics, indent=2, sort_keys=True))
    result = {
        "contract_version": 1, "stage": "evaluation", "status": "completed",
        "request_checksum": manifest["request_checksum"],
        "artifacts": {"metrics.json": sha256((output / "metrics.json").read_bytes()).hexdigest()},
    }
    (output / "result_manifest.json").write_text(json.dumps(result, indent=2, sort_keys=True))


def input_root() -> Path:
    local = Path(__file__).resolve().parent
    if (local / "job_manifest.json").is_file():
        return local
    manifests = list(Path("/kaggle/input").glob("**/job_manifest.json"))
    if len(manifests) == 1:
        return manifests[0].parent
    archives = list(Path("/kaggle/input").glob("**/payload.zip"))
    if len(archives) != 1:
        raise RuntimeError(f"Expected one RNA-Agent payload dataset, found {len(archives)}.")
    destination = Path("/kaggle/working/rna_agent_payload")
    destination.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archives[0]) as archive:
        archive.extractall(destination)
    return destination


if __name__ == "__main__":
    main()
