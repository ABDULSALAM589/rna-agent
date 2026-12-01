"""Portable prediction entrypoint copied into every remote job bundle."""

from __future__ import annotations

from hashlib import sha256
import json
import math
import os
from pathlib import Path
import subprocess
from time import monotonic
import zipfile


def mock_pdb(sequence: str, radius: float, rise: float, twist: float) -> str:
    lines = ["HEADER    RNA-AGENT REMOTE PIPELINE CHECK"]
    for index, base in enumerate(sequence, 1):
        angle = math.radians((index - 1) * twist)
        x, y, z = radius * math.cos(angle), radius * math.sin(angle), (index - 1) * rise
        lines.append(
            f"ATOM  {2 * index - 1:5d}  P   {base:>3s} A{index:4d}    "
            f"{x:8.3f}{y:8.3f}{z:8.3f}  1.00 20.00           P"
        )
        lines.append(
            f"ATOM  {2 * index:5d}  C1' {base:>3s} A{index:4d}    "
            f"{x:8.3f}{y:8.3f}{z:8.3f}  1.00 20.00           C"
        )
    lines.extend(["TER", "END"])
    return "\n".join(lines) + "\n"


def main() -> None:
    started = monotonic()
    root = input_root()
    output = Path(os.environ.get("RNA_AGENT_OUTPUT_DIR", "/kaggle/working"))
    output.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((root / "job_manifest.json").read_text())
    structure = output / "predicted_structure.pdb"
    if manifest["model_name"] == "mock-rna-helix":
        values = manifest["parameters"]
        structure.write_text(mock_pdb(
            manifest["sequence"], values["radius"], values["rise"], values["twist"]
        ))
    else:
        command = manifest.get("remote_command") or []
        if not command:
            raise RuntimeError(
                f"No Kaggle command is configured for model {manifest['model_name']!r}."
            )
        replacements = {
            "{input}": str((root / "input.fasta").resolve()),
            "{output}": str(structure.resolve()),
            "{features}": str((root / "features").resolve()),
        }
        expanded = [_resolve_kaggle_input(replacements.get(value, value)) for value in command]
        subprocess.run(expanded, cwd=root, check=True, timeout=manifest["timeout_seconds"])
    if not structure.is_file() or structure.stat().st_size == 0:
        raise RuntimeError("Prediction produced no structure artifact.")
    result = {
        "contract_version": 1,
        "stage": "prediction",
        "status": "completed",
        "model_name": manifest["model_name"],
        "model_version": manifest["model_version"],
        "runtime_seconds": monotonic() - started,
        "artifacts": {"predicted_structure.pdb": sha256(structure.read_bytes()).hexdigest()},
        "request_checksum": manifest["request_checksum"],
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


def _resolve_kaggle_input(value: str) -> str:
    """Resolve both legacy and current Kaggle dataset mount layouts.

    Kaggle may mount a source as either ``/kaggle/input/<slug>`` or under
    ``/kaggle/input/datasets/<owner>/<slug>``. Server-controlled command
    entries remain deterministic while this lookup handles that platform
    detail without enabling shell expansion.
    """
    candidate = Path(value)
    if not candidate.is_absolute() or "/kaggle/input/" not in value or candidate.exists():
        return value
    matches = [path for path in Path("/kaggle/input").glob(f"**/{candidate.name}") if path.is_file()]
    if len(matches) == 1:
        return str(matches[0].resolve())
    if not matches:
        return value
    raise RuntimeError(f"Ambiguous Kaggle input executable {candidate.name!r}.")


if __name__ == "__main__":
    main()
