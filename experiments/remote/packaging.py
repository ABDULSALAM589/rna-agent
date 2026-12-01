"""Create checksum-bound, leakage-safe portable remote job bundles."""

from __future__ import annotations

from hashlib import sha256
import json
from pathlib import Path
import re
import shutil
import zipfile

from app.config import Settings
from experiments.remote.runtime_registry import (
    EVALUATION_MODULES,
    EVALUATION_ENTRYPOINT,
    PREDICTION_ENTRYPOINT,
    evaluation_runtime_digest,
    file_digest,
)


def _checksum(payload: dict) -> str:
    material = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    return sha256(material).hexdigest()


class RemoteJobPackager:
    def __init__(self, settings: Settings):
        self.settings = settings

    def prediction(
        self, *, job_id: int, model_name: str, model_version: str, sequence: str,
        parameters: dict, accelerator: str, feature_paths: list[Path] | None = None,
    ) -> tuple[Path, dict]:
        package = self._fresh(job_id)
        features = package / "features"
        features.mkdir()
        copied = []
        for index, source in enumerate(feature_paths or []):
            destination = features / f"{index:03d}-{source.name}"
            shutil.copy2(source, destination)
            copied.append({"name": destination.name, "sha256": sha256(destination.read_bytes()).hexdigest()})
        runtime = self.settings.remote_model_runtime(model_name)
        if model_name != "mock-rna-helix" and (not runtime["sources"] or not runtime["command"]):
            raise ValueError(
                f"Remote model {model_name!r} requires a fixed private runtime dataset "
                "and server-controlled command."
            )
        manifest = {
            "contract_version": 1, "stage": "prediction", "job_id": job_id,
            "model_name": model_name, "model_version": model_version,
            "sequence": sequence, "parameters": parameters,
            "features": copied,
            "remote_command": runtime["command"],
            "runtime_sources": runtime["sources"],
            "runtime_version": runtime["version"],
            "entrypoint_sha256": file_digest(PREDICTION_ENTRYPOINT),
            "timeout_seconds": self.settings.remote_job_timeout_seconds,
        }
        manifest["request_checksum"] = _checksum(manifest)
        (package / "job_manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True))
        (package / "input.fasta").write_text(f">rna_agent_remote_{job_id}\n{sequence}\n")
        shutil.copy2(PREDICTION_ENTRYPOINT, package / "run_remote.py")
        self._input_dataset(package, job_id, "prediction")
        self._metadata(package, job_id, "prediction", accelerator, model_name)
        return package, manifest

    def evaluation(
        self, *, job_id: int, predicted_path: Path, reference_path: Path,
        reference_filename: str, reference_chain: str, atom_name: str,
        accelerator: str,
    ) -> tuple[Path, dict]:
        package = self._fresh(job_id)
        shutil.copy2(predicted_path, package / "predicted_structure.pdb")
        shutil.copy2(reference_path, package / "reference_structure.pdb")
        evaluation_dir = Path(__file__).resolve().parents[2] / "evaluation"
        copied_eval = package / "evaluation"
        copied_eval.mkdir()
        for name in EVALUATION_MODULES:
            shutil.copy2(evaluation_dir / name, copied_eval / name)
        shutil.copy2(self.settings.usalign_path, package / "USalign")
        manifest = {
            "contract_version": 1, "stage": "evaluation", "job_id": job_id,
            "reference_filename": Path(reference_filename).name,
            "reference_chain": reference_chain, "atom_name": atom_name,
            "prediction_checksum": sha256(predicted_path.read_bytes()).hexdigest(),
            "reference_checksum": sha256(reference_path.read_bytes()).hexdigest(),
            "runtime_version": self.settings.evaluation_runtime_version,
            "runtime_sha256": evaluation_runtime_digest(evaluation_dir, self.settings.usalign_path),
        }
        manifest["request_checksum"] = _checksum(manifest)
        (package / "job_manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True))
        shutil.copy2(EVALUATION_ENTRYPOINT, package / "run_remote.py")
        self._input_dataset(package, job_id, "evaluation")
        self._metadata(package, job_id, "evaluation", accelerator, None)
        return package, manifest

    def _fresh(self, job_id: int) -> Path:
        package = (self.settings.remote_job_dir / str(job_id) / "package").resolve()
        root = self.settings.remote_job_dir.resolve()
        if root not in package.parents:
            raise ValueError("Invalid remote job package path.")
        if package.exists():
            shutil.rmtree(package)
        package.mkdir(parents=True)
        return package

    def _metadata(
        self, package: Path, job_id: int, stage: str, accelerator: str,
        model_name: str | None,
    ) -> None:
        username = self.settings.kaggle_username or "configure-kaggle-username"
        # Keep the id slug aligned with the human-readable title.  Kaggle
        # accepts mismatched ids as unnamed private notebooks, which cannot be
        # polled later through the kernels API.
        slug = re.sub(r"[^a-z0-9-]", "-", f"rna-agent-{stage}-job-{job_id}".lower())[:50]
        metadata = {
            "id": f"{username}/{slug}", "title": f"RNA-Agent {stage} job {job_id}",
            "code_file": "run_remote.py", "language": "python", "kernel_type": "script",
            "is_private": True, "enable_gpu": accelerator == "gpu",
            "enable_tpu": accelerator == "tpu",
            "enable_internet": self.settings.kaggle_enable_internet,
            "dataset_sources": self.settings.remote_model_runtime(model_name or "")["sources"],
            "competition_sources": [], "kernel_sources": [],
        }
        (package / "kernel-metadata.json").write_text(json.dumps(metadata, indent=2, sort_keys=True))

    def _input_dataset(self, package: Path, job_id: int, stage: str) -> None:
        """Bundle non-code inputs because Kaggle kernels upload only code_file."""
        dataset = package / "input_dataset"
        dataset.mkdir()
        payload = dataset / "payload.zip"
        excluded = {"run_remote.py", "kernel-metadata.json", "input_dataset"}
        with zipfile.ZipFile(payload, "w", compression=zipfile.ZIP_DEFLATED) as archive:
            for path in package.rglob("*"):
                relative = path.relative_to(package)
                if not path.is_file() or relative.parts[0] in excluded:
                    continue
                archive.write(path, relative.as_posix())
        username = self.settings.kaggle_username or "configure-kaggle-username"
        slug = re.sub(
            r"[^a-z0-9-]", "-", f"rna-agent-{stage}-inputs-{job_id}".lower()
        )[:50]
        metadata = {
            "id": f"{username}/{slug}",
            "title": f"RNA-Agent {stage} inputs {job_id}",
            "licenses": [{"name": "CC0-1.0"}],
        }
        (dataset / "dataset-metadata.json").write_text(
            json.dumps(metadata, indent=2, sort_keys=True)
        )
