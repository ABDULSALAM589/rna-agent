"""Feature discovery agent for externally sourced model inputs.

The agent never fabricates an MSA or secondary structure.  It registers artifacts
retrieved by the researcher or another trusted source, preserves provenance, and
checks them against each model adapter's declared input contract.
"""

from __future__ import annotations

from datetime import date
from hashlib import sha256
import json
from pathlib import Path
import re

from app.config import Settings
from app.schemas import FeatureArtifactResponse
from database import crud
from database.models import FeatureArtifact


FEATURE_EXTENSIONS = {
    "msa": {".a3m", ".aln", ".fa", ".fasta", ".sto"},
    "secondary_structure": {".bpseq", ".ct", ".dbn", ".dot", ".json"},
    "supporting": {".csv", ".json", ".npz", ".txt", ".tsv"},
}


class FeatureAgent:
    name = "feature_agent"

    def __init__(self, settings: Settings):
        self.settings = settings

    def register(
        self,
        *,
        target_id: int,
        kind: str,
        source_name: str,
        source_url: str | None,
        database_version: str | None,
        retrieval_date: str,
        filename: str,
        content: bytes,
        metadata: dict | None = None,
    ) -> FeatureArtifactResponse:
        target = crud.get_benchmark_target(target_id)
        if target is None:
            raise LookupError("Benchmark target not found.")
        if kind not in FEATURE_EXTENSIONS:
            raise ValueError("kind must be msa, secondary_structure, or supporting.")
        try:
            date.fromisoformat(retrieval_date)
        except ValueError as exc:
            raise ValueError("retrieval_date must be a valid YYYY-MM-DD date.") from exc
        safe_name = Path(filename).name
        suffix = Path(safe_name).suffix.lower()
        if suffix not in FEATURE_EXTENSIONS[kind]:
            allowed = ", ".join(sorted(FEATURE_EXTENSIONS[kind]))
            raise ValueError(f"Unsupported {kind} file type. Allowed: {allowed}.")
        limit = self.settings.dataset_max_upload_mb * 1024 * 1024
        if not content or len(content) > limit:
            raise ValueError("Feature artifact must be non-empty and within the upload limit.")
        if not source_name.strip():
            raise ValueError("A source name is required for provenance.")
        if source_url and not re.match(r"^https?://", source_url):
            raise ValueError("source_url must use http or https.")
        checksum = sha256(content).hexdigest()
        directory = (self.settings.feature_dir / f"target-{target_id}").resolve()
        root = self.settings.feature_dir.resolve()
        if root != directory.parent:
            raise ValueError("Invalid feature storage path.")
        directory.mkdir(parents=True, exist_ok=True)
        stored_path = directory / f"{checksum[:20]}-{safe_name}"
        stored_path.write_bytes(content)
        item = crud.create_feature_artifact(
            target_id=target_id,
            kind=kind,
            source_name=source_name.strip(),
            source_url=source_url.strip() if source_url else None,
            database_version=database_version.strip() if database_version else None,
            retrieval_date=retrieval_date,
            filename=safe_name[:255],
            checksum=checksum,
            stored_path=str(stored_path),
            metadata_json=json.dumps(metadata or {}, sort_keys=True),
        )
        return self.to_response(item)

    def discover(self, target_id: int) -> list[FeatureArtifactResponse]:
        if crud.get_benchmark_target(target_id) is None:
            raise LookupError("Benchmark target not found.")
        return [self.to_response(item) for item in crud.list_feature_artifacts(target_id)]

    def list(self, target_id: int | None = None) -> list[FeatureArtifactResponse]:
        return [self.to_response(item) for item in crud.list_feature_artifacts(target_id)]

    def prepare_model_inputs(self, target_id: int, adapters: list) -> dict:
        artifacts = self.discover(target_id)
        available = {item.kind for item in artifacts}
        models = []
        for adapter in adapters:
            required = list(getattr(adapter, "required_features", ()))
            optional = list(getattr(adapter, "optional_features", ()))
            missing = sorted(set(required) - available)
            models.append({
                "model": adapter.name,
                "model_version": adapter.version,
                "required_features": required,
                "optional_features": optional,
                "missing_required_features": missing,
                "ready": not missing,
                "input_note": getattr(adapter, "input_note", None),
            })
        return {
            "target_id": target_id,
            "artifacts": [item.model_dump(mode="json") for item in artifacts],
            "models": models,
        }

    @staticmethod
    def to_response(item: FeatureArtifact) -> FeatureArtifactResponse:
        target = crud.get_benchmark_target(item.target_id)
        return FeatureArtifactResponse(
            id=item.id,
            target_id=item.target_id,
            target_name=target.name if target else f"Target {item.target_id}",
            kind=item.kind,
            source_name=item.source_name,
            source_url=item.source_url,
            database_version=item.database_version,
            retrieval_date=item.retrieval_date,
            filename=item.filename,
            checksum=item.checksum,
            metadata=json.loads(item.metadata_json or "{}"),
            created_at=item.created_at,
        )
