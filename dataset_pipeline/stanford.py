"""Validated Stanford RNA 3D Folding CSV imports and temporal audits."""

from __future__ import annotations

import csv
from datetime import date, datetime, timezone
from hashlib import sha256
import io
import json
import math
from pathlib import Path
import re

from app.config import Settings
from app.schemas import StanfordDatasetImportResponse


SEQUENCE_COLUMNS = {"target_id", "sequence", "temporal_cutoff", "description"}
LABEL_COLUMNS = {"ID", "resname", "resid"}
RNA_ALPHABET = re.compile(r"^[ACGUTNRYSWKMBDHVX.-]+$", re.IGNORECASE)
DEFAULT_CUTOFFS = {"CASP15": "2022-05-27", "CASP16": "2024-09-18"}


class DatasetImportError(ValueError):
    pass


class StanfordDatasetService:
    def __init__(self, settings: Settings):
        self.settings = settings

    def import_dataset(
        self,
        *,
        name: str,
        competition: str,
        split: str,
        benchmark_sequences: bytes,
        labels: bytes | None,
        training_sequences: bytes | None,
        cutoff: str | None,
    ) -> StanfordDatasetImportResponse:
        competition = competition.strip().upper()
        if competition not in {"CASP15", "CASP16", "OTHER"}:
            raise DatasetImportError("competition must be CASP15, CASP16, or OTHER.")
        split = split.strip().lower()
        if split not in {"validation", "test", "train", "custom"}:
            raise DatasetImportError("split must be validation, test, train, or custom.")
        cutoff_value = cutoff.strip() if cutoff else DEFAULT_CUTOFFS.get(competition)
        cutoff_date = _parse_date(cutoff_value, "cutoff") if cutoff_value else None
        sequences = _read_csv(benchmark_sequences, "benchmark sequences")
        _require_columns(sequences, SEQUENCE_COLUMNS, "benchmark sequences")
        if not sequences.rows:
            raise DatasetImportError("Benchmark sequence CSV contains no targets.")

        warnings: list[str] = []
        targets: list[dict] = []
        seen: set[str] = set()
        for row_number, row in enumerate(sequences.rows, start=2):
            target_id = row.get("target_id", "").strip()
            sequence = re.sub(r"\s+", "", row.get("sequence", "")).upper()
            if not target_id or not sequence:
                raise DatasetImportError(f"Missing target_id or sequence on row {row_number}.")
            if target_id in seen:
                raise DatasetImportError(f"Duplicate target_id {target_id!r}.")
            if not RNA_ALPHABET.fullmatch(sequence):
                raise DatasetImportError(f"Unsupported sequence characters for {target_id!r}.")
            seen.add(target_id)
            targets.append({
                "target_id": target_id,
                "sequence": sequence,
                "sequence_length": len(sequence),
                "temporal_cutoff": row.get("temporal_cutoff", "").strip() or None,
                "description": row.get("description", "").strip() or None,
                "label_rows": 0,
                "coordinate_conformations": 0,
                "label_coverage": 0.0,
            })

        coordinate_rows = 0
        labeled_targets: set[str] = set()
        reference_candidates: dict[
            str, dict[int, list[tuple[int, str, float, float, float]]]
        ] = {}
        if labels:
            label_table = _read_csv(labels, "labels")
            _require_columns(label_table, LABEL_COLUMNS, "labels")
            coordinate_groups = _coordinate_groups(label_table.fieldnames)
            if not coordinate_groups:
                raise DatasetImportError("Labels CSV has no complete x_N/y_N/z_N coordinate set.")
            by_id = {item["target_id"]: item for item in targets}
            ordered_ids = sorted(by_id, key=len, reverse=True)
            unknown = 0
            for row in label_table.rows:
                raw_id = row.get("ID", "").strip()
                target_id = next((item for item in ordered_ids if raw_id.startswith(f"{item}_")), None)
                if target_id is None:
                    unknown += 1
                    continue
                target = by_id[target_id]
                target["label_rows"] += 1
                labeled_targets.add(target_id)
                populated = 0
                for conformation, (x, y, z) in enumerate(coordinate_groups, start=1):
                    values = (row.get(x, "").strip(), row.get(y, "").strip(), row.get(z, "").strip())
                    if all(values):
                        try:
                            xyz = tuple(float(value) for value in values)
                        except ValueError as exc:
                            raise DatasetImportError(f"Non-numeric coordinate in label {raw_id!r}.") from exc
                        if not all(math.isfinite(value) and abs(value) < 1e10 for value in xyz):
                            continue
                        populated += 1
                        coordinate_rows += 1
                        try:
                            residue_number = int(row.get("resid", "").strip())
                        except ValueError as exc:
                            raise DatasetImportError(f"Invalid residue number in label {raw_id!r}.") from exc
                        residue = row.get("resname", "").strip().upper()
                        if residue in {"A", "C", "G", "U"}:
                            reference_candidates.setdefault(target_id, {}).setdefault(
                                conformation, []
                            ).append(
                            (residue_number, residue, xyz[0], xyz[1], xyz[2])
                        )
            if unknown:
                warnings.append(f"Ignored {unknown} label rows that did not match an imported target.")
        elif split != "test":
            warnings.append("No labels CSV supplied; structural evaluation is not yet possible.")

        leakage_ids: list[str] = []
        training_count = 0
        if training_sequences:
            training = _read_csv(training_sequences, "training sequences")
            _require_columns(training, SEQUENCE_COLUMNS, "training sequences")
            training_count = len(training.rows)
            if cutoff_date:
                for row in training.rows:
                    published = row.get("temporal_cutoff", "").strip()
                    if not published:
                        continue
                    try:
                        published_date = _parse_date(published, "temporal_cutoff")
                    except DatasetImportError:
                        warnings.append(f"Skipped invalid training date for {row.get('target_id') or 'unknown target'}.")
                        continue
                    if published_date > cutoff_date:
                        leakage_ids.append(row.get("target_id", "").strip() or "unknown")
            else:
                warnings.append("Training data was supplied without a cutoff; leakage was not assessed.")

        digest = sha256(benchmark_sequences + (labels or b"") + (training_sequences or b"")).hexdigest()
        import_id = digest[:16]
        now = datetime.now(timezone.utc)
        reference_dir = self.settings.dataset_dir / f"stanford-{import_id}" / "references"
        if reference_candidates:
            reference_dir.mkdir(parents=True, exist_ok=True)
            for target in targets:
                candidates = {
                    index: rows for index, rows in
                    reference_candidates.get(target["target_id"], {}).items()
                    if len(rows) >= 3
                }
                target["coordinate_conformations"] = len(candidates)
                selected_index = max(
                    candidates, key=lambda index: (len(candidates[index]), -index),
                    default=None,
                )
                rows = sorted(candidates.get(selected_index, []))
                target["selected_conformation"] = selected_index
                target["label_coverage"] = round(
                    min(1.0, len(rows) / target["sequence_length"]), 6
                )
                if not rows:
                    target["reference_filename"] = None
                    continue
                filename = f"{_safe_id(target['target_id'])}-c1prime.pdb"
                (reference_dir / filename).write_text(
                    _render_c1_reference(target["target_id"], rows), encoding="utf-8"
                )
                target["reference_filename"] = filename
        else:
            for target in targets:
                target["reference_filename"] = None
                target["selected_conformation"] = None
                target["label_coverage"] = 0.0
        incomplete = [item["target_id"] for item in targets if item["label_coverage"] < 1.0]
        if labels and incomplete:
            warnings.append(
                f"{len(incomplete)} targets have incomplete coordinate coverage in their best valid conformation."
            )
        manifest = {
            "id": import_id,
            "name": name.strip(),
            "source": "Stanford RNA 3D Folding (Kaggle)",
            "competition": competition,
            "split": split,
            "cutoff": cutoff_value,
            "target_count": len(targets),
            "labeled_target_count": len(labeled_targets),
            "coordinate_rows": coordinate_rows,
            "training_target_count": training_count,
            "temporal_leakage_count": len(leakage_ids),
            "leakage_target_ids": leakage_ids,
            "warnings": warnings,
            "targets": targets,
            "checksum": digest,
            "created_at": now.isoformat(),
        }
        self.settings.dataset_dir.mkdir(parents=True, exist_ok=True)
        path = self.settings.dataset_dir / f"stanford-{import_id}.json"
        path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        return self._response(manifest)

    def list_imports(self) -> list[StanfordDatasetImportResponse]:
        if not self.settings.dataset_dir.exists():
            return []
        manifests = []
        for path in self.settings.dataset_dir.glob("stanford-*.json"):
            try:
                manifests.append(json.loads(path.read_text(encoding="utf-8")))
            except (OSError, json.JSONDecodeError):
                continue
        manifests.sort(key=lambda item: item.get("created_at", ""), reverse=True)
        return [self._response(item) for item in manifests]

    def manifest(self, import_id: str) -> Path:
        if not re.fullmatch(r"[a-f0-9]{16}", import_id):
            raise LookupError("Dataset import not found.")
        path = (self.settings.dataset_dir / f"stanford-{import_id}.json").resolve()
        root = self.settings.dataset_dir.resolve()
        if root not in path.parents or not path.is_file():
            raise LookupError("Dataset import not found.")
        return path

    def benchmark_payloads(self, import_id: str, target_ids: list[str]) -> list[dict]:
        manifest_path = self.manifest(import_id)
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        selected = set(target_ids)
        available = {item["target_id"]: item for item in manifest["targets"]}
        if selected:
            missing = sorted(selected - set(available))
            if missing:
                raise LookupError(f"Dataset targets not found: {', '.join(missing)}.")
        else:
            selected = set(available)
        payloads = []
        reference_root = (self.settings.dataset_dir / f"stanford-{import_id}" / "references").resolve()
        for target_id in sorted(selected):
            target = available[target_id]
            filename = target.get("reference_filename")
            if not filename:
                continue
            path = (reference_root / filename).resolve()
            if reference_root not in path.parents or not path.is_file():
                raise LookupError(f"Reference artifact for {target_id} is unavailable.")
            payloads.append({
                "name": f"{manifest['competition']} · {target_id}",
                "filename": filename,
                "content": path.read_bytes(),
                "chain": "A",
                "atom_name": "C1'",
                "sequence_override": target["sequence"],
                "pdb_id": None,
                "notes": (
                    f"Imported from Stanford RNA 3D Folding {manifest['competition']} "
                    f"{manifest['split']} manifest {import_id}; cutoff {manifest.get('cutoff') or 'not set'}."
                ),
            })
        if not payloads:
            raise DatasetImportError("Selected targets do not contain usable coordinate labels.")
        return payloads

    @staticmethod
    def _response(item: dict) -> StanfordDatasetImportResponse:
        return StanfordDatasetImportResponse(
            id=item["id"], name=item["name"], competition=item["competition"],
            split=item["split"], cutoff=item.get("cutoff"),
            target_count=item["target_count"],
            labeled_target_count=item["labeled_target_count"],
            coordinate_rows=item["coordinate_rows"],
            training_target_count=item.get("training_target_count", 0),
            temporal_leakage_count=item["temporal_leakage_count"],
            leakage_target_ids=item.get("leakage_target_ids", []),
            warnings=item.get("warnings", []),
            manifest_url=f"/datasets/stanford/{item['id']}/manifest",
            created_at=datetime.fromisoformat(item["created_at"]),
        )


class _CSVTable:
    def __init__(self, fieldnames: list[str], rows: list[dict[str, str]]):
        self.fieldnames = fieldnames
        self.rows = rows


def _read_csv(content: bytes, label: str) -> _CSVTable:
    if not content or b"\x00" in content[:4096]:
        raise DatasetImportError(f"{label.title()} must be a non-empty text CSV.")
    try:
        text = content.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise DatasetImportError(f"{label.title()} must use UTF-8 encoding.") from exc
    reader = csv.DictReader(io.StringIO(text))
    if not reader.fieldnames:
        raise DatasetImportError(f"{label.title()} has no header row.")
    fieldnames = [name.strip() for name in reader.fieldnames]
    rows = [{(key or "").strip(): (value or "") for key, value in row.items()} for row in reader]
    return _CSVTable(fieldnames, rows)


def _require_columns(table: _CSVTable, required: set[str], label: str) -> None:
    missing = sorted(required - set(table.fieldnames))
    if missing:
        raise DatasetImportError(f"{label.title()} is missing columns: {', '.join(missing)}.")


def _coordinate_groups(fieldnames: list[str]) -> list[tuple[str, str, str]]:
    suffixes = sorted(
        {name[2:] for name in fieldnames if re.fullmatch(r"x_\d+", name)},
        key=int,
    )
    return [(f"x_{suffix}", f"y_{suffix}", f"z_{suffix}") for suffix in suffixes if f"y_{suffix}" in fieldnames and f"z_{suffix}" in fieldnames]


def _parse_date(value: str | None, field: str) -> date:
    try:
        return date.fromisoformat(value or "")
    except ValueError as exc:
        raise DatasetImportError(f"{field} must use YYYY-MM-DD format.") from exc


def _safe_id(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", value)[:120]


def _render_c1_reference(
    target_id: str, rows: list[tuple[int, str, float, float, float]]
) -> str:
    lines = [
        f"HEADER    STANFORD RNA 3D FOLDING {target_id[:40]}",
        "REMARK   1 C1' REPRESENTATIVE-ATOM REFERENCE GENERATED FROM COMPETITION LABELS",
    ]
    for serial, (resid, residue, x, y, z) in enumerate(rows, start=1):
        lines.append(
            f"ATOM  {serial:5d}  C1' {residue:>3s} A{resid:4d}    "
            f"{x:8.3f}{y:8.3f}{z:8.3f}  1.00  0.00           C"
        )
    lines.extend(["TER", "END"])
    return "\n".join(lines) + "\n"
