"""Persistent ground-truth evaluation and model comparison service."""

from __future__ import annotations

from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path

from app.config import Settings
from app.schemas import EvaluationResponse, LeaderboardEntry
from database import crud
from database.models import Evaluation
from evaluation.metrics import evaluate_structures
from evaluation.structure import StructureParseError, parse_rna_backbone
from evaluation.tm_score import calculate_rna_tm_score
from experiments.service import ExperimentService


class EvaluationService:
    def __init__(self, settings: Settings, experiments: ExperimentService):
        self.settings = settings
        self.experiments = experiments

    def evaluate(
        self,
        experiment_id: int,
        filename: str,
        content: bytes,
        reference_chain: str | None = None,
        atom_name: str = "P",
    ) -> EvaluationResponse:
        experiment = crud.get_experiment(experiment_id)
        if experiment is None:
            raise LookupError("Experiment not found.")
        predicted_path = self.experiments.artifact(experiment_id)
        safe_name = Path(filename).name
        if Path(safe_name).suffix.lower() not in {".pdb", ".ent"}:
            raise ValueError("The reference structure must be a PDB or ENT text file.")
        limit = self.settings.evaluation_max_upload_mb * 1024 * 1024
        if not content or len(content) > limit:
            raise ValueError(
                f"Reference structure must be between 1 byte and {self.settings.evaluation_max_upload_mb} MB."
            )
        if b"\x00" in content[:4096]:
            raise ValueError("The reference structure must be a text PDB file.")
        try:
            reference_text = content.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise ValueError("The reference structure is not valid UTF-8 text.") from exc
        normalized_atom = atom_name.strip().replace("*", "'")
        if normalized_atom not in {"P", "C1'"}:
            raise ValueError("atom_name must be P or C1'.")
        predicted = parse_rna_backbone(
            predicted_path.read_text(errors="replace"), atom_name=normalized_atom
        )
        reference = parse_rna_backbone(
            reference_text, chain=reference_chain, atom_name=normalized_atom
        )
        result = evaluate_structures(predicted, reference)
        notes = [
            f"Metrics use one {normalized_atom} atom per paired RNA residue after global sequence alignment.",
            f"RMSD is calculated after Kabsch rigid-body alignment; local-distance scoring uses {normalized_atom} distances.",
        ]
        if not reference_chain and reference.total_candidate_atoms > len(reference.coordinates):
            notes.append(
                f"Reference chain {reference.chain} was selected automatically as the longest RNA chain."
            )
        if result.coverage < 1:
            notes.append("Structures have different evaluated lengths; unmatched residues were excluded.")
        if result.sequence_identity < 1:
            notes.append("Matched residue names differ; verify sequence and chain correspondence.")
        checksum = sha256(content).hexdigest()
        reference_path = self.settings.evaluation_dir / f"reference-{checksum[:20]}.pdb"
        reference_path.write_bytes(content)
        tm_score = calculate_rna_tm_score(
            self.settings.usalign_path, predicted_path, reference_path, normalized_atom
        )
        notes.append(
            "TM-score is calculated by US-align in sequence-independent RNA mode, "
            "normalized by the experimental reference length."
        )
        item = crud.create_evaluation(
            experiment_id=experiment_id,
            model_name=experiment.model_name,
            reference_filename=safe_name[:255],
            reference_checksum=checksum,
            reference_path=str(reference_path.resolve()),
            atom_name=result.atom_name,
            predicted_chain=result.predicted_chain,
            reference_chain=result.reference_chain,
            matched_atoms=result.matched_atoms,
            predicted_atoms=result.predicted_atoms,
            reference_atoms=result.reference_atoms,
            coverage=result.coverage,
            sequence_identity=result.sequence_identity,
            rmsd=result.rmsd,
            p_lddt=result.p_lddt,
            gdt_ts=result.gdt_ts,
            tm_score=tm_score,
            notes_json=json.dumps(notes),
        )
        return self.to_response(item)

    def get(self, evaluation_id: int) -> EvaluationResponse:
        item = crud.get_evaluation(evaluation_id)
        if item is None:
            raise LookupError("Evaluation not found.")
        return self.to_response(item)

    def list(self) -> list[EvaluationResponse]:
        return [self.to_response(item) for item in crud.list_evaluations()]

    def leaderboard(self) -> list[LeaderboardEntry]:
        groups: dict[tuple[str, str], list[Evaluation]] = defaultdict(list)
        for item in crud.list_evaluations():
            groups[(item.model_name, item.atom_name)].append(item)
        rows = []
        for (model_name, atom_name), items in groups.items():
            count = len(items)
            rows.append(
                LeaderboardEntry(
                    model_name=model_name,
                    atom_name=atom_name,
                    evaluation_count=count,
                    average_rmsd=sum(item.rmsd for item in items) / count,
                    best_rmsd=min(item.rmsd for item in items),
                    average_p_lddt=sum(item.p_lddt for item in items) / count,
                    average_gdt_ts=sum(item.gdt_ts for item in items) / count,
                    average_tm_score=(
                        sum(item.tm_score for item in items if item.tm_score is not None)
                        / sum(item.tm_score is not None for item in items)
                        if any(item.tm_score is not None for item in items) else None
                    ),
                    average_coverage=sum(item.coverage for item in items) / count,
                )
            )
        return sorted(rows, key=lambda item: (item.average_rmsd, -item.average_p_lddt))

    def reference_artifact(self, evaluation_id: int) -> Path:
        item = crud.get_evaluation(evaluation_id)
        if item is None:
            raise LookupError("Evaluation not found.")
        path = Path(item.reference_path).resolve()
        root = self.settings.evaluation_dir.resolve()
        if root not in path.parents or not path.is_file():
            raise LookupError("Reference artifact is unavailable.")
        return path

    def report(self, evaluation_id: int) -> str:
        item = self.get(evaluation_id)
        notes = "\n".join(f"- {note}" for note in item.notes)
        tm_score = "unavailable" if item.tm_score is None else f"{item.tm_score:.5f}"
        return f"""# RNA-Agent Evaluation Report

## Run

- Evaluation: {item.id}
- Experiment: {item.experiment_id} — {item.experiment_name}
- Model: {item.model_name}
- Reference: {item.reference_filename}, chain {item.reference_chain}
- Atom selection: {item.atom_name}

## Metrics

| Metric | Value |
|---|---:|
| Kabsch-aligned {item.atom_name} RMSD | {item.rmsd:.4f} Å |
| local-distance score | {item.p_lddt:.4f} |
| GDT-TS | {item.gdt_ts:.4f} |
| RNA TM-score | {tm_score} |
| Matched-residue coverage | {item.coverage:.2%} |
| Sequence identity | {item.sequence_identity:.2%} |
| Matched atoms | {item.matched_atoms} |

## Interpretation notes

{notes}

This report is an automated local comparison and requires scientific review.
"""

    @staticmethod
    def to_response(item: Evaluation) -> EvaluationResponse:
        experiment = crud.get_experiment(item.experiment_id)
        return EvaluationResponse(
            id=item.id,
            experiment_id=item.experiment_id,
            experiment_name=experiment.name if experiment else f"Experiment {item.experiment_id}",
            model_name=item.model_name,
            reference_filename=item.reference_filename,
            atom_name=item.atom_name,
            predicted_chain=item.predicted_chain,
            reference_chain=item.reference_chain,
            matched_atoms=item.matched_atoms,
            predicted_atoms=item.predicted_atoms,
            reference_atoms=item.reference_atoms,
            coverage=item.coverage,
            sequence_identity=item.sequence_identity,
            rmsd=item.rmsd,
            p_lddt=item.p_lddt,
            gdt_ts=item.gdt_ts,
            tm_score=item.tm_score,
            notes=json.loads(item.notes_json),
            predicted_structure_url=f"/experiments/{item.experiment_id}/structure",
            reference_structure_url=f"/evaluations/{item.id}/reference",
            report_url=f"/evaluations/{item.id}/report",
            created_at=item.created_at,
        )
