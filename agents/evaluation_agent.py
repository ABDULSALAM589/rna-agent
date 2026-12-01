"""Specialist agent for evaluation-grounded project answers.

The agent deliberately reads only measured evaluation records and the checked-in
RNA3DB demo bundle. It does not perform literature search or add outside claims.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from database import crud
from evaluation.service import EvaluationService


class EvaluationAgent:
    name = "evaluation_agent"

    def __init__(
        self,
        service: EvaluationService,
        cache_path: str | Path | None = None,
    ):
        self.service = service
        self.cache_path = Path(cache_path) if cache_path else (
            Path(__file__).resolve().parent.parent / "data" / "cache" / "rna3db_demo.json"
        )

    def _cached_bundle(self) -> dict[str, Any]:
        try:
            if self.cache_path.is_file():
                payload = json.loads(self.cache_path.read_text(encoding="utf-8"))
                return payload if isinstance(payload, dict) else {}
        except (OSError, json.JSONDecodeError):
            return {}
        return {}

    def _sequence_records(self) -> list[dict[str, Any]]:
        """Collect target sequences from the local DB and the read-only demo cache.

        The cache is intentionally included here because it is the deterministic
        demo dataset shown in the Evaluation page.  ``Target 1``/``Target1``
        aliases resolve by display order, while exact PDB/chain identifiers and
        registered target names are also accepted.
        """
        # Put the checked-in RNA3DB showcase first: the UI presents these as
        # the demo's Target 1 and Target 2.  Registered user-imported targets
        # follow and remain addressable by their exact name/ID.
        records: list[dict[str, Any]] = []
        cached = self._cached_bundle()
        for target in cached.get("targets") or []:
            sequence = str(target.get("sequence") or "").strip().upper()
            if not sequence:
                continue
            records.append(
                {
                    "target_id": str(target.get("target_id") or ""),
                    "name": str(target.get("target_id") or "RNA3DB target"),
                    "sequence": sequence,
                    "length": target.get("length") or len(sequence),
                    "pdb_id": target.get("pdb_id"),
                    "chain": target.get("chain"),
                    "release_date": target.get("release_date"),
                    "source": "RNA3DB cached evaluation bundle",
                }
            )
        try:
            for target in reversed(crud.list_benchmark_targets()):
                if target.sequence:
                    records.append(
                        {
                            "target_id": str(target.id),
                            "name": target.name,
                            "sequence": target.sequence,
                            "length": len(target.sequence),
                            "pdb_id": target.pdb_id,
                            "chain": target.chain,
                            "source": "local benchmark target registry",
                        }
                    )
        except Exception:
            # Sequence lookup should still work when the optional local DB has
            # not been initialized yet (for example on a fresh demo checkout).
            pass

        return records

    def sequence_answer(self, query: str) -> tuple[str | None, list[dict[str, Any]], list[str]]:
        """Answer a target-sequence question without an LLM or literature call."""
        records = self._sequence_records()
        if not records:
            return None, [], []

        normalized = re.sub(r"[^a-z0-9]+", "", query.casefold())
        ordinal_match = re.search(r"target(\d+)", normalized)
        ordinal = int(ordinal_match.group(1)) if ordinal_match else None
        selected: dict[str, Any] | None = None
        if ordinal is not None and 1 <= ordinal <= len(records):
            selected = records[ordinal - 1]
        else:
            # Prefer exact identifiers/names over a fuzzy substring match.
            for record in records:
                identifiers = {
                    str(record.get("target_id") or "").casefold(),
                    str(record.get("name") or "").casefold(),
                    str(record.get("pdb_id") or "").casefold(),
                }
                if any(identifier and re.sub(r"[^a-z0-9]+", "", identifier) in normalized
                       for identifier in identifiers):
                    selected = record
                    break
        if selected is None:
            return None, [], []

        label = selected.get("name") or selected.get("target_id") or "RNA target"
        target_id = selected.get("target_id") or "not recorded"
        sequence = selected["sequence"]
        source = selected.get("source", "local benchmark target registry")
        answer = (
            f"**{label}** ({target_id}) ki RNA sequence **{len(sequence)} nt** hai:\n\n"
            f"```text\n{sequence}\n```\n\n"
            f"Source: {source}."
        )
        row = {
            "source": "target_sequence",
            "target": label,
            "target_id": target_id,
            "sequence": sequence,
            "length": len(sequence),
            "pdb_id": selected.get("pdb_id"),
            "chain": selected.get("chain"),
            "release_date": selected.get("release_date"),
        }
        return answer, [row], [source]

    def evidence_context(self) -> tuple[str, list[dict[str, Any]], list[str]]:
        """Return bounded, human-readable facts for grounded Chat answers."""
        sections: list[str] = []
        rows: list[dict[str, Any]] = []
        sources: list[str] = []

        evaluations = self.service.list()
        if evaluations:
            sources.append("local evaluation database")
            lines = ["PERSISTED LOCAL EVALUATIONS:"]
            for item in evaluations:
                experiment = crud.get_experiment(item.experiment_id)
                row = {
                    "source": "local",
                    "evaluation_id": item.id,
                    "experiment_id": item.experiment_id,
                    "experiment_name": item.experiment_name,
                    "model": item.model_name,
                    "reference": item.reference_filename,
                    "rmsd_angstrom": item.rmsd,
                    "tm_score": item.tm_score,
                    "lddt": item.p_lddt,
                    "gdt_ts": item.gdt_ts,
                    "coverage": item.coverage,
                    "sequence_identity": item.sequence_identity,
                    "matched_atoms": item.matched_atoms,
                    "runtime_seconds": experiment.runtime_seconds if experiment else None,
                    "peak_memory_mb": experiment.peak_memory_mb if experiment else None,
                }
                rows.append(row)
                lines.append(_format_row(row))
            sections.append("\n".join(lines))

        runs = crud.list_benchmark_runs()
        if runs:
            sources.append("local benchmark run ledger")
            lines = ["PERSISTED BENCHMARK RUNS:"]
            for run in runs:
                target_ids = _json_list(run.target_ids_json)
                model_names = _json_list(run.model_names_json)
                lines.append(
                    f"run_id={run.id}; name={run.name}; status={run.status}; mode={run.mode}; "
                    f"cutoff={run.cutoff or 'none'}; targets={target_ids}; models={model_names}; "
                    f"completed={run.completed_jobs}; failed={run.failed_jobs}"
                )
                for target_id in target_ids:
                    target = crud.get_benchmark_target(target_id)
                    if target is not None:
                        lines.append(
                            f"run_target={target.id}; name={target.name}; "
                            f"template_class={target.template_class}; "
                            f"template_cutoff={target.template_cutoff or 'none'}; "
                            f"best_template={target.best_template_pdb_id or 'none'}; "
                            f"best_identity={target.best_template_identity}"
                        )
                for result in crud.list_benchmark_results(run.id):
                    target = crud.get_benchmark_target(result.target_id)
                    evaluation = crud.get_evaluation(result.evaluation_id) if result.evaluation_id else None
                    # Completed rows are already represented in the persisted
                    # evaluation section above. Keep only failures/pending rows
                    # here so the LLM receives the complete cache rather than a
                    # duplicated, truncated benchmark ledger.
                    if result.status == "completed" and evaluation is not None:
                        continue
                    row = {
                        "source": "local_benchmark",
                        "run_id": run.id,
                        "target_id": result.target_id,
                        "target": target.name if target else f"Target {result.target_id}",
                        "template_class": target.template_class if target else None,
                        "model": result.model_name,
                        "status": result.status,
                        "runtime_seconds": result.runtime_seconds,
                        "rmsd_angstrom": evaluation.rmsd if evaluation else None,
                        "tm_score": evaluation.tm_score if evaluation else None,
                        "lddt": evaluation.p_lddt if evaluation else None,
                        "gdt_ts": evaluation.gdt_ts if evaluation else None,
                        "coverage": evaluation.coverage if evaluation else None,
                        "error": result.error_message,
                    }
                    rows.append(row)
                    lines.append(_format_row(row))
            sections.append("\n".join(lines))

        cached = self._cached_bundle()
        cached_targets = cached.get("targets") or []
        cached_records = cached.get("records") or []
        if cached_targets or cached_records:
            sources.append("RNA3DB cached evaluation bundle")
            lines = [
                "CACHED RNA3DB DEMO EVALUATIONS (read-only; no live inference):",
                f"retrieved_at={cached.get('retrieved_at', 'not recorded')}; "
                f"models={cached.get('models', [])}; targets={len(cached_targets)}",
            ]
            for target in cached_targets:
                scarcity = target.get("template_scarcity") or {}
                msa = target.get("msa") or {}
                lines.append(
                    f"target={target.get('target_id')}; length={target.get('length')}; "
                    f"sequence={target.get('sequence')}; "
                    f"template_class={scarcity.get('classification')}; "
                    f"template_audit={scarcity.get('audit_result')}; cutoff={scarcity.get('cutoff')}; "
                    f"msa_rows={msa.get('supplied_rows')}; neff80={msa.get('neff80')}; "
                    f"input_qa={msa.get('input_qa')}"
                )
            for record in cached_records:
                row = {
                    "source": "cached_rna3db",
                    "target": record.get("target_id"),
                    "model": record.get("model"),
                    "condition": record.get("condition"),
                    "length": record.get("length"),
                    "input_msa_depth": record.get("input_msa_depth"),
                    "rmsd_angstrom": record.get("rmsd_angstrom"),
                    "tm_score": record.get("tm_score"),
                    "lddt": record.get("lddt"),
                    "inf_all": record.get("inf_all"),
                    "runtime_seconds": record.get("runtime_seconds"),
                    "peak_vram_mib": record.get("peak_vram_mib"),
                    "prediction_status": record.get("prediction_status"),
                    "evaluation_status": record.get("evaluation_status"),
                    "coverage_tier": record.get("coverage_tier"),
                }
                rows.append(row)
                lines.append(_format_row(row))
            sections.append("\n".join(lines))

        if not sections:
            return "No persisted or cached evaluation records are available.", [], []
        # Keep the complete read-only demo and measured evaluation sections at
        # the front of the context. A long historical failure ledger must not
        # truncate the metrics users ask about during a demo.
        sections.sort(key=lambda section: 0 if section.startswith("CACHED RNA3DB") else 1)
        return "\n\n".join(sections), rows, sources

    async def compare(self) -> tuple[str, list[dict]]:
        """Keep a deterministic comparison for no-LLM mode and backwards compatibility."""
        leaderboard = self.service.leaderboard()
        if leaderboard:
            lines = [
                "Evaluation leaderboard (higher TM-score/P-lDDT/GDT-TS and lower RMSD are better):",
                "",
            ]
            for index, item in enumerate(leaderboard, 1):
                tm = "unavailable" if item.average_tm_score is None else f"{item.average_tm_score:.3f}"
                lines.append(
                    f"{index}. **{item.model_name}** — mean RMSD {item.average_rmsd:.3f} Å, "
                    f"TM-score {tm}, P-lDDT {item.average_p_lddt:.3f}, "
                    f"GDT-TS {item.average_gdt_ts:.3f}, coverage {item.average_coverage:.1%} "
                    f"across {item.evaluation_count} evaluation(s)."
                )
            lines.extend([
                "",
                "These scores use sequence-order-matched RNA backbone atoms and require scientific review.",
            ])
            return "\n".join(lines), [item.model_dump() for item in leaderboard]

        _, rows, _ = self.evidence_context()
        cached_rows = [row for row in rows if row.get("source") == "cached_rna3db"]
        if cached_rows:
            best = sorted(
                cached_rows,
                key=lambda row: (row.get("tm_score") is not None, row.get("tm_score") or -1),
                reverse=True,
            )[:1]
            best_text = (
                f" Highest cached TM-score is {best[0]['tm_score']:.4f} by "
                f"{best[0].get('model')} on {best[0].get('target')} ({best[0].get('condition')})."
                if best and best[0].get("tm_score") is not None else ""
            )
            return (
                "No live/local evaluation leaderboard is stored yet. The read-only RNA3DB demo "
                f"bundle contains {len(cached_rows)} measured model-condition records.{best_text}",
                cached_rows,
            )
        return (
            "No evaluations are available yet. Run a benchmark or evaluate a completed experiment first.",
            [],
        )


def _json_list(value: str | None) -> list[Any]:
    try:
        parsed = json.loads(value or "[]")
        return parsed if isinstance(parsed, list) else []
    except json.JSONDecodeError:
        return []


def _format_row(row: dict[str, Any]) -> str:
    values = [
        f"{key}={_format_value(value)}"
        for key, value in row.items()
        if value is not None
    ]
    return "- " + "; ".join(values)


def _format_value(value: Any) -> str:
    if isinstance(value, float):
        return f"{value:.5g}"
    if isinstance(value, (list, dict)):
        return json.dumps(value, separators=(",", ":"), default=str)
    return str(value)
