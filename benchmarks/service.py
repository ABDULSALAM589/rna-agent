"""Persistent benchmark targets, RCSB imports, and reproducible batch runs."""

from __future__ import annotations

import csv
from hashlib import sha256
import io
import json
from pathlib import Path
import re
from datetime import date, datetime, timezone

import httpx

from app.config import Settings
from app.schemas import (
    AgenticBenchmarkRunRequest,
    BenchmarkResultResponse, BenchmarkRunRequest, BenchmarkRunResponse,
    BenchmarkTargetResponse, ExperimentCreateRequest,
    TemplateClassificationRequest,
)
from agents.feature_agent import FeatureAgent
from database import crud
from database.models import BenchmarkResult, BenchmarkRun, BenchmarkTarget
from evaluation.service import EvaluationService
from evaluation.structure import parse_rna_backbone
from experiments.service import ExperimentService
from experiments.remote.service import RemoteExecutionService
from tools.http import ExternalToolError
from tools.rcsb import RCSBClient


class BenchmarkService:
    def __init__(
        self,
        settings: Settings,
        experiments: ExperimentService,
        evaluations: EvaluationService,
        rcsb: RCSBClient,
        feature_agent: FeatureAgent | None = None,
    ):
        self.settings = settings
        self.experiments = experiments
        self.evaluations = evaluations
        self.rcsb = rcsb
        self.feature_agent = feature_agent or FeatureAgent(settings)

    def create_target(
        self,
        *,
        name: str,
        filename: str,
        content: bytes,
        chain: str | None,
        atom_name: str = "P",
        sequence_override: str | None = None,
        template_class: str,
        pdb_id: str | None = None,
        notes: str | None = None,
        method: str | None = None,
        resolution: float | None = None,
        release_date: str | None = None,
    ) -> BenchmarkTargetResponse:
        if template_class not in {"no-template", "sparse", "rich", "unknown"}:
            raise ValueError("template_class must be no-template, sparse, rich, or unknown.")
        safe_name = Path(filename).name
        if Path(safe_name).suffix.lower() not in {".pdb", ".ent"}:
            raise ValueError("Benchmark references must be PDB or ENT files.")
        limit = self.settings.evaluation_max_upload_mb * 1024 * 1024
        if not content or len(content) > limit or b"\x00" in content[:4096]:
            raise ValueError("Reference must be a non-empty bounded text PDB file.")
        try:
            text = content.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise ValueError("Reference PDB must be UTF-8 text.") from exc
        normalized_atom = atom_name.strip().replace("*", "'")
        if normalized_atom not in {"P", "C1'"}:
            raise ValueError("atom_name must be P or C1'.")
        parsed = parse_rna_backbone(text, chain=chain, atom_name=normalized_atom)
        target_sequence = re.sub(r"\s+", "", sequence_override or parsed.sequence).upper()
        if not target_sequence or not re.fullmatch(r"[ACGUN]+", target_sequence):
            raise ValueError("Benchmark sequence must contain only A, C, G, U, or N.")
        normalized_pdb_id = pdb_id.strip().upper() if pdb_id else None
        if normalized_pdb_id and not re.fullmatch(r"[A-Z0-9]{4}", normalized_pdb_id):
            raise ValueError("A PDB ID must contain exactly four letters or digits.")
        checksum = sha256(content).hexdigest()
        self.settings.benchmark_dir.mkdir(parents=True, exist_ok=True)
        path = self.settings.benchmark_dir / f"target-{checksum[:20]}-{parsed.chain}.pdb"
        path.write_bytes(content)
        item = crud.create_benchmark_target(
            name=name.strip(), pdb_id=normalized_pdb_id, chain=parsed.chain,
            atom_name=normalized_atom,
            sequence=target_sequence, template_class=template_class,
            reference_filename=safe_name[:255], reference_checksum=checksum,
            reference_path=str(path.resolve()), method=method, resolution=resolution,
            release_date=release_date, notes=notes.strip() if notes else None,
        )
        return self.target_response(item)

    async def import_rcsb(
        self, *, pdb_id: str, chain: str | None, name: str | None,
        template_class: str, notes: str | None,
    ) -> BenchmarkTargetResponse:
        normalized = pdb_id.strip().upper()
        metadata = await self.rcsb.get_entry_metadata(normalized)
        url = f"https://files.rcsb.org/download/{normalized}.pdb"
        try:
            async with httpx.AsyncClient(timeout=self.settings.http_timeout_seconds) as client:
                response = await client.get(url)
                response.raise_for_status()
        except httpx.HTTPError as exc:
            raise ExternalToolError(f"RCSB structure download failed for {normalized}.") from exc
        return self.create_target(
            name=name or metadata.title or normalized,
            filename=f"{normalized}.pdb", content=response.content, chain=chain,
            atom_name="P",
            template_class=template_class, pdb_id=normalized, notes=notes,
            method=metadata.method, resolution=metadata.resolution,
            release_date=metadata.release_date,
        )

    def list_targets(self) -> list[BenchmarkTargetResponse]:
        return [self.target_response(item) for item in crud.list_benchmark_targets()]

    def target(self, target_id: int) -> BenchmarkTargetResponse:
        item = crud.get_benchmark_target(target_id)
        if item is None:
            raise LookupError("Benchmark target not found.")
        return self.target_response(item)

    def reference(self, target_id: int) -> Path:
        item = crud.get_benchmark_target(target_id)
        if item is None:
            raise LookupError("Benchmark target not found.")
        path = Path(item.reference_path).resolve()
        root = self.settings.benchmark_dir.resolve()
        if root not in path.parents or not path.is_file():
            raise LookupError("Benchmark reference artifact is unavailable.")
        return path

    async def classify_templates(
        self, request: TemplateClassificationRequest
    ) -> list[BenchmarkTargetResponse]:
        try:
            cutoff = date.fromisoformat(request.cutoff)
        except ValueError as exc:
            raise ValueError("cutoff must be a valid YYYY-MM-DD date.") from exc
        targets = self.list_targets()
        selected_ids = set(request.target_ids)
        if selected_ids:
            missing = selected_ids - {item.id for item in targets}
            if missing:
                raise LookupError(f"Benchmark targets not found: {', '.join(map(str, sorted(missing)))}.")
            targets = [item for item in targets if item.id in selected_ids]
        results = []
        for target in targets:
            hits = await self.rcsb.search_by_sequence(
                target.sequence, identity_cutoff=request.identity_cutoff,
                limit=request.search_limit,
            )
            evidence = []
            for hit in hits:
                release = _parse_release_date(hit.release_date)
                pre_cutoff = release is not None and release <= cutoff
                is_self = bool(target.pdb_id and hit.pdb_id == target.pdb_id)
                evidence.append({
                    "pdb_id": hit.pdb_id, "entity_id": hit.entity_id,
                    "identity": hit.identity, "coverage": hit.coverage,
                    "aligned_length": hit.aligned_length,
                    "release_date": hit.release_date, "pre_cutoff": pre_cutoff,
                    "excluded_as_self": is_self, "url": hit.url,
                })
            eligible = [
                item for item in evidence
                if item["pre_cutoff"] and not item["excluded_as_self"]
            ]
            eligible.sort(
                key=lambda item: (item["identity"] or 0, item["coverage"] or 0),
                reverse=True,
            )
            best = eligible[0] if eligible else None
            template_class = _template_class(best)
            updated = crud.update_benchmark_template_assessment(
                target.id, template_class=template_class,
                template_cutoff=request.cutoff,
                template_assessed_at=datetime.now(timezone.utc),
                best_template_pdb_id=best["pdb_id"] if best else None,
                best_template_entity_id=best["entity_id"] if best else None,
                best_template_identity=best["identity"] if best else None,
                best_template_coverage=best["coverage"] if best else None,
                best_template_release_date=best["release_date"] if best else None,
                template_evidence_json=json.dumps(evidence),
            )
            results.append(self.target_response(updated))
        return results

    async def run(self, request: BenchmarkRunRequest) -> BenchmarkRunResponse:
        return await self._execute_run(
            request=request,
            targets=self._resolve_targets(request.target_ids),
            mode="standard",
            cutoff=None,
            excluded_targets=[],
            feature_snapshot=[],
            agent_trace=[{
                "agent": "supervisor_agent",
                "action": "standard_batch_requested",
                "detail": "Standard mode does not apply the template-sparsity gate.",
            }],
        )

    async def run_agentic(
        self, request: AgenticBenchmarkRunRequest
    ) -> BenchmarkRunResponse:
        # The supervisor first validates scope, then delegates in proposal order.
        try:
            date.fromisoformat(request.cutoff)
        except ValueError as exc:
            raise ValueError("cutoff must be a valid YYYY-MM-DD date.") from exc
        targets = self._resolve_targets(request.target_ids)
        trace: list[dict] = [{
            "agent": "supervisor_agent",
            "action": "workflow_started",
            "detail": f"Validated {len(targets)} target(s) and {len(request.model_names)} model(s).",
        }]
        if request.refresh_template_assessment:
            await self.classify_templates(TemplateClassificationRequest(
                target_ids=request.target_ids,
                cutoff=request.cutoff,
                identity_cutoff=request.identity_cutoff,
                search_limit=request.search_limit,
            ))
            targets = self._resolve_targets(request.target_ids)
            trace.append({
                "agent": "template_search_agent",
                "action": "assessment_refreshed",
                "detail": f"RCSB pre-cutoff search completed for {len(targets)} target(s).",
            })
            trace.append({
                "agent": "pdb_search_agent",
                "action": "sequence_similarity_search",
                "detail": (
                    "Used each supplied RNA sequence for the RCSB/PDB similarity search; "
                    "eligible hits were filtered by the historical cutoff before prediction."
                ),
            })

        accepted: list[BenchmarkTarget] = []
        excluded: list[dict] = []
        for target in targets:
            if not target.template_assessed_at or target.template_cutoff != request.cutoff:
                excluded.append({
                    "target_id": target.id, "target_name": target.name,
                    "template_class": target.template_class,
                    "reason": "No template assessment exists for the requested cutoff.",
                })
                continue
            if request.exclude_template_rich and target.template_class == "rich":
                excluded.append({
                    "target_id": target.id, "target_name": target.name,
                    "template_class": "rich",
                    "reason": "Excluded by the proposal's template-sparse/no-template scope.",
                })
                continue
            if target.template_class not in {"sparse", "no-template"}:
                excluded.append({
                    "target_id": target.id, "target_name": target.name,
                    "template_class": target.template_class,
                    "reason": "Target is not classified as sparse or no-template.",
                })
                continue
            accepted.append(target)
        trace.append({
            "agent": "template_search_agent",
            "action": "scope_gate_applied",
            "detail": f"Accepted {len(accepted)} target(s); excluded {len(excluded)}.",
        })
        if not accepted:
            raise ValueError(
                "No target passed the agentic scope gate. Assess targets using the same "
                "cutoff and select a sparse or no-template target."
            )

        adapters = [self.experiments.registry.get(name) for name in dict.fromkeys(request.model_names)]
        feature_snapshot = []
        ready_targets = []
        for target in accepted:
            snapshot = self.feature_agent.prepare_model_inputs(target.id, adapters)
            feature_snapshot.append(snapshot)
            missing = [
                model for model in snapshot["models"] if not model["ready"]
            ]
            if missing:
                excluded.append({
                    "target_id": target.id, "target_name": target.name,
                    "template_class": target.template_class,
                    "reason": "Missing model-required external features: " + ", ".join(
                        f"{item['model']} ({', '.join(item['missing_required_features'])})"
                        for item in missing
                    ),
                })
            else:
                ready_targets.append(target)
        trace.append({
            "agent": "feature_agent",
            "action": "external_inputs_discovered",
            "detail": (
                f"Prepared provenance snapshots for {len(feature_snapshot)} target(s); "
                "no MSA or secondary structure was generated by RNA-Agent."
            ),
        })
        if not ready_targets:
            raise ValueError("No accepted target has all model-required external inputs.")
        return await self._execute_run(
            request=request,
            targets=ready_targets,
            mode="agentic",
            cutoff=request.cutoff,
            excluded_targets=excluded,
            feature_snapshot=feature_snapshot,
            agent_trace=trace,
        )

    def _resolve_targets(self, target_ids: list[int]) -> list[BenchmarkTarget]:
        target_ids = list(dict.fromkeys(target_ids))
        targets = []
        for target_id in target_ids:
            target = crud.get_benchmark_target(target_id)
            if target is None:
                raise LookupError(f"Benchmark target {target_id} was not found.")
            targets.append(target)
        return targets

    async def _execute_run(
        self,
        *,
        request: BenchmarkRunRequest,
        targets: list[BenchmarkTarget],
        mode: str,
        cutoff: str | None,
        excluded_targets: list[dict],
        feature_snapshot: list[dict],
        agent_trace: list[dict],
    ) -> BenchmarkRunResponse:
        target_ids = [target.id for target in targets]
        model_names = list(dict.fromkeys(request.model_names))
        for model_name in model_names:
            adapter = self.experiments.registry.get(model_name)
            adapter.ensure_available()
        run = crud.create_benchmark_run(
            name=request.name.strip(), target_ids_json=json.dumps(target_ids),
            model_names_json=json.dumps(model_names), status="running",
            total_jobs=len(targets) * len(model_names),
            mode=mode, cutoff=cutoff,
            excluded_targets_json=json.dumps(excluded_targets),
            feature_snapshot_json=json.dumps(feature_snapshot),
            agent_trace_json=json.dumps(agent_trace),
        )
        completed = failed = 0
        predictions: list[tuple[BenchmarkTarget, str, object | None, str | None]] = []
        # Ground truth is intentionally not opened until every model prediction has ended.
        for target in targets:
            for model_name in model_names:
                experiment = None
                try:
                    experiment = await self.experiments.create_and_run(
                        ExperimentCreateRequest(
                            name=f"{run.name} · {target.name}", model_name=model_name,
                            sequence=target.sequence, parameters={}, max_retries=0,
                        )
                    )
                    if experiment.status != "completed":
                        raise RuntimeError(experiment.error_message or "Prediction failed.")
                    predictions.append((target, model_name, experiment, None))
                except Exception as exc:
                    predictions.append((target, model_name, experiment, f"{type(exc).__name__}: {exc}"))
        agent_trace.append({
            "agent": "experiment_agent",
            "action": "predictions_completed",
            "detail": f"All {len(predictions)} prediction attempt(s) ended before ground truth was opened.",
        })
        for target, model_name, experiment, prediction_error in predictions:
            if prediction_error or experiment is None:
                crud.create_benchmark_result(
                    benchmark_run_id=run.id, target_id=target.id,
                    model_name=model_name,
                    experiment_id=experiment.id if experiment else None,
                    evaluation_id=None, status="failed", error_message=prediction_error,
                    model_version=experiment.model_version if experiment else None,
                    runtime_seconds=_runtime_seconds(experiment), candidate_index=1,
                )
                failed += 1
                continue
            try:
                reference = self.reference(target.id).read_bytes()
                evaluation = self.evaluations.evaluate(
                    experiment.id, target.reference_filename, reference, target.chain,
                    target.atom_name,
                )
                crud.create_benchmark_result(
                    benchmark_run_id=run.id, target_id=target.id,
                    model_name=model_name, experiment_id=experiment.id,
                    evaluation_id=evaluation.id, status="completed", error_message=None,
                    model_version=experiment.model_version,
                    runtime_seconds=_runtime_seconds(experiment), candidate_index=1,
                )
                completed += 1
            except Exception as exc:
                crud.create_benchmark_result(
                    benchmark_run_id=run.id, target_id=target.id,
                    model_name=model_name, experiment_id=experiment.id,
                    evaluation_id=None, status="failed",
                    error_message=f"{type(exc).__name__}: {exc}",
                    model_version=experiment.model_version,
                    runtime_seconds=_runtime_seconds(experiment), candidate_index=1,
                )
                failed += 1
        agent_trace.extend([
            {"agent": "evaluation_agent", "action": "ground_truth_revealed_and_scored", "detail": f"Evaluated {completed} completed prediction(s)."},
            {"agent": "reporting_agent", "action": "reports_persisted", "detail": "Leaderboard rows, Markdown, CSV, provenance, failures, and trace are available."},
        ])
        crud.update_benchmark_run_trace(run.id, agent_trace)
        crud.finish_benchmark_run(run.id, completed_jobs=completed, failed_jobs=failed)
        return self.run_response(crud.get_benchmark_run(run.id))

    def list_runs(self) -> list[BenchmarkRunResponse]:
        return [self.run_response(item) for item in crud.list_benchmark_runs()]

    def get_run(self, run_id: int) -> BenchmarkRunResponse:
        item = crud.get_benchmark_run(run_id)
        if item is None:
            raise LookupError("Benchmark run not found.")
        return self.run_response(item)

    def report(self, run_id: int) -> str:
        run = self.get_run(run_id)
        rows = "\n".join(
            f"| {row.target_name} | {row.model_name} | {row.model_version or '—'} | {row.candidate_index} | {row.status} | "
            f"{_metric(row.rmsd)} | {_metric(row.tm_score)} | {_metric(row.p_lddt)} | {_metric(row.gdt_ts)} | {_metric(row.coverage)} | {_metric(row.runtime_seconds)} | {_metric(row.peak_memory_mb)} |"
            for row in run.results
        ) or "| — | — | — | — | no results | — | — | — | — | — | — | — |"
        excluded = "\n".join(
            f"- {item['target_name']} ({item.get('template_class', 'unknown')}): {item['reason']}"
            for item in run.excluded_targets
        ) or "- None"
        trace = "\n".join(
            f"{index}. **{item['agent']} — {item['action']}**: {item['detail']}"
            for index, item in enumerate(run.agent_trace, 1)
        ) or "No trace recorded."
        return f"""# RNA-Agent Benchmark Report

- Run: {run.id} — {run.name}
- Mode: {run.mode}
- Historical cutoff: {run.cutoff or 'not applied'}
- Status: {run.status}
- Jobs: {run.completed_jobs} completed, {run.failed_jobs} failed, {run.total_jobs} total

| Target | Model | Version | Candidate | Status | RMSD (Å) | TM-score | local-distance | GDT-TS | Coverage | Runtime (s) | Peak memory (MB) |
|---|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
{rows}

## Excluded targets

{excluded}

## Agent decision trace

{trace}

## Local reporting-agent interpretation

{run.llm_report or 'No optional LLM interpretation was generated. The metric table remains the authoritative result.'}

The feature provenance snapshot is retained in the run record. External information is discovered and registered; RNA-Agent does not fabricate MSA or secondary-structure evidence.

Scores are comparable only across consistent targets, references, chains, and metric settings.
"""

    def csv_report(self, run_id: int) -> str:
        run = self.get_run(run_id)
        output = io.StringIO()
        writer = csv.writer(output)
        writer.writerow(["run_id", "mode", "cutoff", "target_id", "target", "model", "model_version", "candidate_index", "status", "runtime_seconds", "peak_memory_mb", "rmsd_angstrom", "tm_score", "local_distance", "gdt_ts", "coverage", "experiment_id", "evaluation_id", "error"])
        for row in run.results:
            writer.writerow([run.id, run.mode, run.cutoff, row.target_id, row.target_name, row.model_name, row.model_version, row.candidate_index, row.status, row.runtime_seconds, row.peak_memory_mb, row.rmsd, row.tm_score, row.p_lddt, row.gdt_ts, row.coverage, row.experiment_id, row.evaluation_id, row.error_message])
        return output.getvalue()

    @staticmethod
    def target_response(item: BenchmarkTarget) -> BenchmarkTargetResponse:
        return BenchmarkTargetResponse(
            id=item.id, name=item.name, pdb_id=item.pdb_id, chain=item.chain,
            atom_name=item.atom_name,
            sequence=item.sequence, sequence_length=len(item.sequence),
            template_class=item.template_class,
            template_cutoff=getattr(item, "template_cutoff", None),
            template_assessed_at=getattr(item, "template_assessed_at", None),
            best_template_pdb_id=getattr(item, "best_template_pdb_id", None),
            best_template_entity_id=getattr(item, "best_template_entity_id", None),
            best_template_identity=getattr(item, "best_template_identity", None),
            best_template_coverage=getattr(item, "best_template_coverage", None),
            best_template_release_date=getattr(item, "best_template_release_date", None),
            template_evidence=json.loads(getattr(item, "template_evidence_json", None) or "[]"),
            reference_filename=item.reference_filename, method=item.method,
            resolution=item.resolution, release_date=item.release_date,
            notes=item.notes, reference_url=f"/benchmarks/targets/{item.id}/reference",
            created_at=item.created_at,
        )

    def run_response(self, item: BenchmarkRun | None) -> BenchmarkRunResponse:
        if item is None:
            raise LookupError("Benchmark run not found.")
        results = [self.result_response(result) for result in crud.list_benchmark_results(item.id)]
        return BenchmarkRunResponse(
            id=item.id, name=item.name, target_ids=json.loads(item.target_ids_json),
            model_names=json.loads(item.model_names_json), status=item.status,
            total_jobs=item.total_jobs, completed_jobs=item.completed_jobs,
            failed_jobs=item.failed_jobs, results=results,
            mode=getattr(item, "mode", "standard") or "standard",
            execution_backend=getattr(item, "execution_backend", "local") or "local",
            remote_stage=getattr(item, "remote_stage", None),
            remote_jobs=[
                RemoteExecutionService.response(job)
                for job in crud.list_remote_jobs(benchmark_run_id=item.id)
            ],
            cutoff=getattr(item, "cutoff", None),
            excluded_targets=json.loads(getattr(item, "excluded_targets_json", None) or "[]"),
            feature_snapshot=json.loads(getattr(item, "feature_snapshot_json", None) or "[]"),
            agent_trace=json.loads(getattr(item, "agent_trace_json", None) or "[]"),
            llm_report=getattr(item, "llm_report_text", None),
            report_url=f"/benchmarks/runs/{item.id}/report",
            csv_url=f"/benchmarks/runs/{item.id}/csv", created_at=item.created_at,
            completed_at=item.completed_at,
        )

    @staticmethod
    def result_response(item: BenchmarkResult) -> BenchmarkResultResponse:
        target = crud.get_benchmark_target(item.target_id)
        evaluation = crud.get_evaluation(item.evaluation_id) if item.evaluation_id else None
        experiment = crud.get_experiment(item.experiment_id) if item.experiment_id else None
        return BenchmarkResultResponse(
            id=item.id, target_id=item.target_id,
            target_name=target.name if target else f"Target {item.target_id}",
            model_name=item.model_name, experiment_id=item.experiment_id,
            evaluation_id=item.evaluation_id, status=item.status,
            error_message=item.error_message,
            rmsd=evaluation.rmsd if evaluation else None,
            p_lddt=evaluation.p_lddt if evaluation else None,
            gdt_ts=evaluation.gdt_ts if evaluation else None,
            tm_score=evaluation.tm_score if evaluation else None,
            coverage=evaluation.coverage if evaluation else None,
            model_version=getattr(item, "model_version", None),
            runtime_seconds=getattr(item, "runtime_seconds", None),
            peak_memory_mb=getattr(experiment, "peak_memory_mb", None),
            candidate_index=getattr(item, "candidate_index", 1) or 1,
        )


def _metric(value: float | None) -> str:
    return "—" if value is None else f"{value:.4f}"


def _parse_release_date(value: str | None) -> date | None:
    if not value:
        return None
    try:
        return date.fromisoformat(value[:10])
    except ValueError:
        return None


def _template_class(best: dict | None) -> str:
    if best is None:
        return "no-template"
    identity = best.get("identity") or 0.0
    coverage = best.get("coverage")
    # Missing alignment span is conservative: identity alone cannot establish richness.
    if identity >= 0.8 and coverage is not None and coverage >= 0.8:
        return "rich"
    return "sparse"


def _runtime_seconds(experiment) -> float | None:
    if experiment and getattr(experiment, "runtime_seconds", None) is not None:
        return experiment.runtime_seconds
    if not experiment or not experiment.started_at or not experiment.completed_at:
        return None
    started = experiment.started_at
    completed = experiment.completed_at
    if started.tzinfo and not completed.tzinfo:
        started = started.replace(tzinfo=None)
    elif completed.tzinfo and not started.tzinfo:
        completed = completed.replace(tzinfo=None)
    return max(0.0, (completed - started).total_seconds())
