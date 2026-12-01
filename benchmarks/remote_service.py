"""Leakage-safe two-stage remote benchmark coordinator."""

from __future__ import annotations

from datetime import date
from hashlib import sha256
import json
from pathlib import Path

from agents.feature_agent import FeatureAgent
from agents.llm import GroqReasoner
from agents.reporting_agent import ReportingAgent
from app.schemas import ExperimentCreateRequest, RemoteAgenticBenchmarkRunRequest
from benchmarks.service import BenchmarkService
from database import crud
from experiments.remote.service import RemoteExecutionService
from experiments.service import ExperimentService


class RemoteBenchmarkService:
    def __init__(
        self, benchmarks: BenchmarkService, experiments: ExperimentService,
        remote: RemoteExecutionService, features: FeatureAgent, reasoner=None,
    ):
        self.benchmarks = benchmarks
        self.experiments = experiments
        self.remote = remote
        self.features = features
        self.reasoner = reasoner or GroqReasoner(benchmarks.settings)

    async def submit(self, request: RemoteAgenticBenchmarkRunRequest):
        date.fromisoformat(request.cutoff)
        capability = next(
            (item for item in self.remote.capabilities() if item.name == request.execution_backend),
            None,
        )
        if capability is None or not capability.available:
            raise RuntimeError(
                capability.message if capability else "Unknown remote execution backend."
            )
        for model_name in dict.fromkeys(request.model_names):
            runtime = self.benchmarks.settings.remote_model_runtime(model_name)
            if model_name != "mock-rna-helix" and (
                not runtime["sources"] or not runtime["command"]
            ):
                raise ValueError(
                    f"Remote model {model_name!r} needs KAGGLE_MODEL_SOURCES and "
                    "KAGGLE_MODEL_COMMANDS for its fixed private runtime before submission."
                )
        if request.refresh_template_assessment:
            from app.schemas import TemplateClassificationRequest
            await self.benchmarks.classify_templates(TemplateClassificationRequest(
                target_ids=request.target_ids, cutoff=request.cutoff,
                identity_cutoff=request.identity_cutoff, search_limit=request.search_limit,
            ))
        targets = self.benchmarks._resolve_targets(request.target_ids)
        accepted, excluded = [], []
        for target in targets:
            if not target.template_assessed_at or target.template_cutoff != request.cutoff:
                reason = "No template assessment exists for the requested cutoff."
            elif request.demo_mode and len(target.sequence) > self.benchmarks.settings.demo_max_sequence_length:
                reason = (
                    "Fast demo mode only allows sequences up to "
                    f"{self.benchmarks.settings.demo_max_sequence_length} nt."
                )
            elif target.template_class == "rich" and request.exclude_template_rich:
                reason = "Excluded by the template-sparse/no-template scope."
            elif target.template_class not in {"sparse", "no-template"}:
                reason = "Target is not classified as sparse or no-template."
            else:
                accepted.append(target)
                continue
            excluded.append({
                "target_id": target.id, "target_name": target.name,
                "template_class": target.template_class, "reason": reason,
            })
        if not accepted:
            raise ValueError("No target passed the leakage-safe template-sparsity gate.")

        adapters = [self.experiments.registry.get(name) for name in dict.fromkeys(request.model_names)]
        snapshots, ready = [], []
        for target in accepted:
            snapshot = self.features.prepare_model_inputs(target.id, adapters)
            snapshots.append(snapshot)
            missing = [model for model in snapshot["models"] if not model["ready"]]
            if missing:
                excluded.append({
                    "target_id": target.id, "target_name": target.name,
                    "template_class": target.template_class,
                    "reason": "Missing required external features: " + ", ".join(
                        f"{row['model']} ({', '.join(row['missing_required_features'])})"
                        for row in missing
                    ),
                })
            else:
                ready.append(target)
        if not ready:
            raise ValueError("No accepted target has all model-required external inputs.")

        models = list(dict.fromkeys(request.model_names))
        trace = [
            {"agent": "supervisor_agent", "action": "remote_workflow_submitted", "detail": f"Backend: {request.execution_backend}; accelerator: {request.accelerator}."},
            {"agent": "template_search_agent", "action": "scope_gate_applied", "detail": f"Accepted {len(ready)} target(s); excluded {len(excluded)}."},
            {"agent": "feature_agent", "action": "provenance_snapshotted", "detail": "External inputs were located and packaged; none were fabricated."},
            {"agent": "experiment_agent", "action": "fixed_runtimes_selected", "detail": "Each selected model uses its configured private runtime dataset and reviewed entrypoint; sequence-specific code generation is disabled."},
        ]
        if request.demo_mode:
            trace.append({
                "agent": "supervisor_agent", "action": "fast_demo_profile_enabled",
                "detail": (
                    f"Only targets <= {self.benchmarks.settings.demo_max_sequence_length} nt were eligible; "
                    "fixed remote runtimes are used and no model code is generated per sequence."
                ),
            })
        run = crud.create_benchmark_run(
            name=request.name.strip(), target_ids_json=json.dumps([item.id for item in ready]),
            model_names_json=json.dumps(models), status="remote_predictions",
            total_jobs=len(ready) * len(models), mode="agentic-remote",
            execution_backend=request.execution_backend, remote_stage="predictions",
            cutoff=request.cutoff, excluded_targets_json=json.dumps(excluded),
            feature_snapshot_json=json.dumps(snapshots), agent_trace_json=json.dumps(trace),
        )
        cached_count = 0
        for target in ready:
            feature_paths = [Path(item.stored_path) for item in crud.list_feature_artifacts(target.id)]
            for model_name in models:
                cached = (
                    crud.find_completed_benchmark_result(target.id, model_name)
                    if request.demo_mode and request.reuse_completed_results
                    else None
                )
                if cached is not None:
                    crud.create_benchmark_result(
                        benchmark_run_id=run.id, target_id=target.id,
                        model_name=model_name, experiment_id=cached.experiment_id,
                        evaluation_id=cached.evaluation_id, status="completed",
                        error_message=None, model_version=cached.model_version,
                        runtime_seconds=cached.runtime_seconds, candidate_index=1,
                    )
                    cached_count += 1
                    trace.append({
                        "agent": "experiment_agent", "action": "cached_prediction_reused",
                        "detail": f"Reused completed prediction/evaluation for target {target.id} with {model_name}.",
                    })
                    continue
                adapter = self.experiments.registry.get(model_name)
                experiment = self.experiments.create_remote_record(ExperimentCreateRequest(
                    name=f"{run.name} · {target.name}", model_name=model_name,
                    sequence=target.sequence, parameters={}, max_retries=0,
                ), request.execution_backend)
                result = crud.create_benchmark_result(
                    benchmark_run_id=run.id, target_id=target.id, model_name=model_name,
                    experiment_id=experiment.id, evaluation_id=None, status="remote_prediction",
                    error_message=None, model_version=experiment.model_version,
                    runtime_seconds=None, candidate_index=1,
                )
                await self.remote.submit_prediction(
                    backend_name=request.execution_backend, accelerator=request.accelerator,
                    experiment_id=experiment.id, benchmark_run_id=run.id,
                    benchmark_result_id=result.id, target_id=target.id,
                    model_name=model_name, model_version=adapter.version,
                    sequence=target.sequence,
                    parameters=json.loads(experiment.parameters_json),
                    feature_paths=feature_paths,
                )
        if cached_count:
            trace.append({
                "agent": "evaluation_agent", "action": "cached_metrics_reused",
                "detail": f"Reused {cached_count} checksum-validated completed evaluation(s); no Kaggle job was submitted for them.",
            })
            crud.update_benchmark_run_trace(run.id, trace)
        return self.benchmarks.run_response(crud.get_benchmark_run(run.id))

    async def sync(self, run_id: int):
        run = crud.get_benchmark_run(run_id)
        if run is None:
            raise LookupError("Benchmark run not found.")
        if getattr(run, "execution_backend", "local") == "local":
            raise ValueError("This is not a remote benchmark run.")
        if run.status in {"completed", "completed_with_failures"}:
            return self.benchmarks.run_response(run)

        prediction_jobs = [item for item in crud.list_remote_jobs(benchmark_run_id=run.id) if item.stage == "prediction"]
        for job in prediction_jobs:
            response = await self.remote.sync(job.id)
            result = crud.get_benchmark_result(job.benchmark_result_id or -1)
            experiment = crud.get_experiment(job.experiment_id or -1)
            if result is None or experiment is None:
                continue
            if response.status == "completed" and experiment.status != "completed":
                source = self.remote.output_artifact(job.id, "predicted_structure.pdb")
                completed = self.experiments.finish_remote_prediction(
                    experiment.id, source, response.result_manifest
                )
                crud.update_benchmark_result(
                    result.id, status="prediction_completed",
                    runtime_seconds=completed.runtime_seconds,
                )
            elif response.status == "failed" and result.status != "failed":
                self.experiments.fail_remote_prediction(
                    experiment.id, response.error_message or "Remote prediction failed."
                )
                crud.update_benchmark_result(
                    result.id, status="failed", error_message=response.error_message,
                )
        prediction_jobs = [crud.get_remote_job(item.id) for item in prediction_jobs]
        if any(item and item.status not in {"completed", "failed", "cancelled"} for item in prediction_jobs):
            return self.benchmarks.run_response(crud.get_benchmark_run(run.id))

        if run.remote_stage == "predictions":
            trace = json.loads(run.agent_trace_json or "[]")
            trace.append({
                "agent": "experiment_agent", "action": "all_remote_predictions_ended",
                "detail": "Ground-truth references remained outside every prediction bundle.",
            })
            for result in crud.list_benchmark_results(run.id):
                if result.status != "prediction_completed" or result.experiment_id is None:
                    continue
                target = crud.get_benchmark_target(result.target_id)
                prediction_job = next(item for item in prediction_jobs if item and item.benchmark_result_id == result.id)
                if target is None or prediction_job is None:
                    continue
                await self.remote.submit_evaluation(
                    backend_name=run.execution_backend,
                    accelerator=prediction_job.accelerator,
                    experiment_id=result.experiment_id, benchmark_run_id=run.id,
                    benchmark_result_id=result.id, target_id=result.target_id,
                    parent_job_id=prediction_job.id,
                    predicted_path=self.experiments.artifact(result.experiment_id),
                    reference_path=self.benchmarks.reference(result.target_id),
                    reference_filename=target.reference_filename,
                    reference_chain=target.chain, atom_name=target.atom_name,
                )
                crud.update_benchmark_result(result.id, status="remote_evaluation")
            run = crud.update_benchmark_run(
                run.id, status="remote_evaluation", remote_stage="evaluation",
                agent_trace_json=json.dumps(trace),
            )

        evaluation_jobs = [item for item in crud.list_remote_jobs(benchmark_run_id=run.id) if item.stage == "evaluation"]
        for job in evaluation_jobs:
            response = await self.remote.sync(job.id)
            result = crud.get_benchmark_result(job.benchmark_result_id or -1)
            if result is None or result.evaluation_id is not None:
                continue
            if response.status == "completed":
                evaluation_id = self._import_evaluation(job)
                crud.update_benchmark_result(
                    result.id, evaluation_id=evaluation_id, status="completed", error_message=None,
                )
            elif response.status == "failed":
                crud.update_benchmark_result(
                    result.id, status="failed", error_message=response.error_message,
                )
        evaluation_jobs = [crud.get_remote_job(item.id) for item in evaluation_jobs]
        if any(item and item.status not in {"completed", "failed", "cancelled"} for item in evaluation_jobs):
            return self.benchmarks.run_response(crud.get_benchmark_run(run.id))

        results = crud.list_benchmark_results(run.id)
        completed = sum(item.status == "completed" for item in results)
        failed = len(results) - completed
        trace = json.loads(crud.get_benchmark_run(run.id).agent_trace_json or "[]")
        trace.extend([
            {"agent": "evaluation_agent", "action": "remote_ground_truth_scored", "detail": f"Imported and checksum-validated {completed} remote evaluation(s)."},
            {"agent": "reporting_agent", "action": "local_reports_ready", "detail": "Local database, report, CSV, metrics, logs, and provenance are synchronized."},
        ])
        crud.update_benchmark_run_trace(run.id, trace)
        crud.finish_benchmark_run(run.id, completed_jobs=completed, failed_jobs=failed)
        crud.update_benchmark_run(run.id, remote_stage="complete")
        response = self.benchmarks.run_response(crud.get_benchmark_run(run.id))
        evidence = json.dumps({
            "run": response.name, "mode": response.mode, "cutoff": response.cutoff,
            "completed_jobs": response.completed_jobs, "failed_jobs": response.failed_jobs,
            "excluded_targets": response.excluded_targets,
            "results": [item.model_dump() for item in response.results],
        }, default=str, sort_keys=True)
        try:
            interpretation = await self.reasoner.synthesize_benchmark_report(evidence)
        except Exception as exc:
            interpretation = None
            trace.append({
                "agent": "reporting_agent", "action": "llm_interpretation_unavailable",
                "detail": f"Deterministic reports remain available ({type(exc).__name__}).",
            })
            crud.update_benchmark_run_trace(run.id, trace)
        if not interpretation:
            interpretation = ReportingAgent.summary(response) + (
                " Optional Groq interpretation was unavailable; use the persisted metrics "
                "and limitations as the authoritative record."
            )
        crud.update_benchmark_run(run.id, llm_report_text=interpretation)
        return self.benchmarks.run_response(crud.get_benchmark_run(run.id))

    def _import_evaluation(self, job) -> int:
        metrics = json.loads(self.remote.output_artifact(job.id, "metrics.json").read_text())
        target = crud.get_benchmark_target(job.target_id or -1)
        experiment = crud.get_experiment(job.experiment_id or -1)
        if target is None or experiment is None:
            raise LookupError("Remote evaluation target or experiment is missing.")
        reference_path = self.benchmarks.reference(target.id)
        checksum = sha256(reference_path.read_bytes()).hexdigest()
        if checksum != metrics["reference_checksum"]:
            raise RuntimeError("Remote evaluation reference checksum mismatch.")
        item = crud.create_evaluation(
            experiment_id=experiment.id, model_name=experiment.model_name,
            reference_filename=target.reference_filename,
            reference_checksum=checksum, reference_path=str(reference_path),
            atom_name=metrics["atom_name"], predicted_chain=metrics["predicted_chain"],
            reference_chain=metrics["reference_chain"],
            matched_atoms=metrics["matched_atoms"], predicted_atoms=metrics["predicted_atoms"],
            reference_atoms=metrics["reference_atoms"], coverage=metrics["coverage"],
            sequence_identity=metrics["sequence_identity"], rmsd=metrics["rmsd"],
            p_lddt=metrics["p_lddt"], gdt_ts=metrics["gdt_ts"],
            tm_score=metrics["tm_score"],
            notes_json=json.dumps([
                "Metrics were computed in a separate remote evaluation job after all prediction jobs ended.",
                "Downloaded artifacts and their request/reference checksums were validated locally.",
            ]),
        )
        return item.id
