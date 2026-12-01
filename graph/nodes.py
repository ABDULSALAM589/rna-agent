"""Nodes implementing the observable research loop."""

import logging

from agents.literature_agent import LiteratureAgent
from agents.llm import GroqReasoner
from agents.pdb_agent import PDBAgent
from agents.experiment_agent import ExperimentAgent
from agents.evaluation_agent import EvaluationAgent
from app.schemas import AgenticBenchmarkRunRequest
from benchmarks.service import BenchmarkService
from graph.routing import classify_intent, is_evaluation_query, is_literature_query
from graph.state import AgentState
from tools.pdb_models import PDBMatch
from tools.rcsb import RNASequenceError

logger = logging.getLogger(__name__)


class WorkflowNodes:
    def __init__(
        self,
        literature_agent: LiteratureAgent,
        reasoner: GroqReasoner,
        pdb_agent: PDBAgent | None = None,
        experiment_agent: ExperimentAgent | None = None,
        evaluation_agent: EvaluationAgent | None = None,
        benchmark_service: BenchmarkService | None = None,
    ):
        self.literature_agent = literature_agent
        self.reasoner = reasoner
        self.pdb_agent = pdb_agent
        self.experiment_agent = experiment_agent
        self.evaluation_agent = evaluation_agent
        self.benchmark_service = benchmark_service

    async def classify(self, state: AgentState) -> dict:
        if state.get("pipeline_run"):
            intent = "run_benchmark"
        elif state.get("experiment_model"):
            intent = "run_experiment"
        elif is_evaluation_query(state["user_query"]):
            intent = "evaluation_summary"
        elif state.get("rna_sequence") and is_literature_query(state["user_query"]):
            intent = "mixed_research_and_pdb"
        elif state.get("rna_sequence"):
            intent = "rna_template_assessment"
        else:
            intent = classify_intent(state["user_query"])
        logger.info("session=%s node=supervisor intent=%s", state["session_id"], intent)
        return {
            "intent": intent,
            "step_count": state.get("step_count", 0) + 1,
            "debug": state.get("debug", [])
            + [{"node": "supervisor", "decision": f"intent={intent}"}],
        }

    async def experiment(self, state: AgentState) -> dict:
        if self.experiment_agent is None:
            return {
                "final_answer": "The Experiment Agent is not initialized.",
                "selected_agents": ["experiment_agent"],
                "warnings": ["Local experiment execution is unavailable."],
                "step_count": state.get("step_count", 0) + 1,
            }
        sequence = state.get("rna_sequence")
        if not sequence:
            return {
                "final_answer": "An RNA sequence is required to run an experiment.",
                "selected_agents": ["experiment_agent"],
                "warnings": ["No experiment was created."],
                "step_count": state.get("step_count", 0) + 1,
            }
        try:
            result = await self.experiment_agent.run(
                name=state.get("experiment_name", "RNA prediction"),
                model_name=state["experiment_model"],
                sequence=sequence,
                parameters=state.get("experiment_parameters", {}),
                max_retries=state.get("experiment_max_retries"),
            )
            if result.status == "completed":
                answer = (
                    f"Experiment {result.id} completed with {result.model_name} "
                    f"v{result.model_version} in {result.attempt_count} attempt(s). "
                    "The structure artifact is ready for download."
                )
                warnings = []
            else:
                answer = (
                    f"Experiment {result.id} ended with status {result.status}. "
                    f"{result.error_message or 'Inspect its captured logs for details.'}"
                )
                warnings = ["The experiment did not produce a completed structure artifact."]
            return {
                "experiment_result": result,
                "final_answer": answer,
                "selected_agents": ["experiment_agent"],
                "tools_used": [f"local_{result.execution_mode}_runner"],
                "warnings": warnings,
                "step_count": state.get("step_count", 0) + 1,
                "debug": state.get("debug", [])
                + [{"node": "experiment_agent", "observation": f"experiment={result.id} status={result.status}"}],
            }
        except Exception as exc:
            logger.warning("node=experiment status=failed error_type=%s", type(exc).__name__)
            return {
                "final_answer": f"The experiment could not be created: {exc}",
                "selected_agents": ["experiment_agent"],
                "warnings": ["Experiment configuration or execution failed."],
                "step_count": state.get("step_count", 0) + 1,
            }

    async def benchmark(self, state: AgentState) -> dict:
        """Run the complete proposal workflow when explicitly requested from Chat."""
        if self.benchmark_service is None:
            return {
                "final_answer": "The benchmark service is not initialized.",
                "selected_agents": ["supervisor_agent"],
                "warnings": ["Agentic benchmark execution is unavailable."],
                "step_count": state.get("step_count", 0) + 1,
            }
        target_ids = state.get("benchmark_target_ids", [])
        model_names = state.get("benchmark_model_names", [])
        if not target_ids or not model_names:
            return {
                "final_answer": (
                    "Choose at least one registered benchmark target and one model before "
                    "starting the full pipeline from Chat."
                ),
                "selected_agents": ["supervisor_agent"],
                "warnings": ["No benchmark targets or models were supplied."],
                "step_count": state.get("step_count", 0) + 1,
            }
        try:
            run = await self.benchmark_service.run_agentic(
                AgenticBenchmarkRunRequest(
                    name="Chat pipeline run",
                    target_ids=target_ids,
                    model_names=model_names,
                    cutoff=state.get("benchmark_cutoff", "2022-05-27"),
                    identity_cutoff=state.get("benchmark_identity_cutoff", 0.3),
                    search_limit=state.get("benchmark_search_limit", 50),
                    refresh_template_assessment=state.get(
                        "benchmark_refresh_template_assessment", False
                    ),
                    exclude_template_rich=state.get("benchmark_exclude_template_rich", True),
                )
            )
            evidence = (
                f"run_id={run.id}; status={run.status}; mode={run.mode}; "
                f"targets={run.target_ids}; models={run.model_names}; "
                f"completed_jobs={run.completed_jobs}; failed_jobs={run.failed_jobs}; "
                f"excluded_targets={run.excluded_targets}; results="
                f"{[item.model_dump() for item in run.results]}"
            )
            answer = None
            synthesize = getattr(self.reasoner, "synthesize_benchmark_report", None)
            if callable(synthesize):
                try:
                    answer = await synthesize(evidence)
                except Exception as exc:
                    logger.warning(
                        "node=benchmark synthesis_status=failed error_type=%s",
                        type(exc).__name__,
                    )
            if not answer:
                answer = (
                    f"Agentic pipeline run #{run.id} finished with status **{run.status}**: "
                    f"{run.completed_jobs} completed and {run.failed_jobs} failed job(s). "
                    "Open the benchmark report for per-model TM-score, RMSD, runtime and resource metrics."
                )
            trace_agents = []
            for item in run.agent_trace:
                agent = item.get("agent")
                if agent and agent not in trace_agents:
                    trace_agents.append(agent)
            return {
                "final_answer": answer,
                "benchmark_result": run,
                "selected_agents": trace_agents or ["supervisor_agent"],
                "tools_used": ["rcsb_pdb", "feature_provenance", "model_runner", "structure_metrics"],
                "step_count": state.get("step_count", 0) + 1,
                "debug": state.get("debug", [])
                + [{"node": "benchmark_pipeline", "observation": f"run={run.id} status={run.status}"}],
            }
        except Exception as exc:
            logger.warning("node=benchmark status=failed error_type=%s", type(exc).__name__)
            return {
                "final_answer": f"The agentic pipeline could not start or complete: {exc}",
                "selected_agents": ["supervisor_agent"],
                "warnings": ["No partial result is treated as a completed evaluation."],
                "step_count": state.get("step_count", 0) + 1,
            }

    async def evaluation(self, state: AgentState) -> dict:
        if self.evaluation_agent is None:
            return {
                "final_answer": "The Evaluation Agent is not initialized.",
                "selected_agents": ["evaluation_agent"],
                "warnings": ["Evaluation results are unavailable."],
                "step_count": state.get("step_count", 0) + 1,
            }
        # Sequence/target facts are deterministic dataset lookups.  Resolve
        # these before Groq so a question such as "Target1 ki sequence" never
        # falls through to the literature/PubMed workflow and never depends on
        # an external API being available.
        sequence_answer = getattr(self.evaluation_agent, "sequence_answer", None)
        if callable(sequence_answer):
            direct_answer, sequence_rows, sequence_sources = sequence_answer(
                state["user_query"]
            )
            if direct_answer:
                return {
                    "final_answer": direct_answer,
                    "evaluation_results": sequence_rows,
                    "evaluation_sources": sequence_sources,
                    "selected_agents": ["evaluation_agent"],
                    "tools_used": ["local_target_sequence_registry"],
                    "step_count": state.get("step_count", 0) + 1,
                    "debug": state.get("debug", [])
                    + [{
                        "node": "evaluation_agent",
                        "observation": "deterministic target-sequence lookup",
                    }],
                }

        evidence_context = getattr(self.evaluation_agent, "evidence_context", None)
        if callable(evidence_context):
            evidence, rows, evidence_sources = evidence_context()
            answer = None
            synthesize = getattr(self.reasoner, "synthesize_evaluation", None)
            if evidence and callable(synthesize):
                try:
                    answer = await synthesize(state["user_query"], evidence)
                except Exception as exc:
                    logger.warning(
                        "node=evaluation synthesis_status=failed error_type=%s",
                        type(exc).__name__,
                    )
            if not answer:
                answer, fallback_rows = await self.evaluation_agent.compare()
                rows = rows or fallback_rows
            tools = ["local_evaluation_store"]
            if "RNA3DB cached evaluation bundle" in evidence_sources:
                tools.append("cached_rna3db_evaluations")
            return {
                "final_answer": answer,
                "evaluation_results": rows,
                "evaluation_sources": evidence_sources,
                "selected_agents": ["evaluation_agent"],
                "tools_used": tools,
                "step_count": state.get("step_count", 0) + 1,
                "debug": state.get("debug", [])
                + [{
                    "node": "evaluation_agent",
                    "observation": f"{len(rows)} grounded evaluation rows",
                }],
            }

        # Backwards-compatible path for lightweight/test agents that only expose compare().
        answer, rows = await self.evaluation_agent.compare()
        return {
            "final_answer": answer,
            "evaluation_results": rows,
            "selected_agents": ["evaluation_agent"],
            "tools_used": ["local_structure_metrics"],
            "step_count": state.get("step_count", 0) + 1,
            "debug": state.get("debug", [])
            + [{"node": "evaluation_agent", "observation": f"{len(rows)} leaderboard rows"}],
        }

    async def pdb(self, state: AgentState) -> dict:
        sequence = state.get("rna_sequence")
        if not sequence:
            return {
                "pdb_results": [],
                "selected_agents": state.get("selected_agents", []) + ["pdb_agent"],
                "warnings": state.get("warnings", [])
                + ["An RNA sequence is required for a PDB similarity search."],
                "template_availability": "unknown",
                "template_reasoning": "No RNA sequence was supplied.",
            }
        if self.pdb_agent is None:
            return {
                "pdb_results": [],
                "selected_agents": state.get("selected_agents", []) + ["pdb_agent"],
                "warnings": state.get("warnings", [])
                + ["The PDB agent is not initialized."],
                "template_availability": "unknown",
                "template_reasoning": "The PDB tool was unavailable.",
            }
        try:
            result = await self.pdb_agent.search(
                sequence,
                identity_cutoff=state.get("identity_cutoff"),
                limit=state.get("pdb_limit"),
            )
            matches = [
                PDBMatch(**item.model_dump(exclude={"url"}))
                for item in result.matches
            ]
            warnings = result.warnings
        except RNASequenceError as exc:
            matches = []
            warnings = [str(exc)]
            result = None
        except Exception as exc:
            logger.warning("node=pdb search_status=failed error_type=%s", type(exc).__name__)
            matches = []
            warnings = ["RCSB PDB search was unavailable. Please try again later."]
            result = None
        availability = result.template_availability if result else "unknown"
        reasoning = result.reasoning_summary if result else "No valid RCSB result was available."
        previous_agents = state.get("selected_agents", [])
        return {
            "pdb_results": matches,
            "selected_agents": previous_agents + ["pdb_agent"],
            "tools_used": state.get("tools_used", []) + ["rcsb_pdb"],
            "warnings": state.get("warnings", []) + warnings,
            "template_availability": availability,
            "template_reasoning": reasoning,
            "step_count": state.get("step_count", 0) + 1,
            "debug": state.get("debug", [])
            + [
                {
                    "node": "pdb_agent",
                    "action": "rna_sequence_search",
                    "observation": f"{len(matches)} polymer entities; availability={availability}",
                }
            ],
        }

    async def literature(self, state: AgentState) -> dict:
        papers, warnings, tools = await self.literature_agent.research(state["user_query"])
        return {
            "selected_agents": ["literature_agent"],
            "tools_used": tools,
            "papers": papers,
            "warnings": warnings,
            "step_count": state.get("step_count", 0) + 1,
            "debug": state.get("debug", [])
            + [
                {
                    "node": "literature_agent",
                    "action": "search_literature",
                    "observation": f"{len(papers)} unique papers retained",
                }
            ],
        }

    async def synthesize(self, state: AgentState) -> dict:
        papers = state.get("papers", [])
        pdb_results = state.get("pdb_results", [])
        warnings = list(state.get("warnings", []))
        try:
            intent = state.get("intent")
            if intent == "mixed_research_and_pdb":
                answer = await self.reasoner.synthesize_mixed(
                    state["user_query"],
                    papers,
                    pdb_results,
                    state.get("template_availability", "unknown"),
                    state.get("template_reasoning", "No assessment available."),
                )
            elif intent in {"pdb_search", "rna_template_assessment"}:
                answer = await self.reasoner.synthesize_pdb(
                    state["user_query"],
                    pdb_results,
                    state.get("template_availability", "unknown"),
                    state.get("template_reasoning", "No assessment available."),
                )
            else:
                answer = await self.reasoner.synthesize(state["user_query"], papers)
        except Exception as exc:
            logger.warning("node=synthesis llm_status=failed error_type=%s", type(exc).__name__)
            answer = None
            warnings.append(
                "Groq synthesis was unavailable; returning a direct evidence summary."
            )
        if answer is None:
            if state.get("intent") in {
                "pdb_search",
                "rna_template_assessment",
                "mixed_research_and_pdb",
            }:
                answer = _pdb_fallback(
                    pdb_results,
                    state.get("template_availability", "unknown"),
                    state.get("template_reasoning", "No assessment available."),
                )
            elif papers:
                answer = _metadata_fallback(state["user_query"], papers)
                if not self.reasoner.settings.llm_configured:
                    warnings.append(
                        "Groq is not configured; this is a metadata/abstract summary, not LLM synthesis."
                    )
            else:
                answer = (
                    "No supporting literature or structure evidence was collected for this request. "
                    "Try a more specific RNA 3D structure question."
                )
        return {
            "final_answer": answer,
            "warnings": warnings,
            "step_count": state.get("step_count", 0) + 1,
            "debug": state.get("debug", [])
            + [{"node": "synthesis", "observation": f"used {len(papers)} papers and {len(pdb_results)} PDB matches"}],
        }


def _metadata_fallback(query: str, papers: list) -> str:
    lines = [
        f'I found {len(papers)} unique papers for “{query}”.',
        "",
        "Top results (titles and abstracts have not been independently verified beyond the source APIs):",
    ]
    for index, paper in enumerate(papers[:10], start=1):
        detail = f"{paper.title} ({paper.year or 'year unknown'})"
        if paper.abstract:
            snippet = " ".join(paper.abstract.split())[:280].rstrip()
            detail += f" — {snippet}{'…' if len(paper.abstract) > 280 else ''}"
        lines.append(f"{index}. {detail}")
    return "\n".join(lines)


def _pdb_fallback(matches: list, availability: str, reasoning: str) -> str:
    lines = [f"Template availability: **{availability}**", "", reasoning]
    if matches:
        lines.extend(["", "Top RCSB matches:"])
        for match in matches[:10]:
            identity = f"{match.identity:.1%}" if match.identity is not None else "unknown"
            lines.append(
                f"- {match.pdb_id}, entity {match.entity_id}: identity {identity}; "
                f"{match.method or 'method unavailable'}; {match.organism or 'organism unavailable'}"
            )
    return "\n".join(lines)
