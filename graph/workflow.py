"""Compiled LangGraph workflow and public execution facade."""

import logging
from uuid import uuid4

from langgraph.graph import END, START, StateGraph

from agents.literature_agent import LiteratureAgent
from agents.llm import GroqReasoner
from agents.pdb_agent import PDBAgent
from agents.experiment_agent import ExperimentAgent
from agents.evaluation_agent import EvaluationAgent
from benchmarks.service import BenchmarkService
from app.config import Settings, get_settings
from app.schemas import ChatResponse, Source, UserQuery
from database.crud import save_research_query
from graph.nodes import WorkflowNodes
from graph.routing import route_after_classification, route_after_literature
from graph.state import AgentState

logger = logging.getLogger(__name__)


class ResearchWorkflow:
    def __init__(
        self,
        settings: Settings | None = None,
        literature_agent: LiteratureAgent | None = None,
        reasoner: GroqReasoner | None = None,
        pdb_agent: PDBAgent | None = None,
        experiment_agent: ExperimentAgent | None = None,
        evaluation_agent: EvaluationAgent | None = None,
        benchmark_service: BenchmarkService | None = None,
    ):
        self.settings = settings or get_settings()
        reasoner = reasoner or GroqReasoner(self.settings)
        literature_agent = literature_agent or LiteratureAgent(
            self.settings, query_refiner=reasoner
        )
        nodes = WorkflowNodes(
            literature_agent,
            reasoner,
            pdb_agent,
            experiment_agent,
            evaluation_agent,
            benchmark_service,
        )
        builder = StateGraph(AgentState)
        builder.add_node("classify", nodes.classify)
        builder.add_node("literature", nodes.literature)
        builder.add_node("pdb", nodes.pdb)
        builder.add_node("experiment", nodes.experiment)
        builder.add_node("evaluation", nodes.evaluation)
        builder.add_node("benchmark", nodes.benchmark)
        builder.add_node("synthesis", nodes.synthesize)
        builder.add_edge(START, "classify")
        builder.add_conditional_edges(
            "classify",
            route_after_classification,
            {
                "literature": "literature",
                "pdb": "pdb",
                "experiment": "experiment",
                "evaluation": "evaluation",
                "benchmark": "benchmark",
                "synthesis": "synthesis",
            },
        )
        builder.add_conditional_edges(
            "literature",
            route_after_literature,
            {"pdb": "pdb", "synthesis": "synthesis"},
        )
        builder.add_edge("pdb", "synthesis")
        builder.add_edge("experiment", END)
        builder.add_edge("benchmark", END)
        builder.add_edge("evaluation", END)
        builder.add_edge("synthesis", END)
        self.graph = builder.compile()

    async def run(self, query: UserQuery) -> ChatResponse:
        session_id = query.session_id or str(uuid4())
        initial: AgentState = {
            "user_query": query.message,
            "session_id": session_id,
            "step_count": 0,
            "errors": [],
            "warnings": [],
            "debug": [],
            "papers": [],
            "rna_sequence": query.rna_sequence,
            "identity_cutoff": query.identity_cutoff,
            "pdb_limit": query.pdb_limit,
            "pdb_results": [],
            "template_availability": "unknown",
            "template_reasoning": "",
            "experiment_model": query.experiment_model,
            "experiment_name": query.experiment_name,
            "experiment_parameters": query.experiment_parameters,
            "experiment_max_retries": query.experiment_max_retries,
            "experiment_result": None,
            "pipeline_run": query.pipeline_run,
            "benchmark_target_ids": query.benchmark_target_ids,
            "benchmark_model_names": query.benchmark_model_names,
            "benchmark_cutoff": query.benchmark_cutoff,
            "benchmark_identity_cutoff": query.benchmark_identity_cutoff,
            "benchmark_search_limit": query.benchmark_search_limit,
            "benchmark_refresh_template_assessment": query.benchmark_refresh_template_assessment,
            "benchmark_exclude_template_rich": query.benchmark_exclude_template_rich,
            "benchmark_result": None,
            "evaluation_results": [],
            "evaluation_sources": [],
            "selected_agents": [],
            "tools_used": [],
        }
        result = await self.graph.ainvoke(
            initial, config={"recursion_limit": self.settings.max_agent_steps}
        )
        papers = result.get("papers", [])
        pdb_results = result.get("pdb_results", [])
        experiment_result = result.get("experiment_result")
        benchmark_result = result.get("benchmark_result")
        response = ChatResponse(
            session_id=session_id,
            answer=result["final_answer"],
            intent=result["intent"],
            agents_used=result.get("selected_agents", []),
            tools_used=result.get("tools_used", []),
            sources=[
                Source(
                    title=paper.title,
                    url=paper.url,
                    doi=paper.doi,
                    year=paper.year,
                    provider=paper.provider,
                )
                for paper in papers
            ]
            + [
                Source(
                    title=f"{match.pdb_id}: {match.title or 'RCSB structure'}",
                    url=match.url,
                    provider="rcsb_pdb",
                )
                for match in pdb_results
            ]
            + (
                [
                    Source(
                        title=f"Experiment {experiment_result.id}: {experiment_result.name}",
                        url=experiment_result.structure_url,
                        provider="local_experiment",
                    )
                ]
                if experiment_result and experiment_result.structure_url
                else []
            )
            + [
                Source(title=source, provider="evaluation_context")
                for source in result.get("evaluation_sources", [])
            ]
            + (
                [
                    Source(
                        title=f"Benchmark report #{benchmark_result.id}",
                        url=benchmark_result.report_url,
                        provider="benchmark_report",
                    )
                ]
                if benchmark_result
                else []
            ),
            warnings=result.get("warnings", []),
            debug=result.get("debug") if self.settings.debug_agent else None,
        )
        try:
            save_research_query(response, query.message)
        except Exception:
            logger.exception("session=%s failed_to_persist_research_query", session_id)
            response.warnings.append("The response could not be saved to local history.")
        return response
