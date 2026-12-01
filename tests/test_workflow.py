from app.config import Settings
from app.schemas import ExperimentResponse, UserQuery
from graph.workflow import ResearchWorkflow
from tools.models import PaperResult
from app.schemas import PDBMatchResponse, PDBSearchResponse
from datetime import datetime, timezone
from types import SimpleNamespace


class FakeLiteratureAgent:
    async def research(self, query):
        return (
            [PaperResult(external_id="1", provider="pubmed", title="DRfold paper", year=2023)],
            [],
            ["pubmed"],
        )


class FakeReasoner:
    def __init__(self, settings):
        self.settings = settings

    async def synthesize(self, query, papers):
        return None

    async def synthesize_pdb(self, query, matches, availability, summary):
        return f"PDB evidence indicates {availability} template availability [1ABC]."

    async def synthesize_mixed(self, query, papers, matches, availability, summary):
        return "Literature and PDB evidence support further testing [Paper 1] [1ABC]."


class FakePDBAgent:
    async def search(self, sequence, identity_cutoff=None, limit=None):
        return PDBSearchResponse(
            query_sequence_length=len(sequence),
            identity_cutoff=identity_cutoff or 0.3,
            matches=[
                PDBMatchResponse(
                    pdb_id="1ABC",
                    entity_id="1",
                    identity=0.8,
                    title="RNA structure",
                    url="https://www.rcsb.org/structure/1ABC",
                )
            ],
            template_availability="medium",
            reasoning_summary="One 80% identity match; heuristic only.",
        )


class FakeExperimentAgent:
    async def run(self, **kwargs):
        now = datetime.now(timezone.utc)
        return ExperimentResponse(
            id=12,
            name=kwargs["name"],
            model_name=kwargs["model_name"],
            model_version="1.0",
            execution_mode="subprocess",
            sequence=kwargs["sequence"],
            sequence_length=len(kwargs["sequence"]),
            parameters=kwargs["parameters"],
            status="completed",
            attempt_count=1,
            max_retries=2,
            exit_code=0,
            structure_url="/experiments/12/structure",
            created_at=now,
            updated_at=now,
            started_at=now,
            completed_at=now,
        )


class FakeEvaluationAgent:
    async def compare(self):
        return "mock-rna-helix has mean RMSD 1.2 Å.", [{"model_name": "mock-rna-helix"}]


class FakeBenchmarkService:
    async def run_agentic(self, request):
        return SimpleNamespace(
            id=7,
            status="completed",
            mode="agentic",
            target_ids=request.target_ids,
            model_names=request.model_names,
            completed_jobs=2,
            failed_jobs=0,
            excluded_targets=[],
            results=[],
            agent_trace=[
                {"agent": "supervisor_agent"},
                {"agent": "template_search_agent"},
                {"agent": "experiment_agent"},
                {"agent": "evaluation_agent"},
                {"agent": "reporting_agent"},
            ],
            report_url="/benchmarks/runs/7/report",
        )


async def test_research_workflow_without_llm(monkeypatch, tmp_path):
    settings = Settings(
        database_url=f"sqlite:///{tmp_path / 'test.db'}",
        groq_api_key=None,
        groq_model=None,
    )
    workflow = ResearchWorkflow(settings, literature_agent=FakeLiteratureAgent())
    monkeypatch.setattr("graph.workflow.save_research_query", lambda response, query: None)
    response = await workflow.run(UserQuery(message="Find papers about DRfold"))
    assert response.intent == "literature_search"
    assert response.tools_used == ["pubmed"]
    assert "DRfold paper" in response.answer


async def test_sequence_routes_to_pdb(monkeypatch, tmp_path):
    settings = Settings(database_url=f"sqlite:///{tmp_path / 'test.db'}")
    workflow = ResearchWorkflow(
        settings,
        reasoner=FakeReasoner(settings),
        pdb_agent=FakePDBAgent(),
    )
    monkeypatch.setattr("graph.workflow.save_research_query", lambda response, query: None)
    response = await workflow.run(
        UserQuery(
            message="Assess template availability",
            rna_sequence="ACGUACGUACGU",
        )
    )
    assert response.intent == "rna_template_assessment"
    assert response.agents_used == ["pdb_agent"]
    assert response.sources[0].provider == "rcsb_pdb"


async def test_method_plus_sequence_runs_mixed_workflow(monkeypatch, tmp_path):
    settings = Settings(database_url=f"sqlite:///{tmp_path / 'test.db'}")
    workflow = ResearchWorkflow(
        settings,
        literature_agent=FakeLiteratureAgent(),
        reasoner=FakeReasoner(settings),
        pdb_agent=FakePDBAgent(),
    )
    monkeypatch.setattr("graph.workflow.save_research_query", lambda response, query: None)
    response = await workflow.run(
        UserQuery(
            message="Investigate whether DRfold is suitable for this sequence",
            rna_sequence="ACGUACGUACGU",
        )
    )
    assert response.intent == "mixed_research_and_pdb"
    assert response.agents_used == ["literature_agent", "pdb_agent"]
    assert {source.provider for source in response.sources} == {"pubmed", "rcsb_pdb"}


async def test_explicit_model_routes_to_experiment_agent(monkeypatch, tmp_path):
    settings = Settings(database_url=f"sqlite:///{tmp_path / 'test.db'}")
    workflow = ResearchWorkflow(
        settings,
        experiment_agent=FakeExperimentAgent(),
    )
    monkeypatch.setattr("graph.workflow.save_research_query", lambda response, query: None)
    response = await workflow.run(
        UserQuery(
            message="Run the local smoke-test predictor",
            rna_sequence="ACGUACGUACGU",
            experiment_model="mock-rna-helix",
        )
    )
    assert response.intent == "run_experiment"
    assert response.agents_used == ["experiment_agent"]
    assert response.tools_used == ["local_subprocess_runner"]
    assert response.sources[0].provider == "local_experiment"


async def test_evaluation_question_routes_to_evaluation_agent(monkeypatch, tmp_path):
    settings = Settings(database_url=f"sqlite:///{tmp_path / 'test.db'}")
    workflow = ResearchWorkflow(settings, evaluation_agent=FakeEvaluationAgent())
    monkeypatch.setattr("graph.workflow.save_research_query", lambda response, query: None)
    response = await workflow.run(UserQuery(message="Show the experiment leaderboard"))
    assert response.intent == "evaluation_summary"
    assert response.agents_used == ["evaluation_agent"]
    assert response.tools_used == ["local_structure_metrics"]


async def test_target_sequence_question_routes_to_evaluation_agent(monkeypatch, tmp_path):
    settings = Settings(database_url=f"sqlite:///{tmp_path / 'test.db'}")

    class SequenceEvaluationAgent:
        def sequence_answer(self, query):
            return "Target 1 sequence: AAGUACCC", [{"target_id": "9CFN_B"}], ["demo cache"]

        async def compare(self):
            return "No evaluations.", []

    workflow = ResearchWorkflow(settings, evaluation_agent=SequenceEvaluationAgent())
    monkeypatch.setattr("graph.workflow.save_research_query", lambda response, query: None)
    response = await workflow.run(UserQuery(message="Target1 ki RNA sequence batao"))
    assert response.intent == "evaluation_summary"
    assert response.agents_used == ["evaluation_agent"]
    assert "AAGUACCC" in response.answer


async def test_chat_can_start_the_full_agentic_pipeline(monkeypatch, tmp_path):
    settings = Settings(
        database_url=f"sqlite:///{tmp_path / 'test.db'}",
        groq_api_key=None,
        groq_model=None,
    )
    workflow = ResearchWorkflow(
        settings,
        reasoner=FakeReasoner(settings),
        benchmark_service=FakeBenchmarkService(),
    )
    monkeypatch.setattr("graph.workflow.save_research_query", lambda response, query: None)
    response = await workflow.run(
        UserQuery(
            message="Run the complete benchmark pipeline",
            pipeline_run=True,
            benchmark_target_ids=[1],
            benchmark_model_names=["mock-rna-helix"],
        )
    )
    assert response.intent == "run_benchmark"
    assert response.agents_used[-1] == "reporting_agent"
    assert response.sources[-1].provider == "benchmark_report"
