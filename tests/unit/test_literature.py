import pytest
from types import SimpleNamespace

from agents.literature_agent import (
    LiteratureAgent,
    deduplicate_papers,
    find_named_methods,
    prepare_literature_queries,
    prepare_literature_query,
)
from agents.llm import GroqReasoner
from app.config import Settings
from agents.llm import parse_refined_literature_queries, parse_refined_literature_query
from tools.models import PaperResult


def paper(provider: str, external_id: str, title: str, doi: str | None = None):
    return PaperResult(
        provider=provider, external_id=external_id, title=title, doi=doi
    )


def test_deduplicates_by_doi_across_providers():
    result = deduplicate_papers(
        [paper("pubmed", "1", "A paper", "10.1/x"), paper("other", "2", "Other title", "10.1/X")]
    )
    assert len(result) == 1


def test_deduplicates_normalized_title_without_doi():
    result = deduplicate_papers(
        [paper("pubmed", "1", "RNA   Structure"), paper("other", "2", "rna structure")]
    )
    assert len(result) == 1


def test_prepares_conversational_literature_query():
    query = "Tell me about whats going on for RNA 3D structure prediction as of 2026?"
    assert prepare_literature_query(query) == "RNA 3D structure prediction"


def test_prepares_named_method_query_for_mixed_workflow():
    query = "Investigate whether DRfold is suitable for this sequence"
    assert prepare_literature_query(query) == "DRfold RNA structure prediction"


def test_prepares_drfold2_model_verification_query():
    query = "Is there any model named DRfold2?"
    assert prepare_literature_query(query) == "DRfold2 RNA structure prediction"


def test_prepares_one_seed_per_named_model_in_comparison_query():
    query = "Compare DRfold2, NuFold and RhoFold+"
    assert find_named_methods(query) == ["DRfold2", "NuFold", "RhoFold+"]
    assert prepare_literature_queries(query) == [
        "DRfold2 RNA structure prediction",
        "NuFold RNA structure prediction",
        "RhoFold+ RNA structure prediction",
    ]


def test_parses_refined_query_json_and_code_fence():
    assert parse_refined_literature_query('```json\n{"query":"DRfold2 RNA structure prediction"}\n```') == (
        "DRfold2 RNA structure prediction"
    )
    assert parse_refined_literature_query("not json") is None
    assert parse_refined_literature_queries(
        '{"queries":["DRfold2 RNA structure prediction", "NuFold RNA structure prediction"]}'
    ) == ["DRfold2 RNA structure prediction", "NuFold RNA structure prediction"]


class _FakeRefiner:
    def __init__(self):
        self.calls = []

    async def refine_literature_query(self, query, seed_query, protected_terms=()):
        self.calls.append((query, seed_query, protected_terms))
        return "DRfold2 RNA structure prediction"


class _MultiRefiner:
    async def refine_literature_queries(self, query, seed_queries, protected_terms=()):
        return ["RNA structure prediction model comparison"]


class _FakeSearchClient:
    def __init__(self, results=None):
        self.calls = []
        self.results = results or []

    async def search(self, query, limit=10):
        self.calls.append((query, limit))
        return self.results


class _FailedSearchClient:
    async def search(self, query, limit=10):
        raise RuntimeError("provider HTTP 429 details should stay in logs")


@pytest.mark.asyncio
async def test_literature_agent_refines_before_search():
    refiner = _FakeRefiner()
    agent = LiteratureAgent(Settings(groq_api_key=None, groq_model=None), query_refiner=refiner)
    pubmed = _FakeSearchClient()
    agent.pubmed = pubmed

    papers, warnings, tools = await agent.research("Is there any model named DRfold2?")

    assert papers == []
    assert not warnings
    assert tools == ["groq_query_refiner", "pubmed"]
    assert refiner.calls[0][1] == "DRfold2 RNA structure prediction"
    assert refiner.calls[0][2] == ("DRfold2",)
    assert pubmed.calls == [("DRfold2 RNA structure prediction", 8)]


@pytest.mark.asyncio
async def test_comparison_search_keeps_each_named_model_query():
    agent = LiteratureAgent(Settings(groq_api_key=None, groq_model=None), query_refiner=_MultiRefiner())
    pubmed = _FakeSearchClient()
    agent.pubmed = pubmed

    _, warnings, tools = await agent.research("Compare DRfold2, NuFold and RhoFold+")

    expected = [
        "DRfold2 RNA structure prediction",
        "NuFold RNA structure prediction",
        "RhoFold+ RNA structure prediction",
    ]
    assert [query for query, _ in pubmed.calls] == expected
    assert warnings == []
    assert tools == ["groq_query_refiner", "pubmed"]


@pytest.mark.asyncio
async def test_successful_pubmed_search_has_no_warning():
    agent = LiteratureAgent(Settings(groq_api_key=None, groq_model=None))
    agent.pubmed = _FakeSearchClient([paper("pubmed", "1", "DRfold2 paper")])

    papers, warnings, tools = await agent.research("DRfold2 RNA structure prediction")

    assert [item.title for item in papers] == ["DRfold2 paper"]
    assert warnings == []
    assert tools == ["pubmed"]


@pytest.mark.asyncio
async def test_pubmed_failure_uses_generic_warning():
    agent = LiteratureAgent(Settings(groq_api_key=None, groq_model=None))
    agent.pubmed = _FailedSearchClient()

    papers, warnings, _ = await agent.research("DRfold2 RNA structure prediction")

    assert papers == []
    assert warnings == [
        "Literature search services were temporarily unavailable; please try again later."
    ]


@pytest.mark.asyncio
async def test_groq_query_refiner_preserves_named_model(monkeypatch):
    class _FakeChatGroq:
        def __init__(self, **kwargs):
            self.kwargs = kwargs

        async def ainvoke(self, messages):
            assert 'exactly this shape' in messages[1].content
            return SimpleNamespace(content='{"query": "DRfold2 RNA structure prediction"}')

    monkeypatch.setattr("agents.llm.ChatGroq", _FakeChatGroq)
    reasoner = GroqReasoner(Settings(groq_api_key="test-key", groq_model="test-model"))
    result = await reasoner.refine_literature_query(
        "Is there any model named DRfold2?",
        "DRfold2 RNA structure prediction",
        ("DRfold2",),
    )
    assert result == "DRfold2 RNA structure prediction"
