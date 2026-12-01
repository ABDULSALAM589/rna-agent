"""Literature specialist coordinating PubMed retrieval and Groq synthesis."""

import asyncio
import logging
import re
from typing import Protocol

from app.config import Settings
from tools.models import PaperResult
from tools.pubmed import PubMedClient

logger = logging.getLogger(__name__)
METHOD_NAMES = (
    "DRfold2",
    "DRfold",
    "NuFold",
    "DeepFoldRNA",
    "trRosettaRNA2",
    "RibonanzaNet",
    "RNAPro",
    "RhoFold+",
)


class LiteratureQueryRefiner(Protocol):
    async def refine_literature_queries(
        self,
        query: str,
        seed_queries: tuple[str, ...],
        protected_terms: tuple[str, ...] = (),
    ) -> list[str] | None: ...

    async def refine_literature_query(
        self,
        query: str,
        seed_query: str,
        protected_terms: tuple[str, ...] = (),
    ) -> str | None: ...


def _method_pattern(name: str) -> str:
    """Match names such as RhoFold+ without treating punctuation as a boundary."""
    return rf"(?<!\w){re.escape(name)}(?!\w)"


def find_named_methods(query: str) -> list[str]:
    return [name for name in METHOD_NAMES if re.search(_method_pattern(name), query, re.I)]


def _clean_literature_query(query: str) -> str:
    """Remove conversational framing that harms scholarly API recall."""
    cleaned = query.strip()
    patterns = (
        r"^tell me (?:about|what(?:'s|s| is) going on (?:for|with)?)\s+",
        r"^what(?:'s|s| is) going on (?:for|with)?\s*",
        r"^find (?:me )?(?:recent |latest )?(?:papers?|literature|research) (?:about|on)\s+",
        r"^give me an overview of\s+",
    )
    for pattern in patterns:
        cleaned = re.sub(pattern, "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\bas of\s+(?:the year\s+)?\d{4}\b", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"[?!.]+$", "", cleaned).strip()
    cleaned = " ".join(cleaned.split())
    return cleaned or query.strip()


def prepare_literature_queries(query: str) -> list[str]:
    """Build deterministic per-model seeds for comparison queries."""
    named_methods = find_named_methods(query)
    if named_methods:
        return [f"{name} RNA structure prediction" for name in named_methods]
    return [_clean_literature_query(query)]


def prepare_literature_query(query: str) -> str:
    """Return the first deterministic seed for backwards compatibility."""
    return prepare_literature_queries(query)[0]


def deduplicate_papers(papers: list[PaperResult]) -> list[PaperResult]:
    """Deduplicate by DOI first, then normalized title, preserving result order."""
    seen: set[str] = set()
    unique: list[PaperResult] = []
    for paper in papers:
        title_key = " ".join(paper.title.casefold().split())
        key = f"doi:{paper.doi.casefold()}" if paper.doi else f"title:{title_key}"
        if key not in seen:
            seen.add(key)
            unique.append(paper)
    return unique


class LiteratureAgent:
    name = "literature_agent"

    def __init__(
        self,
        settings: Settings,
        query_refiner: LiteratureQueryRefiner | None = None,
    ):
        self.settings = settings
        self.query_refiner = query_refiner
        self.pubmed = PubMedClient(settings)

    async def research(self, query: str) -> tuple[list[PaperResult], list[str], list[str]]:
        limit = self.settings.literature_result_limit
        seed_queries = prepare_literature_queries(query)
        search_queries = list(seed_queries)
        warnings: list[str] = []
        tools_used: list[str] = []
        protected_terms = tuple(find_named_methods(query))
        if self.query_refiner is not None:
            try:
                if hasattr(self.query_refiner, "refine_literature_queries"):
                    refined_queries = await self.query_refiner.refine_literature_queries(
                        query, tuple(seed_queries), protected_terms
                    )
                else:
                    # Compatibility path for older injected/test refiners.
                    refined_query = await self.query_refiner.refine_literature_query(
                        query, seed_queries[0], protected_terms
                    )
                    refined_queries = [refined_query] if refined_query else None
                if refined_queries:
                    search_queries = list(refined_queries)
                    tools_used.append("groq_query_refiner")
                else:
                    warnings.append(
                        "LLM query refinement was unavailable; the deterministic search query was used."
                    )
            except Exception as exc:
                logger.warning("tool=groq_query_refiner status=failed error_type=%s", type(exc).__name__)
                warnings.append(
                    "LLM query refinement failed; the deterministic search query was used."
                )
        # Always keep an exact query for each named model. This prevents a
        # comparative LLM rewrite from dropping one model's evidence entirely.
        exact_queries = [f"{method} RNA structure prediction" for method in protected_terms]
        exact_query_keys = {item.casefold() for item in exact_queries}
        search_queries = exact_queries + [
            item for item in search_queries if item.casefold() not in exact_query_keys
        ]
        # With three or more named models, exact per-model searches already
        # consume the budget; avoid extra calls that increase rate-limit risk.
        query_budget = len(exact_queries) if len(exact_queries) >= 3 else 4
        search_queries = search_queries[:query_budget]
        logger.info("agent=literature query_normalized=%s", search_queries)
        calls = []
        call_labels: list[tuple[str, str]] = []
        for search_query in search_queries:
            calls.append(self.pubmed.search(search_query, limit=limit))
            call_labels.append(("pubmed", search_query))
        results = await asyncio.gather(*calls, return_exceptions=True)
        papers: list[PaperResult] = []
        failed_providers: list[str] = []
        for (tool_name, search_query), result in zip(call_labels, results):
            if isinstance(result, BaseException):
                logger.warning(
                    "tool=%s query=%s status=failed error=%s",
                    tool_name,
                    search_query,
                    result,
                )
                # Keep provider details in logs.  A single provider outage should
                # not turn an otherwise valid answer into a scary red error in UI.
                failed_providers.append(tool_name)
            else:
                if tool_name not in tools_used:
                    tools_used.append(tool_name)
                papers.extend(result)
                logger.info(
                    "tool=%s query=%s status=ok result_count=%d",
                    tool_name,
                    search_query,
                    len(result),
                )
        deduplicated = deduplicate_papers(papers)
        if not deduplicated and failed_providers:
            warnings.append(
                "Literature search services were temporarily unavailable; please try again later."
            )
        return deduplicated, warnings, tools_used
