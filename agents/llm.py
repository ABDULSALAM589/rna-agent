"""Groq LLM wrapper with an explicit unconfigured state."""

import json
import re

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_groq import ChatGroq

from app.config import Settings
from agents.prompts import (
    LITERATURE_QUERY_REFINEMENT_PROMPT,
    LITERATURE_SYNTHESIS_PROMPT,
    MIXED_SYNTHESIS_PROMPT,
    EVALUATION_QA_PROMPT,
    PDB_SYNTHESIS_PROMPT,
    SUPERVISOR_SYSTEM_PROMPT,
)
from tools.models import PaperResult
from tools.pdb_models import PDBMatch


class GroqReasoner:
    def __init__(self, settings: Settings):
        self.settings = settings

    async def refine_literature_queries(
        self,
        query: str,
        seed_queries: tuple[str, ...],
        protected_terms: tuple[str, ...] = (),
    ) -> list[str] | None:
        """Create a small, validated search plan before external literature calls."""
        if not self.settings.llm_configured:
            return None

        llm = ChatGroq(
            api_key=self.settings.groq_api_key,
            model=self.settings.groq_model,
            temperature=0,
            max_tokens=min(self.settings.llm_max_output_tokens, 500),
        )
        response = await llm.ainvoke(
            [
                SystemMessage(content=SUPERVISOR_SYSTEM_PROMPT),
                HumanMessage(
                    content=LITERATURE_QUERY_REFINEMENT_PROMPT.format(
                        user_query=query,
                        seed_query="; ".join(seed_queries),
                        protected_terms=", ".join(protected_terms) or "none",
                    )
                ),
            ]
        )
        refined = parse_refined_literature_queries(str(response.content))
        if not refined:
            return None
        if protected_terms and not all(
            any(re.search(re.escape(term), candidate, flags=re.IGNORECASE) for candidate in refined)
            for term in protected_terms
        ):
            return None
        return refined

    async def refine_literature_query(
        self,
        query: str,
        seed_query: str,
        protected_terms: tuple[str, ...] = (),
    ) -> str | None:
        """Turn a conversational request into a safe, evidence-search query.

        Query refinement is deliberately best-effort.  If Groq is unavailable or
        returns malformed output, the Literature Agent keeps using its deterministic
        seed query rather than losing the search entirely.
        """
        refined = await self.refine_literature_queries(
            query, (seed_query,), protected_terms
        )
        return refined[0] if refined else None

    async def synthesize(self, query: str, papers: list[PaperResult]) -> str | None:
        if not self.settings.llm_configured:
            return None
        evidence_parts: list[str] = []
        evidence_length = 0
        for index, paper in enumerate(papers, start=1):
            abstract = (paper.abstract or "not supplied")[:2_500]
            part = (
                f"[{index}] {paper.title} ({paper.year or 'year unknown'}), {paper.provider}. "
                f"DOI: {paper.doi or 'not supplied'}. PMID/record: {paper.external_id}. "
                f"URL: {paper.url or 'not supplied'}. Abstract: {abstract}"
            )
            if evidence_length + len(part) > self.settings.llm_max_evidence_chars:
                break
            evidence_parts.append(part)
            evidence_length += len(part)
        evidence = "\n\n".join(evidence_parts)
        llm = ChatGroq(
            api_key=self.settings.groq_api_key,
            model=self.settings.groq_model,
            temperature=0,
            max_tokens=self.settings.llm_max_output_tokens,
        )
        response = await llm.ainvoke(
            [
                SystemMessage(content=SUPERVISOR_SYSTEM_PROMPT),
                HumanMessage(
                    content=LITERATURE_SYNTHESIS_PROMPT.format(
                        query=query, evidence=evidence
                    )
                ),
            ]
        )
        return str(response.content)

    async def synthesize_pdb(
        self,
        query: str,
        matches: list[PDBMatch],
        availability: str,
        summary: str,
    ) -> str | None:
        if not self.settings.llm_configured:
            return None
        evidence = _pdb_evidence(matches, self.settings.llm_max_evidence_chars)
        return await self._invoke(
            PDB_SYNTHESIS_PROMPT.format(
                query=query,
                availability=availability,
                summary=summary,
                evidence=evidence or "No matches returned.",
            )
        )

    async def synthesize_mixed(
        self,
        query: str,
        papers: list[PaperResult],
        matches: list[PDBMatch],
        availability: str,
        summary: str,
    ) -> str | None:
        if not self.settings.llm_configured:
            return None
        paper_evidence = "\n\n".join(
            f"[Paper {index}] {paper.title} ({paper.year or 'year unknown'}). "
            f"Abstract: {(paper.abstract or 'not supplied')[:2000]}"
            for index, paper in enumerate(papers, 1)
        )
        return await self._invoke(
            MIXED_SYNTHESIS_PROMPT.format(
                query=query,
                papers=paper_evidence[: self.settings.llm_max_evidence_chars // 2]
                or "No literature evidence returned.",
                availability=availability,
                summary=summary,
                pdb_evidence=_pdb_evidence(
                    matches, self.settings.llm_max_evidence_chars // 2
                )
                or "No PDB matches returned.",
            )
        )

    async def _invoke(self, prompt: str) -> str:
        llm = ChatGroq(
            api_key=self.settings.groq_api_key,
            model=self.settings.groq_model,
            temperature=0,
            max_tokens=self.settings.llm_max_output_tokens,
        )
        response = await llm.ainvoke(
            [SystemMessage(content=SUPERVISOR_SYSTEM_PROMPT), HumanMessage(content=prompt)]
        )
        return str(response.content)

    async def synthesize_benchmark_report(self, evidence: str) -> str | None:
        """Interpret persisted benchmark facts without inventing biological claims."""
        if not self.settings.llm_configured:
            return None
        bounded = evidence[: self.settings.llm_max_evidence_chars]
        return await self._invoke(
            "You are the RNA-Agent reporting specialist. Summarize the benchmark facts "
            "below for a researcher. State successful/failed jobs, compare models only "
            "when metrics are present, mention template-sparsity and leakage controls, "
            "and clearly identify limitations. Never invent a metric, model result, or "
            f"biological conclusion.\n\nPersisted benchmark evidence:\n{bounded}"
        )

    async def synthesize_evaluation(self, query: str, evidence: str) -> str | None:
        """Answer a question from persisted benchmark/evaluation facts only."""
        if not self.settings.llm_configured:
            return None
        return await self._invoke(
            EVALUATION_QA_PROMPT.format(
                query=query,
                evidence=evidence[: self.settings.llm_max_evidence_chars],
            )
        )


def _pdb_evidence(matches: list[PDBMatch], max_chars: int) -> str:
    parts = []
    length = 0
    for match in matches:
        part = (
            f"[{match.pdb_id}] entity {match.entity_id}; identity={match.identity}; score={match.score}; "
            f"title={match.title}; organism={match.organism}; method={match.method}; "
            f"resolution={match.resolution}; chains={match.chains}; release_date={match.release_date}"
        )
        if length + len(part) > max_chars:
            break
        parts.append(part)
        length += len(part)
    return "\n".join(parts)


def parse_refined_literature_query(content: str) -> str | None:
    """Parse the first query from the backwards-compatible singular contract."""
    queries = parse_refined_literature_queries(content)
    return queries[0] if queries else None


def parse_refined_literature_queries(content: str) -> list[str] | None:
    """Parse and validate the small JSON contract returned by the query planner."""
    candidate = content.strip()
    if candidate.startswith("```"):
        candidate = re.sub(r"^```(?:json)?\s*|\s*```$", "", candidate, flags=re.IGNORECASE)
    try:
        payload = json.loads(candidate)
    except json.JSONDecodeError:
        return None
    if not isinstance(payload, dict):
        return None
    raw_queries = payload.get("queries")
    if raw_queries is None and isinstance(payload.get("query"), str):
        raw_queries = [payload["query"]]
    if not isinstance(raw_queries, list):
        return None
    queries: list[str] = []
    for item in raw_queries[:4]:
        if not isinstance(item, str):
            continue
        query = " ".join(item.split()).strip(" ?!.\t\n")
        if 3 <= len(query) <= 240 and query.casefold() not in {q.casefold() for q in queries}:
            queries.append(query)
    return queries or None
