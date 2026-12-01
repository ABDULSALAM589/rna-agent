"""Semantic Scholar Academic Graph API client."""

import httpx

from app.config import Settings
from tools.http import with_retries
from tools.models import PaperResult


class SemanticScholarClient:
    base_url = "https://api.semanticscholar.org/graph/v1"
    fields = "paperId,title,authors,year,venue,externalIds,url,abstract,citationCount,openAccessPdf"

    def __init__(self, settings: Settings, transport: httpx.AsyncBaseTransport | None = None):
        self.settings = settings
        self.transport = transport

    async def search(
        self,
        query: str,
        limit: int = 10,
        year_from: int | None = None,
        year_to: int | None = None,
    ) -> list[PaperResult]:
        params: dict[str, str | int] = {
            "query": query,
            "limit": min(max(limit, 1), 100),
            "fields": self.fields,
        }
        if year_from or year_to:
            params["year"] = f"{year_from or ''}-{year_to or ''}"
        headers = {}
        if self.settings.semantic_scholar_api_key:
            headers["x-api-key"] = self.settings.semantic_scholar_api_key

        async def request() -> list[PaperResult]:
            async with httpx.AsyncClient(
                timeout=self.settings.http_timeout_seconds, transport=self.transport
            ) as client:
                response = await client.get(
                    f"{self.base_url}/paper/search", params=params, headers=headers
                )
                response.raise_for_status()
                return [self._normalize(item) for item in response.json().get("data", [])]

        return await with_retries(
            request,
            attempts=self.settings.max_api_retries,
            provider="semantic_scholar",
        )

    @staticmethod
    def _normalize(item: dict) -> PaperResult:
        external_ids = item.get("externalIds") or {}
        pdf = item.get("openAccessPdf") or {}
        return PaperResult(
            external_id=item.get("paperId") or external_ids.get("DOI") or item["title"],
            provider="semantic_scholar",
            title=item["title"],
            authors=[author.get("name", "") for author in item.get("authors") or [] if author.get("name")],
            year=item.get("year"),
            venue=item.get("venue") or None,
            doi=external_ids.get("DOI"),
            url=item.get("url"),
            abstract=item.get("abstract"),
            citation_count=item.get("citationCount"),
            open_access_pdf=pdf.get("url"),
        )

