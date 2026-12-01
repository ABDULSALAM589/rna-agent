"""PubMed/NCBI E-Utilities client using official JSON and XML endpoints."""

from __future__ import annotations

import xml.etree.ElementTree as ET

import httpx

from app.config import Settings
from tools.http import with_retries
from tools.models import PaperResult


class PubMedClient:
    base_url = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils"

    def __init__(self, settings: Settings, transport: httpx.AsyncBaseTransport | None = None):
        self.settings = settings
        self.transport = transport

    def _common_params(self) -> dict[str, str]:
        params = {"tool": self.settings.ncbi_tool_name}
        if self.settings.ncbi_email:
            params["email"] = self.settings.ncbi_email
        if self.settings.ncbi_api_key:
            params["api_key"] = self.settings.ncbi_api_key
        return params

    async def search(self, query: str, limit: int = 10) -> list[PaperResult]:
        async def request() -> list[PaperResult]:
            async with httpx.AsyncClient(
                timeout=self.settings.http_timeout_seconds, transport=self.transport
            ) as client:
                search_response = await client.get(
                    f"{self.base_url}/esearch.fcgi",
                    params={
                        **self._common_params(),
                        "db": "pubmed",
                        "term": query,
                        "retmax": min(max(limit, 1), 100),
                        "retmode": "json",
                        "sort": "relevance",
                    },
                )
                search_response.raise_for_status()
                ids = search_response.json().get("esearchresult", {}).get("idlist", [])
                if not ids:
                    return []
                fetch_response = await client.get(
                    f"{self.base_url}/efetch.fcgi",
                    params={
                        **self._common_params(),
                        "db": "pubmed",
                        "id": ",".join(ids),
                        "retmode": "xml",
                    },
                )
                fetch_response.raise_for_status()
                return self.parse_articles(fetch_response.text)

        return await with_retries(
            request, attempts=self.settings.max_api_retries, provider="pubmed"
        )

    @staticmethod
    def parse_articles(xml_text: str) -> list[PaperResult]:
        root = ET.fromstring(xml_text)
        results: list[PaperResult] = []
        for article in root.findall(".//PubmedArticle"):
            citation = article.find("MedlineCitation")
            journal_article = article.find(".//Article")
            if citation is None or journal_article is None:
                continue
            pmid = _node_text(citation.find("PMID"))
            title = _node_text(journal_article.find("ArticleTitle"))
            abstract = " ".join(
                filter(None, (_node_text(node) for node in journal_article.findall(".//AbstractText")))
            ) or None
            authors = []
            for author in journal_article.findall(".//Author"):
                collective = _node_text(author.find("CollectiveName"))
                personal = " ".join(
                    filter(None, (_node_text(author.find("ForeName")), _node_text(author.find("LastName"))))
                )
                if collective or personal:
                    authors.append(collective or personal)
            doi = None
            for identifier in article.findall(".//ArticleId"):
                if identifier.attrib.get("IdType") == "doi":
                    doi = _node_text(identifier)
                    break
            year_text = (
                _node_text(journal_article.find(".//JournalIssue/PubDate/Year"))
                or _node_text(citation.find(".//DateCompleted/Year"))
            )
            year = int(year_text) if year_text.isdigit() else None
            results.append(
                PaperResult(
                    external_id=pmid,
                    provider="pubmed",
                    title=title,
                    authors=authors,
                    year=year,
                    venue=_node_text(journal_article.find(".//Journal/Title")) or None,
                    doi=doi,
                    url=f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/",
                    abstract=abstract,
                )
            )
        return results


def _node_text(node: ET.Element | None) -> str:
    return "" if node is None else "".join(node.itertext()).strip()

