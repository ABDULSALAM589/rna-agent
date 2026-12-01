"""Normalized models shared by literature tools."""

from pydantic import BaseModel, Field


class PaperResult(BaseModel):
    external_id: str
    provider: str
    title: str
    authors: list[str] = Field(default_factory=list)
    year: int | None = None
    venue: str | None = None
    doi: str | None = None
    url: str | None = None
    abstract: str | None = None
    citation_count: int | None = None
    open_access_pdf: str | None = None

