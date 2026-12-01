"""Normalized RCSB PDB models."""

from pydantic import BaseModel, Field


class PDBMatch(BaseModel):
    pdb_id: str
    entity_id: str
    score: float | None = None
    identity: float | None = None
    coverage: float | None = None
    aligned_length: int | None = None
    evalue: float | None = None
    bit_score: float | None = None
    title: str | None = None
    organism: str | None = None
    method: str | None = None
    resolution: float | None = None
    release_date: str | None = None
    chains: list[str] = Field(default_factory=list)
    polymer_type: str | None = None

    @property
    def url(self) -> str:
        return f"https://www.rcsb.org/structure/{self.pdb_id}"


class PDBEntryMetadata(BaseModel):
    pdb_id: str
    title: str | None = None
    method: str | None = None
    resolution: float | None = None
    release_date: str | None = None

    @property
    def url(self) -> str:
        return f"https://www.rcsb.org/structure/{self.pdb_id}"
