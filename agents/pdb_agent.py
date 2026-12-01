"""RNA/PDB specialist with transparent template-availability heuristics."""

import logging

from app.config import Settings
from app.schemas import PDBMatchResponse, PDBSearchResponse
from tools.pdb_models import PDBMatch
from tools.rcsb import RCSBClient, normalize_rna_sequence

logger = logging.getLogger(__name__)


class PDBAgent:
    name = "pdb_agent"

    def __init__(self, settings: Settings, client: RCSBClient | None = None):
        self.settings = settings
        self.client = client or RCSBClient(settings)

    async def search(
        self,
        sequence: str,
        identity_cutoff: float | None = None,
        limit: int | None = None,
    ) -> PDBSearchResponse:
        normalized = normalize_rna_sequence(sequence)
        cutoff = (
            self.settings.pdb_default_identity_cutoff
            if identity_cutoff is None
            else identity_cutoff
        )
        matches = await self.client.search_by_sequence(
            normalized, identity_cutoff=cutoff, limit=limit
        )
        availability, summary = assess_template_availability(matches)
        incomplete = sum(
            1 for match in matches if match.method is None or match.title is None
        )
        warnings = []
        if incomplete:
            warnings.append(
                f"Metadata was incomplete for {incomplete} match(es); sequence-search evidence is still shown."
            )
        return PDBSearchResponse(
            query_sequence_length=len(normalized),
            identity_cutoff=cutoff,
            matches=[
                PDBMatchResponse(**match.model_dump(), url=match.url)
                for match in matches
            ],
            template_availability=availability,
            reasoning_summary=summary,
            warnings=warnings,
        )


def assess_template_availability(matches: list[PDBMatch]) -> tuple[str, str]:
    """Return a cautious heuristic based on match count and identity evidence."""
    identities = [match.identity for match in matches if match.identity is not None]
    if not matches:
        return (
            "low",
            "No polymer-entity matches met the configured RCSB sequence-search cutoff. "
            "This suggests sparse detectable templates at that cutoff, but it is not proof that no useful structural analogue exists.",
        )
    if not identities:
        return (
            "unknown",
            f"RCSB returned {len(matches)} match(es), but sequence identity was unavailable, so template availability cannot be graded reliably.",
        )
    high_identity = sum(identity >= 0.70 for identity in identities)
    moderate_identity = sum(identity >= 0.50 for identity in identities)
    best = max(identities)
    if best >= 0.90 or high_identity >= 3:
        label = "high"
    elif moderate_identity >= 1 or len(matches) >= 3:
        label = "medium"
    else:
        label = "low"
    summary = (
        f"Heuristic assessment: {len(matches)} match(es), best reported sequence identity {best:.1%}, "
        f"{high_identity} at or above 70%, and {moderate_identity} at or above 50%. "
        f"This supports a {label} availability label for triage only. It does not account for alignment coverage, "
        "structural state, ligand context, or whether a candidate is suitable for a specific prediction method."
    )
    return label, summary

