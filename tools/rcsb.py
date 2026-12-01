"""Official RCSB Search and Data API client for RNA sequence searches."""

from __future__ import annotations

import asyncio
import re
from datetime import datetime, timedelta, timezone
from typing import Any

import httpx

from app.config import Settings
from database.crud import get_cached_json, set_cached_json
from tools.http import ExternalToolError, with_retries
from tools.pdb_models import PDBEntryMetadata, PDBMatch

RNA_ALPHABET = frozenset("ACGUN")


class RNASequenceError(ValueError):
    pass


def normalize_rna_sequence(value: str, *, minimum_length: int = 10) -> str:
    """Normalize plain text or FASTA input and validate canonical RNA plus N."""
    lines = [line.strip() for line in value.splitlines() if line.strip()]
    sequence = "".join(line for line in lines if not line.startswith(">"))
    sequence = re.sub(r"\s+", "", sequence).upper()
    if not sequence:
        raise RNASequenceError("Enter an RNA sequence.")
    if "T" in sequence:
        raise RNASequenceError("The sequence contains T. Use U for RNA sequences.")
    invalid = sorted(set(sequence) - RNA_ALPHABET)
    if invalid:
        raise RNASequenceError(
            f"Invalid RNA character(s): {', '.join(invalid)}. Allowed characters are A, C, G, U, and N."
        )
    if len(sequence) < minimum_length:
        raise RNASequenceError(
            f"The sequence must contain at least {minimum_length} nucleotides for similarity search."
        )
    return sequence


class RCSBClient:
    search_url = "https://search.rcsb.org/rcsbsearch/v2/query"
    data_base_url = "https://data.rcsb.org/rest/v1/core"

    def __init__(
        self, settings: Settings, transport: httpx.AsyncBaseTransport | None = None
    ):
        self.settings = settings
        self.transport = transport

    async def search_by_sequence(
        self,
        sequence: str,
        *,
        identity_cutoff: float | None = None,
        limit: int | None = None,
    ) -> list[PDBMatch]:
        normalized = normalize_rna_sequence(sequence)
        cutoff = (
            self.settings.pdb_default_identity_cutoff
            if identity_cutoff is None
            else identity_cutoff
        )
        rows = self.settings.pdb_default_limit if limit is None else limit
        if not 0 <= cutoff <= 1:
            raise ValueError("identity_cutoff must be between 0 and 1.")
        rows = min(max(rows, 1), 50)
        payload = {
            "query": {
                "type": "terminal",
                "service": "sequence",
                "parameters": {
                    "evalue_cutoff": 1,
                    "identity_cutoff": cutoff,
                    "sequence_type": "rna",
                    "value": normalized,
                },
            },
            "request_options": {
                "scoring_strategy": "sequence",
                "results_verbosity": "verbose",
                "paginate": {"start": 0, "rows": rows},
            },
            "return_type": "polymer_entity",
        }

        async def request() -> list[dict[str, Any]]:
            async with httpx.AsyncClient(
                timeout=self.settings.http_timeout_seconds, transport=self.transport
            ) as client:
                response = await client.post(self.search_url, json=payload)
                if response.status_code == 204:
                    return []
                response.raise_for_status()
                return response.json().get("result_set", [])

        raw_hits = await with_retries(
            request, attempts=self.settings.max_api_retries, provider="rcsb_search"
        )
        matches = [self._parse_search_hit(hit, query_length=len(normalized)) for hit in raw_hits]
        metadata_results = await asyncio.gather(
            *(self._enrich(match) for match in matches), return_exceptions=True
        )
        enriched: list[PDBMatch] = []
        for match, result in zip(matches, metadata_results):
            enriched.append(match if isinstance(result, BaseException) else result)
        return enriched

    async def get_entry_metadata(self, pdb_id: str) -> PDBEntryMetadata:
        pdb_id = _validate_pdb_id(pdb_id)
        entry = await self._get_cached_resource("entry", pdb_id)
        return PDBEntryMetadata(
            pdb_id=pdb_id,
            title=_nested(entry, "struct", "title"),
            method=_first_method(entry),
            resolution=_first_number(_nested(entry, "rcsb_entry_info", "resolution_combined")),
            release_date=_nested(entry, "rcsb_accession_info", "initial_release_date"),
        )

    async def _enrich(self, match: PDBMatch) -> PDBMatch:
        entry, entity = await asyncio.gather(
            self._get_cached_resource("entry", match.pdb_id),
            self._get_cached_resource(
                "polymer_entity", f"{match.pdb_id}/{match.entity_id}"
            ),
        )
        organisms = entity.get("rcsb_entity_source_organism") or []
        names = [item.get("ncbi_scientific_name") for item in organisms]
        identifiers = entity.get("rcsb_polymer_entity_container_identifiers") or {}
        return match.model_copy(
            update={
                "title": _nested(entry, "struct", "title"),
                "method": _first_method(entry),
                "resolution": _first_number(
                    _nested(entry, "rcsb_entry_info", "resolution_combined")
                ),
                "release_date": _nested(
                    entry, "rcsb_accession_info", "initial_release_date"
                ),
                "organism": "; ".join(filter(None, names)) or None,
                "chains": identifiers.get("auth_asym_ids") or [],
                "polymer_type": _nested(
                    entity, "entity_poly", "rcsb_entity_polymer_type"
                ),
            }
        )

    async def _get_cached_resource(self, resource: str, identifier: str) -> dict:
        cache_key = f"rcsb:{resource}:{identifier.upper()}"
        cached = get_cached_json("rcsb", cache_key)
        if cached is not None:
            return cached

        async def request() -> dict:
            async with httpx.AsyncClient(
                timeout=self.settings.http_timeout_seconds, transport=self.transport
            ) as client:
                response = await client.get(
                    f"{self.data_base_url}/{resource}/{identifier}"
                )
                response.raise_for_status()
                return response.json()

        value = await with_retries(
            request, attempts=self.settings.max_api_retries, provider="rcsb_data"
        )
        set_cached_json(
            "rcsb",
            cache_key,
            value,
            datetime.now(timezone.utc)
            + timedelta(hours=self.settings.pdb_cache_ttl_hours),
        )
        return value

    @staticmethod
    def _parse_search_hit(hit: dict[str, Any], query_length: int | None = None) -> PDBMatch:
        identifier = str(hit.get("identifier", ""))
        if "_" not in identifier:
            raise ExternalToolError("RCSB returned an invalid polymer-entity identifier.")
        pdb_id, entity_id = identifier.split("_", 1)
        context = _find_match_context(hit)
        identity = _as_float(
            _first_present(context, "sequence_identity", "identity")
        )
        if identity is not None and identity > 1:
            identity /= 100.0
        aligned_length = _as_int(_first_present(
            context, "alignment_length", "aligned_length", "query_length"
        ))
        if aligned_length is None:
            begin = _as_int(_first_present(context, "query_beg", "query_begin", "query_start"))
            end = _as_int(_first_present(context, "query_end", "query_stop"))
            if begin is not None and end is not None:
                aligned_length = abs(end - begin) + 1
        coverage = (
            min(aligned_length / query_length, 1.0)
            if aligned_length is not None and query_length else None
        )
        return PDBMatch(
            pdb_id=pdb_id.upper(),
            entity_id=entity_id,
            score=_as_float(hit.get("score")),
            identity=identity,
            coverage=coverage,
            aligned_length=aligned_length,
            evalue=_as_float(_first_present(context, "evalue", "e_value")),
            bit_score=_as_float(
                _first_present(context, "bitscore", "bit_score", "bit-score")
            ),
        )


def _find_match_context(value: Any) -> dict[str, Any]:
    if isinstance(value, dict):
        for key in ("match_context", "matching_context"):
            context = value.get(key)
            if isinstance(context, list) and context:
                return context[0] if isinstance(context[0], dict) else {}
            if isinstance(context, dict):
                return context
        for nested in value.values():
            found = _find_match_context(nested)
            if found:
                return found
    elif isinstance(value, list):
        for nested in value:
            found = _find_match_context(nested)
            if found:
                return found
    return {}


def _first_present(value: dict, *keys: str) -> Any:
    for key in keys:
        if value.get(key) is not None:
            return value[key]
    return None


def _nested(value: dict, *keys: str) -> Any:
    current: Any = value
    for key in keys:
        if not isinstance(current, dict):
            return None
        current = current.get(key)
    return current


def _first_method(entry: dict) -> str | None:
    methods = [item.get("method") for item in entry.get("exptl") or []]
    return "; ".join(filter(None, methods)) or None


def _first_number(value: Any) -> float | None:
    if isinstance(value, list):
        value = value[0] if value else None
    return _as_float(value)


def _as_float(value: Any) -> float | None:
    try:
        return None if value is None else float(value)
    except (TypeError, ValueError):
        return None


def _as_int(value: Any) -> int | None:
    try:
        return None if value is None else int(value)
    except (TypeError, ValueError):
        return None


def _validate_pdb_id(value: str) -> str:
    normalized = value.strip().upper()
    if not re.fullmatch(r"[A-Z0-9]{4}", normalized):
        raise ValueError("A PDB ID must contain exactly four letters or digits.")
    return normalized
