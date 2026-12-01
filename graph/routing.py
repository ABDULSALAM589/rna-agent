"""Deterministic first-pass intent routing."""

import re


LITERATURE_TERMS = re.compile(
    r"\b(paper|papers|literature|study|studies|research|compare|method|model|"
    r"drfold|nufold|deepfoldrna|trrosettarna2|rnapro|ribonanzanet|citation|published|"
    r"latest|recent|current|progress|advances?|developments?|overview)\b|"
    r"\bstate of (?:the )?(?:art|field)\b|\bas of\b|\bgoing on\b|"
    r"\b(?:rna )?(?:3d |three[- ]dimensional )?structure prediction\b",
    re.IGNORECASE,
)

PDB_TERMS = re.compile(
    r"\b(pdb|rcsb|template|templates|similar structure|structural analogue|sequence similarity)\b",
    re.IGNORECASE,
)

EVALUATION_TERMS = re.compile(
    r"\b(evaluation|evaluate|evaluations|leaderboard|experiment results?|results?|"
    r"compare predictions?|best model|performed best|performance|score|scores?|"
    r"tm[- ]?score|rmsd|p-?lddt|gdt[- ]?ts|ground truth|runtime|vrAM|memory|"
    r"template sparsity|template[- ]sparse|msa depth|inference)\b|"
    r"\b(kisne|kon|kaun)\s+(acha|behtar|best)|\bacha perform",
    re.IGNORECASE,
)

# Dataset/benchmark facts such as a target's RNA sequence belong to the local
# evaluation context.  Without this guard, a question like "Target1 ki
# sequence" can fall through to the general/literature path and incorrectly
# receive a PubMed answer.
SEQUENCE_QUERY_TERMS = re.compile(
    r"\b(sequence|sequences|characters?|nucleotides?|nt)\b|\bRNA\s+sequence\b",
    re.IGNORECASE,
)
TARGET_REFERENCE_TERMS = re.compile(
    r"\btarget\s*(?:\d+|one|two|three|four|five)\b|"
    r"\b(?:9cfn|8hzl)(?:[_\- ]?[ab])?\b|\bCASP\s*\d+\b",
    re.IGNORECASE,
)


def classify_intent(query: str) -> str:
    if EVALUATION_TERMS.search(query) or is_sequence_lookup_query(query):
        return "evaluation_summary"
    if LITERATURE_TERMS.search(query):
        return "paper_comparison" if re.search(r"\b(compare|versus|vs\.?|difference)\b", query, re.I) else "literature_search"
    if PDB_TERMS.search(query):
        return "pdb_search"
    return "general_rna_question"


def is_literature_query(query: str) -> bool:
    return bool(LITERATURE_TERMS.search(query))


def is_evaluation_query(query: str) -> bool:
    return bool(
        EVALUATION_TERMS.search(query)
        or is_sequence_lookup_query(query)
        or is_target_context_query(query)
    )


def is_sequence_lookup_query(query: str) -> bool:
    """Return true for target-sequence questions answerable from our dataset."""
    return bool(SEQUENCE_QUERY_TERMS.search(query) and TARGET_REFERENCE_TERMS.search(query))


def is_target_context_query(query: str) -> bool:
    """Return true for any question referring to a registered benchmark target."""
    return bool(TARGET_REFERENCE_TERMS.search(query))


async def route_after_classification(state: dict) -> str:
    if state["intent"] == "run_benchmark":
        return "benchmark"
    if state["intent"] == "run_experiment":
        return "experiment"
    if state["intent"] == "evaluation_summary":
        return "evaluation"
    if state["intent"] in {"literature_search", "paper_comparison"}:
        return "literature"
    if state["intent"] == "mixed_research_and_pdb":
        return "literature"
    if state["intent"] in {"pdb_search", "rna_template_assessment"}:
        return "pdb"
    return "synthesis"


async def route_after_literature(state: dict) -> str:
    return "pdb" if state.get("intent") == "mixed_research_and_pdb" else "synthesis"
