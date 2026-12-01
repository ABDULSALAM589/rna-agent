import pytest

from agents.pdb_agent import assess_template_availability
from tools.pdb_models import PDBMatch
from tools.rcsb import RNASequenceError, RCSBClient, normalize_rna_sequence


def test_normalize_rna_sequence_accepts_fasta_and_whitespace():
    value = ">query\nACGU ACGU\nACNN"
    assert normalize_rna_sequence(value) == "ACGUACGUACNN"


def test_normalize_rna_sequence_rejects_dna_t():
    with pytest.raises(RNASequenceError, match="contains T"):
        normalize_rna_sequence("ACGUACGUACTU")


def test_parse_verbose_sequence_hit():
    hit = {
        "identifier": "1ABC_2",
        "score": 0.95,
        "services": [
            {
                "nodes": [
                    {
                        "match_context": [
                            {
                                "sequence_identity": 0.82,
                                "query_beg": 2,
                                "query_end": 9,
                                "evalue": 1e-12,
                                "bitscore": 72.5,
                            }
                        ]
                    }
                ]
            }
        ],
    }
    match = RCSBClient._parse_search_hit(hit, query_length=10)
    assert match.pdb_id == "1ABC"
    assert match.entity_id == "2"
    assert match.identity == 0.82
    assert match.bit_score == 72.5
    assert match.aligned_length == 8
    assert match.coverage == pytest.approx(0.8)


def test_template_availability_uses_count_and_identity():
    high = [PDBMatch(pdb_id="1ABC", entity_id="1", identity=0.91)]
    label, summary = assess_template_availability(high)
    assert label == "high"
    assert "triage only" in summary


def test_template_availability_no_matches_is_cautious():
    label, summary = assess_template_availability([])
    assert label == "low"
    assert "not proof" in summary
