import numpy as np
import pytest

from evaluation.metrics import align_residue_indices, evaluate_structures
from evaluation.structure import ParsedStructure, StructureParseError, parse_rna_backbone
from experiments.mock_predictor import render_mock_pdb


def parsed(coordinates: np.ndarray, sequence: str = "ACGU") -> ParsedStructure:
    return ParsedStructure(
        coordinates=np.asarray(coordinates, dtype=float), sequence=sequence,
        chain="A", atom_name="P", total_candidate_atoms=len(coordinates),
    )


def test_metrics_are_invariant_to_rotation_and_translation():
    reference = np.asarray([[0, 0, 0], [2, 0, 0], [0, 3, 0], [0, 0, 4]], dtype=float)
    rotation = np.asarray([[0, -1, 0], [1, 0, 0], [0, 0, 1]], dtype=float)
    mobile = reference @ rotation.T + np.asarray([12, -7, 3])
    result = evaluate_structures(parsed(mobile), parsed(reference))
    assert result.rmsd == pytest.approx(0, abs=1e-10)
    assert result.p_lddt == pytest.approx(1)
    assert result.gdt_ts == pytest.approx(1)
    assert result.coverage == pytest.approx(1)


def test_parser_reads_mock_prediction_and_rejects_missing_rna():
    structure = parse_rna_backbone(
        render_mock_pdb("ACGUAC", radius=8, rise=2.8, twist=32.7)
    )
    assert structure.sequence == "ACGUAC"
    assert structure.coordinates.shape == (6, 3)
    with pytest.raises(StructureParseError, match="No RNA P atoms"):
        parse_rna_backbone("HEADER empty\nEND\n")


def test_parser_supports_c1_prime_representative_atoms():
    pdb = """ATOM      1  C1'   A A   1       0.000   0.000   0.000  1.00  0.00           C
ATOM      2  C1'   C A   2       1.000   0.000   0.000  1.00  0.00           C
ATOM      3  C1'   G A   3       2.000   0.000   0.000  1.00  0.00           C
END
"""
    structure = parse_rna_backbone(pdb, atom_name="C1'")
    assert structure.sequence == "ACG"
    assert structure.atom_name == "C1'"


def test_short_structure_cannot_be_evaluated():
    short = parsed(np.asarray([[0, 0, 0], [1, 0, 0]]), sequence="AC")
    with pytest.raises(ValueError, match="At least three"):
        evaluate_structures(short, short)


def test_residue_alignment_handles_an_insertion():
    assert align_residue_indices("ACGU", "ACAGU") == [(0, 0), (1, 1), (2, 3), (3, 4)]
    coordinates = np.asarray([[0, 0, 0], [2, 0, 0], [0, 3, 0], [0, 0, 4]], dtype=float)
    reference = np.insert(coordinates, 2, [8, 8, 8], axis=0)
    result = evaluate_structures(parsed(coordinates), parsed(reference, "ACAGU"))
    assert result.rmsd == pytest.approx(0, abs=1e-10)
    assert result.coverage == pytest.approx(0.8)
    assert result.sequence_identity == pytest.approx(1)
