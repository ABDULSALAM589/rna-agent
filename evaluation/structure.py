"""Small, dependency-light PDB parser for RNA backbone evaluation."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


RNA_NAMES = {
    "A": "A", "ADE": "A", "RA": "A",
    "C": "C", "CYT": "C", "RC": "C",
    "G": "G", "GUA": "G", "RG": "G",
    "U": "U", "URA": "U", "RU": "U",
}


class StructureParseError(ValueError):
    pass


@dataclass(frozen=True)
class ParsedStructure:
    coordinates: np.ndarray
    sequence: str
    chain: str
    atom_name: str
    total_candidate_atoms: int


def parse_rna_backbone(
    text: str, *, chain: str | None = None, atom_name: str = "P"
) -> ParsedStructure:
    """Parse one representative RNA atom per residue from the first PDB model."""
    requested_chain = chain.strip() if chain else None
    chains: dict[str, list[tuple[tuple[str, str, str], str, tuple[float, float, float]]]] = {}
    seen: set[tuple[str, str, str, str]] = set()
    inside_first_model = True
    saw_model = False
    for line in text.splitlines():
        record = line[:6].strip()
        if record == "MODEL":
            if saw_model:
                inside_first_model = False
                continue
            saw_model = True
            inside_first_model = True
            continue
        if record == "ENDMDL" and saw_model:
            break
        if not inside_first_model or record not in {"ATOM", "HETATM"} or len(line) < 54:
            continue
        parsed_atom = line[12:16].strip().replace("*", "'")
        if parsed_atom != atom_name:
            continue
        altloc = line[16:17]
        if altloc not in {" ", "A", "1"}:
            continue
        residue = line[17:20].strip().upper()
        base = RNA_NAMES.get(residue)
        if base is None:
            continue
        chain_id = line[21:22].strip() or "_"
        residue_number = line[22:26].strip()
        insertion = line[26:27].strip()
        key = (chain_id, residue_number, insertion, parsed_atom)
        if key in seen:
            continue
        try:
            xyz = (float(line[30:38]), float(line[38:46]), float(line[46:54]))
        except ValueError:
            continue
        seen.add(key)
        chains.setdefault(chain_id, []).append(
            ((residue_number, insertion, residue), base, xyz)
        )
    if not chains:
        raise StructureParseError(
            f"No RNA {atom_name} atoms were found in the first PDB model."
        )
    if requested_chain:
        selected_chain = requested_chain
        if selected_chain not in chains:
            available = ", ".join(sorted(chains))
            raise StructureParseError(
                f"RNA chain {selected_chain!r} was not found. Available chains: {available}."
            )
    else:
        selected_chain = max(chains, key=lambda name: len(chains[name]))
    residues = chains[selected_chain]
    return ParsedStructure(
        coordinates=np.asarray([item[2] for item in residues], dtype=float),
        sequence="".join(item[1] for item in residues),
        chain=selected_chain,
        atom_name=atom_name,
        total_candidate_atoms=sum(len(items) for items in chains.values()),
    )
