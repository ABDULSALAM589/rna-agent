"""Deterministic smoke-test predictor; it is not a scientific RNA model."""

from __future__ import annotations

import argparse
import math
from pathlib import Path


def read_fasta(path: Path) -> str:
    lines = [line.strip() for line in path.read_text().splitlines() if line.strip()]
    return "".join(line for line in lines if not line.startswith(">"))


def render_mock_pdb(sequence: str, *, radius: float, rise: float, twist: float) -> str:
    lines = [
        "HEADER    RNA-AGENT MOCK PREDICTION",
        "REMARK   1 EDUCATIONAL PIPELINE ARTIFACT; NOT A SCIENTIFIC PREDICTION",
        f"REMARK   2 SEQUENCE LENGTH {len(sequence)}",
    ]
    for index, base in enumerate(sequence, start=1):
        angle = math.radians((index - 1) * twist)
        x = radius * math.cos(angle)
        y = radius * math.sin(angle)
        z = (index - 1) * rise
        lines.append(
            f"ATOM  {2 * index - 1:5d}  P   {base:>3s} A{index:4d}    "
            f"{x:8.3f}{y:8.3f}{z:8.3f}  1.00  0.00           P"
        )
        lines.append(
            f"ATOM  {2 * index:5d}  C1' {base:>3s} A{index:4d}    "
            f"{x:8.3f}{y:8.3f}{z:8.3f}  1.00  0.00           C"
        )
    lines.extend(["TER", "END"])
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--radius", type=float, default=8.0)
    parser.add_argument("--rise", type=float, default=2.8)
    parser.add_argument("--twist", type=float, default=32.7)
    args = parser.parse_args()
    sequence = read_fasta(args.input)
    if not sequence:
        raise SystemExit("Input FASTA contains no sequence.")
    args.output.write_text(
        render_mock_pdb(
            sequence, radius=args.radius, rise=args.rise, twist=args.twist
        )
    )
    print(f"Wrote {len(sequence)} mock phosphate coordinates to {args.output.name}")


if __name__ == "__main__":
    main()
