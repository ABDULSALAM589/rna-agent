"""Transparent RNA backbone metric abstraction."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import numpy as np

from evaluation.structure import ParsedStructure


class EvaluationError(ValueError):
    pass


@dataclass(frozen=True)
class MetricContext:
    predicted: np.ndarray
    reference: np.ndarray
    aligned_predicted: np.ndarray


class StructureMetric(Protocol):
    name: str

    def compute(self, context: MetricContext) -> float: ...


class RMSDMetric:
    name = "rmsd"

    def compute(self, context: MetricContext) -> float:
        delta = context.aligned_predicted - context.reference
        return float(np.sqrt(np.mean(np.sum(delta * delta, axis=1))))


class PLDDTMetric:
    name = "p_lddt"

    def compute(self, context: MetricContext) -> float:
        if len(context.reference) < 2:
            return 0.0
        reference_distances = _pairwise(context.reference)
        predicted_distances = _pairwise(context.predicted)
        mask = np.triu(reference_distances < 15.0, k=1)
        differences = np.abs(reference_distances[mask] - predicted_distances[mask])
        if differences.size == 0:
            return 0.0
        score = np.mean(
            [(differences < threshold).mean() for threshold in (0.5, 1.0, 2.0, 4.0)]
        )
        return float(score)


class GDTSMetric:
    name = "gdt_ts"

    def compute(self, context: MetricContext) -> float:
        distances = np.linalg.norm(
            context.aligned_predicted - context.reference, axis=1
        )
        return float(np.mean([(distances <= threshold).mean() for threshold in (1, 2, 4, 8)]))


@dataclass(frozen=True)
class EvaluationResult:
    rmsd: float
    p_lddt: float
    gdt_ts: float
    coverage: float
    sequence_identity: float
    matched_atoms: int
    predicted_atoms: int
    reference_atoms: int
    predicted_chain: str
    reference_chain: str
    atom_name: str


def evaluate_structures(
    predicted: ParsedStructure, reference: ParsedStructure
) -> EvaluationResult:
    pairs = align_residue_indices(predicted.sequence, reference.sequence)
    matched = len(pairs)
    if matched < 3:
        raise EvaluationError("At least three matched RNA backbone atoms are required.")
    predicted_coordinates = predicted.coordinates[[left for left, _ in pairs]]
    reference_coordinates = reference.coordinates[[right for _, right in pairs]]
    aligned = kabsch_align(predicted_coordinates, reference_coordinates)
    context = MetricContext(predicted_coordinates, reference_coordinates, aligned)
    metrics: list[StructureMetric] = [RMSDMetric(), PLDDTMetric(), GDTSMetric()]
    values = {metric.name: metric.compute(context) for metric in metrics}
    matches = sum(
        predicted.sequence[left] == reference.sequence[right]
        for left, right in pairs
    )
    return EvaluationResult(
        rmsd=values["rmsd"],
        p_lddt=values["p_lddt"],
        gdt_ts=values["gdt_ts"],
        coverage=matched / max(len(predicted.coordinates), len(reference.coordinates)),
        sequence_identity=matches / matched,
        matched_atoms=matched,
        predicted_atoms=len(predicted.coordinates),
        reference_atoms=len(reference.coordinates),
        predicted_chain=predicted.chain,
        reference_chain=reference.chain,
        atom_name=predicted.atom_name,
    )


def align_residue_indices(left: str, right: str) -> list[tuple[int, int]]:
    """Needleman-Wunsch global alignment, returned as paired residue indices."""
    rows, columns = len(left) + 1, len(right) + 1
    scores = np.zeros((rows, columns), dtype=int)
    trace = np.zeros((rows, columns), dtype=np.int8)
    gap = -2
    scores[:, 0] = np.arange(rows) * gap
    scores[0, :] = np.arange(columns) * gap
    trace[1:, 0] = 1
    trace[0, 1:] = 2
    for i in range(1, rows):
        for j in range(1, columns):
            candidates = (
                scores[i - 1, j - 1] + (2 if left[i - 1] == right[j - 1] else -1),
                scores[i - 1, j] + gap,
                scores[i, j - 1] + gap,
            )
            direction = int(np.argmax(candidates))
            scores[i, j] = candidates[direction]
            trace[i, j] = direction
    pairs: list[tuple[int, int]] = []
    i, j = len(left), len(right)
    while i or j:
        direction = trace[i, j]
        if i and j and direction == 0:
            pairs.append((i - 1, j - 1))
            i -= 1
            j -= 1
        elif i and (not j or direction == 1):
            i -= 1
        else:
            j -= 1
    pairs.reverse()
    return pairs


def kabsch_align(mobile: np.ndarray, target: np.ndarray) -> np.ndarray:
    mobile_centered = mobile - mobile.mean(axis=0)
    target_centered = target - target.mean(axis=0)
    covariance = mobile_centered.T @ target_centered
    left, _, right_t = np.linalg.svd(covariance)
    if np.linalg.det(right_t.T @ left.T) < 0:
        right_t[-1, :] *= -1
    rotation = right_t.T @ left.T
    return (rotation @ mobile_centered.T).T + target.mean(axis=0)


def _pairwise(coordinates: np.ndarray) -> np.ndarray:
    delta = coordinates[:, None, :] - coordinates[None, :, :]
    return np.linalg.norm(delta, axis=-1)
