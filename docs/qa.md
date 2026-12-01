# RNA-Agent QA checklist

## Automated checks

```bash
.venv/bin/python -m compileall app agents database evaluation experiments graph tools ui
.venv/bin/python scripts/init_db.py
.venv/bin/python -m pytest
```

All tests are local and use fixtures or fakes. They cover routing, literature aggregation, PDF ingestion and retrieval, sequence validation, RCSB parsing, feature provenance, the agentic scope gate, experiment lifecycle and runner safety, DRfold availability gating, structure parsing, rigid-body-invariant metrics, and evaluation routing.

## Manual smoke test

1. Confirm `/health` reports `status: ok`, `phase: 5`, and the expected Groq state.
2. Ask one online research question and inspect evidence links and warnings.
3. Upload and query a text-based PDF; confirm page/chunk citations.
4. Search a valid RNA sequence in PDB Search; confirm metadata and template triage.
5. Run `mock-rna-helix`; confirm completed status, logs, and downloadable PDB.
6. Upload that PDB as its own reference in Evaluation. RMSD should be near zero; P-lDDT, GDT-TS, coverage, and sequence identity should be 1.0.
7. Confirm evaluation history, leaderboard, report download, reference download, and both interactive viewers.
8. Ask Chat for the evaluation leaderboard and confirm routing to `evaluation_agent`.
9. Confirm the official DRfold model is disabled with actionable prerequisite details when its preflight fails.
10. In Benchmarks, confirm the Agentic benchmark tab shows Supervisor → Template Search → Feature Discovery → Experiment → Evaluation → Reporting.
11. Run the synthetic control and confirm template gating, the six-agent trace, delayed ground-truth evaluation, TM-score, runtime, peak memory, report, and CSV.

## Latest verified baseline

- Automated tests: **50 passed** on 2026-11-23.
- Live API/UI: FastAPI and Streamlit both started successfully; UI reported **System ready** and **Groq connected**.
- Agentic synthetic control: **1 completed, 0 failed**, TM-score **1.0**, near-zero RMSD, all six proposal agents recorded.
- Scientific baseline: a completed DRfold R1117v2 run remains persisted and downloadable.

## Scientific acceptance checks

- Use the correct experimentally determined reference and RNA chain.
- Compare models on the same target set and metric settings.
- Treat the built-in evaluator as a P-backbone, sequence-order comparison.
- Inspect sequence identity and coverage before interpreting geometric scores.
- Validate publication-quality conclusions with full-atom specialist tools and expert review.
