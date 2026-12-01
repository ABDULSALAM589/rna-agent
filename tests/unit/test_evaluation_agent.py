import json

from agents.evaluation_agent import EvaluationAgent


class EmptyEvaluationService:
    def list(self):
        return []

    def leaderboard(self):
        return []


def test_evaluation_context_includes_cached_metrics(tmp_path, monkeypatch):
    monkeypatch.setattr("agents.evaluation_agent.crud.list_benchmark_runs", lambda: [])
    bundle = tmp_path / "rna3db_demo.json"
    bundle.write_text(
        json.dumps(
            {
                "retrieved_at": "2026-01-01",
                "models": ["RhoFold+"],
                "targets": [
                    {
                        "target_id": "9CFN_B",
                        "length": 59,
                        "template_scarcity": {
                            "classification": "template-sparse",
                            "audit_result": "0/10 strong pre-release matches",
                            "cutoff": "pre-target release",
                        },
                        "msa": {"supplied_rows": 11, "neff80": 5.18, "input_qa": "PASS"},
                    }
                ],
                "records": [
                    {
                        "target_id": "9CFN_B",
                        "model": "RhoFold+",
                        "condition": "baseline",
                        "tm_score": 0.19289,
                        "rmsd_angstrom": 11.26,
                        "runtime_seconds": 78.55,
                        "peak_vram_mib": 2193,
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    agent = EvaluationAgent(EmptyEvaluationService(), bundle)
    evidence, rows, sources = agent.evidence_context()

    assert "9CFN_B" in evidence
    assert "template-sparse" in evidence
    cached_rows = [row for row in rows if row.get("source") == "cached_rna3db"]
    assert cached_rows[0]["tm_score"] == 0.19289
    assert "RNA3DB cached evaluation bundle" in sources


def test_target_sequence_lookup_supports_target1_alias(tmp_path):
    bundle = tmp_path / "rna3db_demo.json"
    bundle.write_text(
        json.dumps(
            {
                "targets": [
                    {
                        "target_id": "9CFN_B",
                        "pdb_id": "9CFN",
                        "chain": "B",
                        "sequence": "AAGUACCC",
                        "length": 8,
                    },
                    {
                        "target_id": "8HZL_B",
                        "pdb_id": "8HZL",
                        "chain": "B",
                        "sequence": "GGAAGAUU",
                        "length": 8,
                    },
                ]
            }
        ),
        encoding="utf-8",
    )
    agent = EvaluationAgent(EmptyEvaluationService(), bundle)

    answer, rows, sources = agent.sequence_answer("Target1 ki RNA sequence batao")

    assert answer is not None
    assert "AAGUACCC" in answer
    assert rows[0]["target_id"] == "9CFN_B"
    assert sources == ["RNA3DB cached evaluation bundle"]
