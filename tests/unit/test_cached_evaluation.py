"""Integrity checks for the offline RNA3DB evaluation showcase."""

import json
from pathlib import Path


BUNDLE = Path("data/cache/rna3db_demo.json")


def test_cached_bundle_has_two_targets_and_paired_four_model_records():
    payload = json.loads(BUNDLE.read_text(encoding="utf-8"))

    assert payload["demo_mode"] is True
    assert payload["live_inference"] is False
    assert {item["target_id"] for item in payload["targets"]} == {"9CFN_B", "8HZL_B"}
    assert payload["models"] == ["RhoFold+", "NuFold", "trRosettaRNA2", "Protenix"]
    assert len(payload["records"]) == 16

    for target in payload["targets"]:
        records = [item for item in payload["records"] if item["target_id"] == target["target_id"]]
        assert {item["condition"] for item in records} == {"baseline", "msa"}
        assert len(records) == 8
        assert Path(target["native_pdb"]).is_file()
        for record in records:
            assert record["length"] == target["length"]
            assert Path(record["predicted_pdb"]).is_file()
            assert record["prediction_status"].startswith("PASS")
            assert record["evaluation_status"] == "PASS"
            assert 0 < record["tm_score"] <= 1
            assert record["rmsd_angstrom"] >= 0
            assert record["runtime_seconds"] > 0
            assert record["peak_vram_mib"] > 0

