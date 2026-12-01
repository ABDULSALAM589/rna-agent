import json

import pytest

from app.config import Settings
from dataset_pipeline.stanford import DatasetImportError, StanfordDatasetService
from evaluation.structure import parse_rna_backbone


SEQUENCES = b"""target_id,sequence,temporal_cutoff,description,all_sequences
R1107,ACGU,2022-05-27,CASP15 target,
R1108,GGCA,2022-05-27,CASP15 target,
"""

LABELS = b"""ID,resname,resid,x_1,y_1,z_1
R1107_1,A,1,0,0,0
R1107_2,C,2,1,0,0
R1107_3,G,3,2,0,0
R1107_4,U,4,3,0,0
R1108_1,G,1,0,1,0
R1108_2,G,2,1,1,0
R1108_3,C,3,2,1,0
R1108_4,A,4,3,1,0
"""

TRAINING = b"""target_id,sequence,temporal_cutoff,description
1ABC_A,ACGU,2022-01-01,allowed
9XYZ_A,GGCA,2023-02-03,too new
"""


def test_import_casp15_and_detect_temporal_leakage(tmp_path):
    service = StanfordDatasetService(Settings(dataset_dir=tmp_path))
    result = service.import_dataset(
        name="CASP15 validation", competition="CASP15", split="validation",
        benchmark_sequences=SEQUENCES, labels=LABELS,
        training_sequences=TRAINING, cutoff=None,
    )
    assert result.target_count == 2
    assert result.labeled_target_count == 2
    assert result.coordinate_rows == 8
    assert result.cutoff == "2022-05-27"
    assert result.temporal_leakage_count == 1
    assert result.leakage_target_ids == ["9XYZ_A"]
    manifest = json.loads(service.manifest(result.id).read_text())
    assert manifest["targets"][0]["label_coverage"] == 1.0
    payloads = service.benchmark_payloads(result.id, ["R1107"])
    assert payloads[0]["atom_name"] == "C1'"
    parsed = parse_rna_backbone(payloads[0]["content"].decode(), atom_name="C1'")
    assert parsed.sequence == "ACGU"
    assert parsed.coordinates.shape == (4, 3)
    assert service.list_imports()[0].id == result.id


def test_import_rejects_missing_required_sequence_columns(tmp_path):
    service = StanfordDatasetService(Settings(dataset_dir=tmp_path))
    with pytest.raises(DatasetImportError, match="missing columns"):
        service.import_dataset(
            name="bad", competition="CASP15", split="validation",
            benchmark_sequences=b"target_id,sequence\nR1,ACGU\n",
            labels=None, training_sequences=None, cutoff=None,
        )


def test_import_rejects_labels_without_coordinates(tmp_path):
    service = StanfordDatasetService(Settings(dataset_dir=tmp_path))
    with pytest.raises(DatasetImportError, match="coordinate"):
        service.import_dataset(
            name="bad labels", competition="CASP15", split="validation",
            benchmark_sequences=SEQUENCES,
            labels=b"ID,resname,resid\nR1107_1,A,1\n",
            training_sequences=None, cutoff=None,
        )


def test_import_ignores_kaggle_missing_coordinate_sentinel(tmp_path):
    service = StanfordDatasetService(Settings(dataset_dir=tmp_path))
    sequences = b"target_id,sequence,temporal_cutoff,description\nR1,ACGU,2022-05-27,test\n"
    labels = b"""ID,resname,resid,x_1,y_1,z_1,x_2,y_2,z_2
R1_1,A,1,0,0,0,-1e18,-1e18,-1e18
R1_2,C,2,1,0,0,-1e18,-1e18,-1e18
R1_3,G,3,2,0,0,-1e18,-1e18,-1e18
R1_4,U,4,3,0,0,-1e18,-1e18,-1e18
"""
    result = service.import_dataset(
        name="sentinel", competition="CASP15", split="validation",
        benchmark_sequences=sequences, labels=labels,
        training_sequences=None, cutoff=None,
    )
    manifest = json.loads(service.manifest(result.id).read_text())
    assert result.coordinate_rows == 4
    assert manifest["targets"][0]["coordinate_conformations"] == 1
    assert manifest["targets"][0]["selected_conformation"] == 1
