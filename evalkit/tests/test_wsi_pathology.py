import hashlib
import json
from pathlib import Path

import pytest

from evalkit.datasets import wsi_pathology
from evalkit.score import score_files


def test_score_wsi_pathology_classes() -> None:
    references = [
        wsi_pathology.WsiPatchReference(f"pcam:camelyon16_test_001:{index}", label)
        for index, label in enumerate(
            (
                "Normal tissue",
                "Normal tissue",
                "Normal tissue",
                "Metastatic tumor",
                "Metastatic tumor",
                "Metastatic tumor",
            )
        )
    ]
    metrics, rows = wsi_pathology.WsiPathology().score_items(
        references,
        {
            "pcam:camelyon16_test_001:0": {
                "content": "benign lymphoid architecture</think><answer>normal tissue</answer>",
            },
            "pcam:camelyon16_test_001:1": {"content": "Metastatic tumor"},
            "pcam:camelyon16_test_001:2": {"content": "Normal tissue", "status": "truncated"},
            "pcam:camelyon16_test_001:3": {"content": "Normal tissue or Metastatic tumor"},
            "pcam:camelyon16_test_001:4": {"content": "```text\nMETASTATIC TUMOR\n```"},
        },
    )
    assert [row["prediction"] for row in rows] == [
        "Normal tissue",
        "Metastatic tumor",
        None,
        None,
        "Metastatic tumor",
        None,
    ]
    assert metrics["accuracy"] == 2 / 6
    assert metrics["metric"] == "Macro-F1"
    assert metrics["score"] == metrics["macro_f1"] == pytest.approx(0.5 * (0.5 + 0.4))
    assert metrics["sensitivity"] == pytest.approx(1 / 3)
    assert metrics["specificity"] == pytest.approx(1 / 3)
    assert metrics["balanced_accuracy"] == pytest.approx(1 / 3)
    assert metrics["auroc"] is None
    assert metrics["invalid"] == 3
    assert metrics["missing"] == 1


def test_score_wsi_pathology_with_probabilities_computes_auroc() -> None:
    references = [
        wsi_pathology.WsiPatchReference("pcam:s:0", "Normal tissue"),
        wsi_pathology.WsiPatchReference("pcam:s:1", "Normal tissue"),
        wsi_pathology.WsiPatchReference("pcam:s:2", "Metastatic tumor"),
        wsi_pathology.WsiPatchReference("pcam:s:3", "Metastatic tumor"),
    ]
    metrics, _ = wsi_pathology.WsiPathology().score_items(
        references,
        {
            "pcam:s:0": {"content": "<answer>Normal tissue</answer>", "probability": 0.1},
            "pcam:s:1": {"content": "<answer>Normal tissue</answer>", "probability": 0.4},
            "pcam:s:2": {"content": "<answer>Metastatic tumor</answer>", "probability": 0.4},
            "pcam:s:3": {"content": "<answer>Metastatic tumor</answer>", "probability": 0.9},
        },
    )
    assert metrics["auroc"] == pytest.approx(0.875)
    assert metrics["macro_f1"] == 1.0
    assert metrics["accuracy"] == 1.0


@pytest.fixture
def frozen_refs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    records = [
        {"eval_id": "pcam:camelyon16_test_032:0", "label": "Normal tissue", "wsi": "camelyon16_test_032"},
        {"eval_id": "pcam:camelyon16_test_029:1", "label": "Metastatic tumor", "wsi": "camelyon16_test_029"},
    ]
    pairs = [(r["eval_id"], r["label"]) for r in records]
    digest = hashlib.sha256(json.dumps(pairs, separators=(",", ":")).encode()).hexdigest()
    monkeypatch.setattr(wsi_pathology, "TEST_ROWS", 2)
    monkeypatch.setattr(wsi_pathology, "REFERENCES_SHA256", digest)
    path = tmp_path / "test_references.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in records), encoding="utf-8")
    return path


def test_score_files_loads_frozen_wsi_pathology(frozen_refs: Path) -> None:
    loaded = wsi_pathology.load_wsi_pathology(frozen_refs)
    assert [(r.eval_id, r.label) for r in loaded] == [
        ("pcam:camelyon16_test_032:0", "Normal tissue"),
        ("pcam:camelyon16_test_029:1", "Metastatic tumor"),
    ]
    responses = frozen_refs.with_name("responses.jsonl")
    records = [
        {"eval_id": "pcam:camelyon16_test_032:0", "content": "<answer>Normal tissue</answer>"},
        {"eval_id": "pcam:unknown", "content": "Metastatic tumor"},
    ]
    responses.write_text("\n".join(map(json.dumps, records)), encoding="utf-8")

    result = score_files("wsi-pathology", frozen_refs, responses)
    assert [row["eval_id"] for row in result["rows"]] == [
        "pcam:camelyon16_test_032:0",
        "pcam:camelyon16_test_029:1",
    ]
    assert result["summary"]["responses"]["unexpected_ids"] == 1
    assert result["summary"]["score"] == 0.5
    assert result["summary"]["accuracy"] == 0.5

    responded = score_files("wsi-pathology", frozen_refs, responses, only_responded=True)
    assert responded["summary"]["score"] == 1.0
    assert [row["eval_id"] for row in responded["rows"]] == ["pcam:camelyon16_test_032:0"]

    tampered = frozen_refs.with_name("tampered.jsonl")
    tampered.write_text(
        frozen_refs.read_text(encoding="utf-8").replace("Metastatic tumor", "Normal tissue"),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="not the frozen WSI pathology holdout split"):
        score_files("wsi-pathology", tampered, responses)


def test_load_rejects_bad_records(frozen_refs: Path) -> None:
    bad_label = frozen_refs.with_name("bad_label.jsonl")
    bad_label.write_text(
        json.dumps({"eval_id": "pcam:s:1", "label": "Unknown pathology"}) + "\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="unknown WSI pathology label"):
        wsi_pathology.load_wsi_pathology(bad_label)

    dup = frozen_refs.with_name("dup.jsonl")
    line = json.dumps({"eval_id": "pcam:s:1", "label": "Metastatic tumor"}) + "\n"
    dup.write_text(line + line, encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate eval_id"):
        wsi_pathology.load_wsi_pathology(dup)
