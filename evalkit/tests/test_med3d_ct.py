import hashlib
import json
from pathlib import Path

import pytest

from evalkit.datasets import DATASETS, med3d_ct
from evalkit.score import score_files


def test_score_organ_classes_and_auroc() -> None:
    references = [
        med3d_ct.VolumeReference(f"med3d-ct:organ3d:test:{index:04d}", label, volume_index=index)
        for index, label in enumerate(("liver", "liver", "heart", "heart", "pancreas", "pancreas"))
    ]
    metrics, rows = med3d_ct.Med3dCt().score_items(
        references,
        {
            "med3d-ct:organ3d:test:0000": {"content": "right upper quadrant</think><answer>LIVER</answer>"},
            "med3d-ct:organ3d:test:0001": {"content": "heart"},
            "med3d-ct:organ3d:test:0002": {"content": "heart", "status": "truncated"},
            "med3d-ct:organ3d:test:0003": {"content": "heart or liver"},
            "med3d-ct:organ3d:test:0004": {"content": "```text\nPancreas\n```"},
        },
    )
    assert [row["prediction"] for row in rows] == ["liver", "heart", None, None, "pancreas", None]
    assert metrics["accuracy"] == 2 / 6
    assert metrics["metric"] == "Macro-F1"
    assert metrics["score"] == metrics["macro_f1"] == pytest.approx(4 / 9)
    assert metrics["invalid"] == 3
    assert metrics["missing"] == 1
    assert "auroc" not in metrics
    assert metrics["per_class"]["heart"] == {"support": 2, "tp": 0, "fp": 1, "fn": 2, "f1": 0.0}

    prob_preds = {}
    for ref in references:
        probs = [0.05] * len(med3d_ct.CLASSES)
        probs[med3d_ct.CLASSES.index(ref.label)] = 0.50
        prob_preds[ref.eval_id] = {"status": "ok", "content": f"<answer>{ref.label}</answer>", "probs": probs}
    prob_metrics, _ = med3d_ct.Med3dCt().score_items(references, prob_preds)
    assert prob_metrics["macro_f1"] == 1.0
    assert prob_metrics["accuracy"] == 1.0
    assert prob_metrics["auroc"] == pytest.approx(1.0)


@pytest.fixture
def frozen_refs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    records = [
        {"eval_id": "med3d-ct:organ3d:test:0000", "organ": "liver", "split": "test", "volume_index": 0},
        {"eval_id": "med3d-ct:organ3d:test:0001", "organ": "kidney-right", "split": "test", "volume_index": 1},
    ]
    pairs = [(r["eval_id"], r["organ"]) for r in records]
    digest = hashlib.sha256(json.dumps(pairs, separators=(",", ":")).encode()).hexdigest()
    monkeypatch.setattr(med3d_ct, "TEST_ROWS", 2)
    monkeypatch.setattr(med3d_ct, "REFERENCES_SHA256", digest)
    path = tmp_path / "test_references.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in records), encoding="utf-8")
    return path


def test_score_files_loads_frozen_med3d_ct(frozen_refs: Path) -> None:
    assert isinstance(DATASETS["med3d-ct"], med3d_ct.Med3dCt)
    loaded = med3d_ct.load_med3d_ct(frozen_refs)
    assert [(r.eval_id, r.label) for r in loaded] == [
        ("med3d-ct:organ3d:test:0000", "liver"),
        ("med3d-ct:organ3d:test:0001", "kidney-right"),
    ]
    responses = frozen_refs.with_name("responses.jsonl")
    records = [
        {"eval_id": "med3d-ct:organ3d:test:0000", "content": "<answer>liver</answer>"},
        {"eval_id": "med3d-ct:organ3d:test:9999", "content": "kidney-right"},
    ]
    responses.write_text("\n".join(map(json.dumps, records)), encoding="utf-8")

    result = score_files("med3d-ct", frozen_refs, responses)
    assert [row["eval_id"] for row in result["rows"]] == [
        "med3d-ct:organ3d:test:0000",
        "med3d-ct:organ3d:test:0001",
    ]
    assert result["summary"]["responses"]["unexpected_ids"] == 1
    assert result["summary"]["score"] == 0.5
    assert result["summary"]["accuracy"] == 0.5

    responded = score_files("med3d-ct", frozen_refs, responses, only_responded=True)
    assert responded["summary"]["score"] == 1.0
    assert [row["eval_id"] for row in responded["rows"]] == ["med3d-ct:organ3d:test:0000"]

    tampered = frozen_refs.with_name("tampered.jsonl")
    tampered.write_text(frozen_refs.read_text(encoding="utf-8").replace("kidney-right", "spleen"), encoding="utf-8")
    with pytest.raises(ValueError, match="not the frozen OrganMNIST3D test split"):
        score_files("med3d-ct", tampered, responses)


def test_load_rejects_bad_records(frozen_refs: Path) -> None:
    bad_label = frozen_refs.with_name("bad_label.jsonl")
    bad_label.write_text(
        json.dumps({"eval_id": "med3d-ct:organ3d:test:0000", "organ": "brain"}) + "\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="unknown OrganMNIST3D organ label"):
        med3d_ct.load_med3d_ct(bad_label)

    bad_id = frozen_refs.with_name("bad_id.jsonl")
    bad_id.write_text(
        json.dumps({"eval_id": "med3d-ct:organ3d:train:0000", "organ": "liver"}) + "\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="invalid OrganMNIST3D test eval_id"):
        med3d_ct.load_med3d_ct(bad_id)

    dup = frozen_refs.with_name("dup.jsonl")
    line = json.dumps({"eval_id": "med3d-ct:organ3d:test:0000", "organ": "liver"}) + "\n"
    dup.write_text(line + line, encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate eval_id"):
        med3d_ct.load_med3d_ct(dup)
