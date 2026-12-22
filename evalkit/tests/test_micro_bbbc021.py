import hashlib
import json
from pathlib import Path

import pytest

from evalkit.datasets import micro_bbbc021
from evalkit.score import score_files


def test_score_moa_classes() -> None:
    references = [
        micro_bbbc021.FovReference(f"bbbc021:p:{index}", label)
        for index, label in enumerate(
            (
                "Actin disruptors",
                "Actin disruptors",
                "DNA damage",
                "DNA damage",
                "Microtubule stabilizers",
                "Microtubule stabilizers",
            )
        )
    ]
    metrics, rows = micro_bbbc021.MicroBbbc021().score_items(
        references,
        {
            "bbbc021:p:0": {"content": "actin stress fibers gone</think><answer>actin disruptors</answer>"},
            "bbbc021:p:1": {"content": "DNA damage"},
            "bbbc021:p:2": {"content": "DNA damage", "status": "truncated"},
            "bbbc021:p:3": {"content": "DNA damage or DNA replication"},
            "bbbc021:p:4": {"content": "```text\nMICROTUBULE STABILIZERS\n```"},
        },
    )
    assert [row["prediction"] for row in rows] == [
        "Actin disruptors",
        "DNA damage",
        None,
        None,
        "Microtubule stabilizers",
        None,
    ]
    assert metrics["accuracy"] == 2 / 6
    assert metrics["metric"] == "Macro-F1"
    assert metrics["score"] == metrics["macro_f1"] == pytest.approx(4 / 9)
    assert metrics["invalid"] == 3
    assert metrics["missing"] == 1
    assert metrics["per_class"]["DNA damage"] == {"support": 2, "tp": 0, "fp": 1, "fn": 2, "f1": 0.0}


@pytest.fixture
def frozen_refs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    records = [
        {"eval_id": "bbbc021:Week1_22361:B02:t1_i1", "moa": "Actin disruptors", "compound": "latrunculin B"},
        {"eval_id": "bbbc021:Week4_27801:C03:t2_i2", "moa": "DNA damage", "compound": "mitomycin C"},
    ]
    pairs = [(r["eval_id"], r["moa"]) for r in records]
    digest = hashlib.sha256(json.dumps(pairs, separators=(",", ":")).encode()).hexdigest()
    monkeypatch.setattr(micro_bbbc021, "TEST_ROWS", 2)
    monkeypatch.setattr(micro_bbbc021, "REFERENCES_SHA256", digest)
    path = tmp_path / "test_references.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in records), encoding="utf-8")
    return path


def test_score_files_loads_frozen_bbbc021(frozen_refs: Path) -> None:
    loaded = micro_bbbc021.load_micro_bbbc021(frozen_refs)
    assert [(r.eval_id, r.label) for r in loaded] == [
        ("bbbc021:Week1_22361:B02:t1_i1", "Actin disruptors"),
        ("bbbc021:Week4_27801:C03:t2_i2", "DNA damage"),
    ]
    responses = frozen_refs.with_name("responses.jsonl")
    records = [
        {"eval_id": "bbbc021:Week1_22361:B02:t1_i1", "content": "<answer>Actin disruptors</answer>"},
        {"eval_id": "bbbc021:unknown", "content": "DNA damage"},
    ]
    responses.write_text("\n".join(map(json.dumps, records)), encoding="utf-8")

    result = score_files("micro-bbbc021", frozen_refs, responses)
    assert [row["eval_id"] for row in result["rows"]] == [
        "bbbc021:Week1_22361:B02:t1_i1",
        "bbbc021:Week4_27801:C03:t2_i2",
    ]
    assert result["summary"]["responses"]["unexpected_ids"] == 1
    assert result["summary"]["score"] == 0.5
    assert result["summary"]["accuracy"] == 0.5

    responded = score_files("micro-bbbc021", frozen_refs, responses, only_responded=True)
    assert responded["summary"]["score"] == 1.0
    assert [row["eval_id"] for row in responded["rows"]] == ["bbbc021:Week1_22361:B02:t1_i1"]

    tampered = frozen_refs.with_name("tampered.jsonl")
    tampered.write_text(frozen_refs.read_text(encoding="utf-8").replace("DNA damage", "Epithelial"), encoding="utf-8")
    with pytest.raises(ValueError, match="not the frozen BBBC021 holdout split"):
        score_files("micro-bbbc021", tampered, responses)


def test_load_rejects_bad_records(frozen_refs: Path) -> None:
    bad_label = frozen_refs.with_name("bad_label.jsonl")
    bad_label.write_text(
        json.dumps({"eval_id": "bbbc021:1", "moa": "Unknown MoA"}) + "\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="unknown BBBC021 MoA label"):
        micro_bbbc021.load_micro_bbbc021(bad_label)

    dup = frozen_refs.with_name("dup.jsonl")
    line = json.dumps({"eval_id": "bbbc021:1", "moa": "DNA damage"}) + "\n"
    dup.write_text(line + line, encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate eval_id"):
        micro_bbbc021.load_micro_bbbc021(dup)
