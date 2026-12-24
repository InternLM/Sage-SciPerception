import hashlib
import json
from pathlib import Path

import pytest

from evalkit.datasets import em_uhcsdb
from evalkit.score import score_files


def test_score_microconstituent_classes() -> None:
    references = [
        em_uhcsdb.MicrographReference(f"uhcsdb:mg{index:04d}", label)
        for index, label in enumerate(
            (
                "spheroidite",
                "spheroidite",
                "pearlite+spheroidite",
                "pearlite+spheroidite",
                "martensite",
                "martensite",
            )
        )
    ]
    metrics, rows = em_uhcsdb.EmUhcsdb().score_items(
        references,
        {
            "uhcsdb:mg0000": {"content": "globular cementite particles</think><answer>SPHEROIDITE</answer>"},
            "uhcsdb:mg0001": {"content": "pearlite+spheroidite"},
            "uhcsdb:mg0002": {"content": "pearlite+spheroidite", "status": "truncated"},
            "uhcsdb:mg0003": {"content": "pearlite or spheroidite"},
            "uhcsdb:mg0004": {"content": "```text\nMartensite\n```"},
        },
    )
    assert [row["prediction"] for row in rows] == [
        "spheroidite",
        "pearlite+spheroidite",
        None,
        None,
        "martensite",
        None,
    ]
    assert metrics["accuracy"] == 2 / 6
    assert metrics["metric"] == "Macro-F1"
    assert metrics["score"] == metrics["macro_f1"] == pytest.approx(4 / 9)
    assert metrics["invalid"] == 3
    assert metrics["missing"] == 1
    assert metrics["per_class"]["pearlite+spheroidite"] == {"support": 2, "tp": 0, "fp": 1, "fn": 2, "f1": 0.0}


@pytest.fixture
def frozen_refs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    records = [
        {
            "eval_id": "uhcsdb:mg0001",
            "primary_microconstituent": "pearlite",
            "sample_key": 42,
            "specimen_label": "ET Gyro",
        },
        {
            "eval_id": "uhcsdb:mg0002",
            "primary_microconstituent": "spheroidite",
            "sample_key": 18,
            "specimen_label": "AC1 800C 85H WQ",
        },
    ]
    pairs = [(r["eval_id"], r["primary_microconstituent"]) for r in records]
    digest = hashlib.sha256(json.dumps(pairs, separators=(",", ":")).encode("utf-8")).hexdigest()
    monkeypatch.setattr(em_uhcsdb, "TEST_ROWS", 2)
    monkeypatch.setattr(em_uhcsdb, "REFERENCES_SHA256", digest)
    path = tmp_path / "test_references.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in records), encoding="utf-8")
    return path


def test_score_files_loads_frozen_uhcsdb(frozen_refs: Path) -> None:
    loaded = em_uhcsdb.load_em_uhcsdb(frozen_refs)
    assert [(r.eval_id, r.label, r.sample_key) for r in loaded] == [
        ("uhcsdb:mg0001", "pearlite", 42),
        ("uhcsdb:mg0002", "spheroidite", 18),
    ]
    responses = frozen_refs.with_name("responses.jsonl")
    records = [
        {"eval_id": "uhcsdb:mg0001", "content": "<answer>pearlite</answer>"},
        {"eval_id": "uhcsdb:unknown", "content": "spheroidite"},
    ]
    responses.write_text("\n".join(map(json.dumps, records)), encoding="utf-8")

    result = score_files("em-uhcsdb", frozen_refs, responses)
    assert [row["eval_id"] for row in result["rows"]] == ["uhcsdb:mg0001", "uhcsdb:mg0002"]
    assert result["summary"]["responses"]["unexpected_ids"] == 1
    assert result["summary"]["score"] == 0.5
    assert result["summary"]["accuracy"] == 0.5

    responded = score_files("em-uhcsdb", frozen_refs, responses, only_responded=True)
    assert responded["summary"]["score"] == 1.0
    assert [row["eval_id"] for row in responded["rows"]] == ["uhcsdb:mg0001"]

    tampered = frozen_refs.with_name("tampered.jsonl")
    tampered.write_text(frozen_refs.read_text(encoding="utf-8").replace("spheroidite", "network"), encoding="utf-8")
    with pytest.raises(ValueError, match="not the frozen UHCSDB holdout split"):
        score_files("em-uhcsdb", tampered, responses)


def test_load_rejects_bad_records(frozen_refs: Path) -> None:
    bad_label = frozen_refs.with_name("bad_label.jsonl")
    bad_label.write_text(
        json.dumps({"eval_id": "uhcsdb:mg0001", "primary_microconstituent": "bainite"}) + "\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="unknown UHCSDB microconstituent label"):
        em_uhcsdb.load_em_uhcsdb(bad_label)

    dup = frozen_refs.with_name("dup.jsonl")
    line = json.dumps({"eval_id": "uhcsdb:mg0001", "primary_microconstituent": "pearlite"}) + "\n"
    dup.write_text(line + line, encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate eval_id"):
        em_uhcsdb.load_em_uhcsdb(dup)
