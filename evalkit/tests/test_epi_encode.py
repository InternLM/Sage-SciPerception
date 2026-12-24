import hashlib
import json
from pathlib import Path

import pytest

from evalkit.datasets import epi_encode
from evalkit.score import score_files


def test_score_chromatin_states() -> None:
    references = [
        epi_encode.ChromatinReference(
            f"epi-encode:chr8:{100000 + idx * 10000}-{101000 + idx * 10000}",
            "chr8",
            100000 + idx * 10000,
            101000 + idx * 10000,
            label,
            {},
        )
        for idx, label in enumerate((
            "Active Promoter",
            "Active Promoter",
            "Active Enhancer",
            "CTCF Insulator",
            "Polycomb Repressed",
            "Transcribed Body",
        ))
    ]
    metrics, rows = epi_encode.EpiEncode().score_items(references, {
        "epi-encode:chr8:100000-101000": {"content": "high CpG</think><answer>active promoter</answer>"},
        "epi-encode:chr8:110000-111000": {"content": "Active Enhancer"},
        "epi-encode:chr8:120000-121000": {"content": "Active Enhancer", "status": "truncated"},
        "epi-encode:chr8:130000-131000": {"content": "```text\nCTCF Insulator\n```"},
        "epi-encode:chr8:140000-141000": {"content": "Active Enhancer or Polycomb Repressed"},
    })
    assert [row["prediction"] for row in rows] == [
        "Active Promoter",
        "Active Enhancer",
        None,
        "CTCF Insulator",
        None,
        None,
    ]
    assert metrics["accuracy"] == pytest.approx(2 / 6)
    assert metrics["metric"] == "Macro-F1"
    assert metrics["invalid"] == 3
    assert metrics["missing"] == 1
    assert metrics["per_class"]["Active Promoter"]["f1"] == pytest.approx(2 / 3)
    assert metrics["per_class"]["Active Enhancer"]["f1"] == 0.0
    assert metrics["per_class"]["CTCF Insulator"]["f1"] == 1.0
    assert metrics["per_class"]["Polycomb Repressed"]["f1"] == 0.0
    assert metrics["per_class"]["Transcribed Body"]["f1"] == 0.0
    assert metrics["score"] == metrics["macro_f1"] == pytest.approx((2 / 3 + 1.0) / 5)


def _write_refs(path: Path, records: list[dict[str, object]]) -> str:
    path.write_text("\n".join(json.dumps(row) for row in records) + "\n", encoding="utf-8")
    pairs = [(row["eval_id"], row["chrom"], row["start"], row["end"], row["label"]) for row in records]
    return hashlib.sha256(json.dumps(pairs, separators=(",", ":")).encode()).hexdigest()


def test_load_and_score_frozen_references(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    records: list[dict[str, object]] = [
        {
            "eval_id": "epi-encode:chr8:200000-201000",
            "chrom": "chr8",
            "start": 200000,
            "end": 201000,
            "locus_bp": 1000,
            "label": "Active Promoter",
            "summary": {"core_gc_frac": 0.62},
        },
        {
            "eval_id": "epi-encode:chr9:500000-501000",
            "chrom": "chr9",
            "start": 500000,
            "end": 501000,
            "locus_bp": 1000,
            "label": "Transcribed Body",
            "summary": {"core_gc_frac": 0.44},
        },
    ]
    refs_path = tmp_path / "refs.jsonl"
    digest = _write_refs(refs_path, records)
    monkeypatch.setattr(epi_encode, "TEST_ROWS", 2)
    monkeypatch.setattr(epi_encode, "REFERENCES_SHA256", digest)

    loaded = epi_encode.load_epi_encode(refs_path)
    assert [ref.label for ref in loaded] == ["Active Promoter", "Transcribed Body"]

    responses = tmp_path / "responses.jsonl"
    responses.write_text(
        "\n".join([
            json.dumps({"eval_id": "epi-encode:chr8:200000-201000", "content": "<answer>Active Promoter</answer>"}),
            json.dumps({"eval_id": "epi-encode:unknown", "content": "<answer>CTCF Insulator</answer>"}),
        ]) + "\n",
        encoding="utf-8",
    )
    result = score_files("epi-encode", refs_path, responses)
    assert result["summary"]["score"] == 0.5
    assert result["summary"]["responses"]["unexpected_ids"] == 1
    responded = score_files("epi-encode", refs_path, responses, only_responded=True)
    assert responded["summary"]["score"] == 1.0

    records[0]["label"] = "Active Enhancer"
    _write_refs(refs_path, records)
    with pytest.raises(ValueError, match="not the frozen epi-encode test split"):
        score_files("epi-encode", refs_path, responses)


def test_load_rejects_non_test_chromosome(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    refs_path = tmp_path / "leak.jsonl"
    digest = _write_refs(refs_path, [{
        "eval_id": "epi-encode:chr10:300000-301000",
        "chrom": "chr10",
        "start": 300000,
        "end": 301000,
        "locus_bp": 1000,
        "label": "Active Promoter",
        "summary": {},
    }])
    monkeypatch.setattr(epi_encode, "TEST_ROWS", 1)
    monkeypatch.setattr(epi_encode, "REFERENCES_SHA256", digest)
    with pytest.raises(ValueError, match="outside frozen test chromosomes"):
        epi_encode.load_epi_encode(refs_path)
