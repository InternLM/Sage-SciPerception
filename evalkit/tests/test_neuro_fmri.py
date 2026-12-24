import hashlib
import json
from pathlib import Path

import pytest

from evalkit.datasets import neuro_fmri
from evalkit.score import score_files


def test_score_neuro_fmri_diagnosis() -> None:
    references = [
        neuro_fmri.FmriReference(f"neuro-fmri:NYU_{50000 + idx}", str(50000 + idx), "NYU", label, {})
        for idx, label in enumerate(("TC", "TC", "ASD", "ASD", "TC", "ASD"))
    ]
    metrics, rows = neuro_fmri.NeuroFmri().score_items(references, {
        "neuro-fmri:NYU_50000": {"content": "typical connectivity</think><answer>tc</answer>"},
        "neuro-fmri:NYU_50001": {"content": "ASD"},
        "neuro-fmri:NYU_50002": {"content": "ASD", "status": "truncated"},
        "neuro-fmri:NYU_50003": {"content": "TC or ASD"},
        "neuro-fmri:NYU_50004": {"content": "```text\nTC\n```"},
    })
    assert [row["prediction"] for row in rows] == ["TC", "ASD", None, None, "TC", None]
    assert metrics["accuracy"] == pytest.approx(2 / 6)
    assert metrics["metric"] == "Macro-F1"
    assert metrics["invalid"] == 3
    assert metrics["missing"] == 1
    assert metrics["per_class"]["TC"]["f1"] == pytest.approx(4 / 5)
    assert metrics["per_class"]["ASD"]["f1"] == 0.0
    assert metrics["score"] == metrics["macro_f1"] == pytest.approx(2 / 5)


def _write_refs(path: Path, records: list[dict[str, object]]) -> str:
    path.write_text("\n".join(json.dumps(row) for row in records) + "\n", encoding="utf-8")
    pairs = [(row["eval_id"], row["subject_id"], row["site_id"], row["label"]) for row in records]
    return hashlib.sha256(json.dumps(pairs, separators=(",", ":")).encode()).hexdigest()


def test_load_and_score_frozen_references(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    records: list[dict[str, object]] = [
        {
            "eval_id": "neuro-fmri:NYU_0050954",
            "subject_id": "50954",
            "site_id": "NYU",
            "label": "TC",
            "summary": {"n_trs": 176, "n_rois": 392},
        },
        {
            "eval_id": "neuro-fmri:Pitt_0050003",
            "subject_id": "50003",
            "site_id": "PITT",
            "label": "ASD",
            "summary": {"n_trs": 196, "n_rois": 392},
        },
    ]
    refs_path = tmp_path / "refs.jsonl"
    digest = _write_refs(refs_path, records)
    monkeypatch.setattr(neuro_fmri, "TEST_ROWS", 2)
    monkeypatch.setattr(neuro_fmri, "REFERENCES_SHA256", digest)

    loaded = neuro_fmri.load_neuro_fmri(refs_path)
    assert [ref.label for ref in loaded] == ["TC", "ASD"]

    responses = tmp_path / "responses.jsonl"
    responses.write_text(
        "\n".join([
            json.dumps({"eval_id": "neuro-fmri:NYU_0050954", "content": "<answer>TC</answer>"}),
            json.dumps({"eval_id": "neuro-fmri:unknown", "content": "<answer>ASD</answer>"}),
        ]) + "\n",
        encoding="utf-8",
    )
    result = score_files("neuro-fmri", refs_path, responses)
    assert result["summary"]["score"] == 0.5
    assert result["summary"]["responses"]["unexpected_ids"] == 1
    responded = score_files("neuro-fmri", refs_path, responses, only_responded=True)
    assert responded["summary"]["score"] == 1.0

    # Tampered digest fails verification.
    records[0]["label"] = "ASD"
    _write_refs(refs_path, records)
    with pytest.raises(ValueError, match="not the frozen neuro-fmri test split"):
        score_files("neuro-fmri", refs_path, responses)


def test_load_rejects_duplicate_subject_id(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    refs_path = tmp_path / "dup.jsonl"
    records: list[dict[str, object]] = [
        {"eval_id": "neuro-fmri:NYU_0050954_a", "subject_id": "50954", "site_id": "NYU", "label": "TC", "summary": {}},
        {"eval_id": "neuro-fmri:NYU_0050954_b", "subject_id": "50954", "site_id": "NYU", "label": "TC", "summary": {}},
    ]
    digest = _write_refs(refs_path, records)
    monkeypatch.setattr(neuro_fmri, "TEST_ROWS", 2)
    monkeypatch.setattr(neuro_fmri, "REFERENCES_SHA256", digest)
    with pytest.raises(ValueError, match="duplicate subject_id"):
        neuro_fmri.load_neuro_fmri(refs_path)
