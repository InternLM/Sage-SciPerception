import hashlib
import json
from pathlib import Path

import pytest

from evalkit.datasets import DATASETS, sensor_pamap2
from evalkit.score import score_files


def test_registered_in_datasets() -> None:
    assert "sensor-pamap2" in DATASETS
    assert DATASETS["sensor-pamap2"].protocol == "pamap2-har-subject-disjoint-v1"


def test_score_pamap2_activities() -> None:
    references = [
        sensor_pamap2.SensorReference(
            f"sensor-pamap2:s105:{idx:05d}",
            105,
            10.0 + idx * 5.12,
            15.12 + idx * 5.12,
            label,
            {},
        )
        for idx, label in enumerate(
            ("walking", "walking", "running", "running", "Nordic walking", "rope jumping")
        )
    ]
    metrics, rows = sensor_pamap2.SensorPamap2().score_items(references, {
        "sensor-pamap2:s105:00000": {"content": "steady cadence</think><answer>WALKING</answer>"},
        "sensor-pamap2:s105:00001": {"content": "running"},
        "sensor-pamap2:s105:00002": {"content": "running", "status": "truncated"},
        "sensor-pamap2:s105:00003": {"content": "walking or running"},
        "sensor-pamap2:s105:00004": {"content": "```text\nnordic walking\n```"},
    })
    assert [row["prediction"] for row in rows] == ["walking", "running", None, None, "Nordic walking", None]
    assert metrics["accuracy"] == pytest.approx(2 / 6)
    assert metrics["metric"] == "Macro-F1"
    assert metrics["invalid"] == 3
    assert metrics["missing"] == 1
    assert metrics["per_class"]["walking"]["f1"] == pytest.approx(2 / 3)
    assert metrics["per_class"]["running"]["f1"] == 0.0
    assert metrics["per_class"]["Nordic walking"]["f1"] == 1.0
    assert metrics["per_class"]["rope jumping"]["f1"] == 0.0
    assert metrics["score"] == metrics["macro_f1"] == pytest.approx((2 / 3 + 0.0 + 1.0 + 0.0) / 4)


def _write_refs(path: Path, records: list[dict[str, object]]) -> str:
    path.write_text("\n".join(json.dumps(row) for row in records) + "\n", encoding="utf-8")
    pairs = [
        (row["eval_id"], row["subject_id"], round(float(row["start_time_s"]), 3), row["label"])  # type: ignore[arg-type]
        for row in records
    ]
    return hashlib.sha256(json.dumps(pairs, separators=(",", ":")).encode()).hexdigest()


def test_load_and_score_frozen_references(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    records: list[dict[str, object]] = [
        {
            "eval_id": "sensor-pamap2:s105:00000",
            "subject_id": 105,
            "start_time_s": 100.0,
            "end_time_s": 105.12,
            "window_samples": 512,
            "sample_rate_hz": 100,
            "label": "walking",
            "summary": {"hr_mean_bpm": 102.5},
        },
        {
            "eval_id": "sensor-pamap2:s106:00001",
            "subject_id": 106,
            "start_time_s": 210.5,
            "end_time_s": 215.62,
            "window_samples": 512,
            "sample_rate_hz": 100,
            "label": "ironing",
            "summary": {"hr_mean_bpm": 88.0},
        },
    ]
    refs_path = tmp_path / "refs.jsonl"
    digest = _write_refs(refs_path, records)
    monkeypatch.setattr(sensor_pamap2, "TEST_ROWS", 2)
    monkeypatch.setattr(sensor_pamap2, "REFERENCES_SHA256", digest)

    loaded = sensor_pamap2.load_sensor_pamap2(refs_path)
    assert [ref.label for ref in loaded] == ["walking", "ironing"]

    responses = tmp_path / "responses.jsonl"
    responses.write_text(
        "\n".join([
            json.dumps({"eval_id": "sensor-pamap2:s105:00000", "content": "<answer>walking</answer>"}),
            json.dumps({"eval_id": "sensor-pamap2:unknown", "content": "<answer>ironing</answer>"}),
        ]) + "\n",
        encoding="utf-8",
    )
    result = score_files("sensor-pamap2", refs_path, responses)
    assert result["summary"]["score"] == 0.5
    assert result["summary"]["responses"]["unexpected_ids"] == 1
    responded = score_files("sensor-pamap2", refs_path, responses, only_responded=True)
    assert responded["summary"]["score"] == 1.0

    # Tampered digest fails verification.
    records[0]["label"] = "running"
    _write_refs(refs_path, records)
    with pytest.raises(ValueError, match="not the frozen sensor-pamap2 test split"):
        score_files("sensor-pamap2", refs_path, responses)


def test_load_rejects_non_test_subject(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    refs_path = tmp_path / "leak.jsonl"
    digest = _write_refs(refs_path, [{
        "eval_id": "sensor-pamap2:s101:00000",
        "subject_id": 101,
        "start_time_s": 50.0,
        "end_time_s": 55.12,
        "window_samples": 512,
        "sample_rate_hz": 100,
        "label": "lying",
        "summary": {},
    }])
    monkeypatch.setattr(sensor_pamap2, "TEST_ROWS", 1)
    monkeypatch.setattr(sensor_pamap2, "REFERENCES_SHA256", digest)
    with pytest.raises(ValueError, match="outside frozen test subjects"):
        sensor_pamap2.load_sensor_pamap2(refs_path)
