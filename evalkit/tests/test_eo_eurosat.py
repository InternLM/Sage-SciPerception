import hashlib
import json
from pathlib import Path

import pytest

from evalkit.datasets import eo_eurosat
from evalkit.score import score_files


def test_score_eo_eurosat_scenes() -> None:
    references = [
        eo_eurosat.SceneReference(
            f"eo-eurosat:{label}_{idx}",
            f"{label}_{idx}",
            label,
            "test",
            "EPSG:32632",
            10.5 + idx * 0.1,
            48.2,
            {},
        )
        for idx, label in enumerate(
            ("Forest", "Forest", "AnnualCrop", "AnnualCrop", "SeaLake", "Industrial")
        )
    ]
    metrics, rows = eo_eurosat.EoEurosat().score_items(references, {
        "eo-eurosat:Forest_0": {"content": "high ndvi</think><answer>forest</answer>"},
        "eo-eurosat:Forest_1": {"content": "AnnualCrop"},
        "eo-eurosat:AnnualCrop_2": {"content": "AnnualCrop", "status": "truncated"},
        "eo-eurosat:AnnualCrop_3": {"content": "Forest or AnnualCrop"},
        "eo-eurosat:SeaLake_4": {"content": "```text\nsealake\n```"},
    })
    assert [row["prediction"] for row in rows] == ["Forest", "AnnualCrop", None, None, "SeaLake", None]
    assert metrics["accuracy"] == pytest.approx(2 / 6)
    assert metrics["metric"] == "Macro-F1"
    assert metrics["invalid"] == 3
    assert metrics["missing"] == 1
    assert metrics["per_class"]["Forest"]["f1"] == pytest.approx(2 / 3)
    assert metrics["per_class"]["AnnualCrop"]["f1"] == 0.0
    assert metrics["per_class"]["SeaLake"]["f1"] == 1.0
    assert metrics["per_class"]["Industrial"]["f1"] == 0.0
    assert metrics["score"] == metrics["macro_f1"] == pytest.approx((2 / 3 + 0.0 + 1.0 + 0.0) / 4)


def _write_refs(path: Path, records: list[dict[str, object]]) -> str:
    path.write_text("\n".join(json.dumps(row) for row in records) + "\n", encoding="utf-8")
    triples = [(row["eval_id"], row["scene_id"], row["label"]) for row in records]
    return hashlib.sha256(json.dumps(triples, separators=(",", ":")).encode()).hexdigest()


def test_load_and_score_frozen_references(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    records: list[dict[str, object]] = [
        {
            "eval_id": "eo-eurosat:Forest_10",
            "scene_id": "Forest_10",
            "label": "Forest",
            "split": "test",
            "crs": "EPSG:32632",
            "lon": 21.2,
            "lat": 48.1,
            "summary": {"ndvi_mean": 0.72},
        },
        {
            "eval_id": "eo-eurosat:River_22",
            "scene_id": "River_22",
            "label": "River",
            "split": "test",
            "crs": "EPSG:32632",
            "lon": 24.4,
            "lat": 48.3,
            "summary": {"ndwi_mean": 0.45},
        },
    ]
    refs_path = tmp_path / "refs.jsonl"
    digest = _write_refs(refs_path, records)
    monkeypatch.setattr(eo_eurosat, "TEST_ROWS", 2)
    monkeypatch.setattr(eo_eurosat, "REFERENCES_SHA256", digest)

    loaded = eo_eurosat.load_eo_eurosat(refs_path)
    assert [ref.label for ref in loaded] == ["Forest", "River"]

    responses = tmp_path / "responses.jsonl"
    responses.write_text(
        "\n".join([
            json.dumps({"eval_id": "eo-eurosat:Forest_10", "content": "<answer>Forest</answer>"}),
            json.dumps({"eval_id": "eo-eurosat:unknown", "content": "<answer>River</answer>"}),
        ]) + "\n",
        encoding="utf-8",
    )
    result = score_files("eo-eurosat", refs_path, responses)
    assert result["summary"]["score"] == 0.5
    assert result["summary"]["responses"]["unexpected_ids"] == 1
    responded = score_files("eo-eurosat", refs_path, responses, only_responded=True)
    assert responded["summary"]["score"] == 1.0

    # Tampered digest fails verification.
    records[0]["label"] = "River"
    _write_refs(refs_path, records)
    with pytest.raises(ValueError, match="not the frozen eo-eurosat test split"):
        score_files("eo-eurosat", refs_path, responses)


def test_load_rejects_non_test_split(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    refs_path = tmp_path / "leak.jsonl"
    digest = _write_refs(refs_path, [{
        "eval_id": "eo-eurosat:Forest_1",
        "scene_id": "Forest_1",
        "label": "Forest",
        "split": "train",
        "crs": "EPSG:32632",
        "lon": 9.1,
        "lat": 47.5,
        "summary": {},
    }])
    monkeypatch.setattr(eo_eurosat, "TEST_ROWS", 1)
    monkeypatch.setattr(eo_eurosat, "REFERENCES_SHA256", digest)
    with pytest.raises(ValueError, match="not frozen test split"):
        eo_eurosat.load_eo_eurosat(refs_path)


def test_load_rejects_western_longitude(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    refs_path = tmp_path / "west_leak.jsonl"
    digest = _write_refs(refs_path, [{
        "eval_id": "eo-eurosat:Forest_2",
        "scene_id": "Forest_2",
        "label": "Forest",
        "split": "test",
        "crs": "EPSG:32632",
        "lon": 10.2,
        "lat": 47.5,
        "summary": {},
    }])
    monkeypatch.setattr(eo_eurosat, "TEST_ROWS", 1)
    monkeypatch.setattr(eo_eurosat, "REFERENCES_SHA256", digest)
    with pytest.raises(ValueError, match="below frozen eastern test boundary"):
        eo_eurosat.load_eo_eurosat(refs_path)
