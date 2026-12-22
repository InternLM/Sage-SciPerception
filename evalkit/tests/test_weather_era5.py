import hashlib
import json
from pathlib import Path

import pytest

from evalkit.datasets import weather_era5
from evalkit.score import score_files


def test_score_synoptic_regimes() -> None:
    references = [
        weather_era5.SynopticReference(
            f"weather-era5:2019-01-{8 + idx:02d}T00Z",
            f"2019-01-{8 + idx:02d}T00:00:00Z",
            f"2019-01-{11 + idx:02d}T00:00:00Z",
            label,
            {},
        )
        for idx, label in enumerate(
            ("NAO+", "NAO+", "NAO-", "NAO-", "Atlantic Ridge", "Scandinavian Blocking")
        )
    ]
    metrics, rows = weather_era5.WeatherEra5().score_items(references, {
        "weather-era5:2019-01-08T00Z": {"content": "ridge fading</think><answer>nao+</answer>"},
        "weather-era5:2019-01-09T00Z": {"content": "NAO-"},
        "weather-era5:2019-01-10T00Z": {"content": "NAO-", "status": "truncated"},
        "weather-era5:2019-01-11T00Z": {"content": "NAO+ or NAO-"},
        "weather-era5:2019-01-12T00Z": {"content": "```text\natlantic ridge\n```"},
    })
    assert [row["prediction"] for row in rows] == ["NAO+", "NAO-", None, None, "Atlantic Ridge", None]
    assert metrics["accuracy"] == pytest.approx(2 / 6)
    assert metrics["metric"] == "Macro-F1"
    assert metrics["invalid"] == 3
    assert metrics["missing"] == 1
    assert metrics["per_class"]["NAO+"]["f1"] == pytest.approx(2 / 3)
    assert metrics["per_class"]["NAO-"]["f1"] == 0.0
    assert metrics["per_class"]["Atlantic Ridge"]["f1"] == 1.0
    assert metrics["per_class"]["Scandinavian Blocking"]["f1"] == 0.0
    assert metrics["score"] == metrics["macro_f1"] == pytest.approx((2 / 3 + 0.0 + 1.0 + 0.0) / 4)


def _write_refs(path: Path, records: list[dict[str, object]]) -> str:
    path.write_text("\n".join(json.dumps(row) for row in records) + "\n", encoding="utf-8")
    pairs = [(row["eval_id"], row["init_time"], row["target_time"], row["label"]) for row in records]
    return hashlib.sha256(json.dumps(pairs, separators=(",", ":")).encode()).hexdigest()


def test_load_and_score_frozen_references(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    records: list[dict[str, object]] = [
        {
            "eval_id": "weather-era5:2019-01-08T00Z",
            "init_time": "2019-01-08T00:00:00Z",
            "target_time": "2019-01-11T00:00:00Z",
            "lead_hours": 72,
            "label": "NAO+",
            "summary": {"global_t2m_k": 285.1},
        },
        {
            "eval_id": "weather-era5:2020-07-15T12Z",
            "init_time": "2020-07-15T12:00:00Z",
            "target_time": "2020-07-18T12:00:00Z",
            "lead_hours": 72,
            "label": "Scandinavian Blocking",
            "summary": {"global_t2m_k": 289.4},
        },
    ]
    refs_path = tmp_path / "refs.jsonl"
    digest = _write_refs(refs_path, records)
    monkeypatch.setattr(weather_era5, "TEST_ROWS", 2)
    monkeypatch.setattr(weather_era5, "REFERENCES_SHA256", digest)

    loaded = weather_era5.load_weather_era5(refs_path)
    assert [ref.label for ref in loaded] == ["NAO+", "Scandinavian Blocking"]

    responses = tmp_path / "responses.jsonl"
    responses.write_text(
        "\n".join([
            json.dumps({"eval_id": "weather-era5:2019-01-08T00Z", "content": "<answer>NAO+</answer>"}),
            json.dumps({"eval_id": "weather-era5:unknown", "content": "<answer>NAO-</answer>"}),
        ]) + "\n",
        encoding="utf-8",
    )
    result = score_files("weather-era5", refs_path, responses)
    assert result["summary"]["score"] == 0.5
    assert result["summary"]["responses"]["unexpected_ids"] == 1
    responded = score_files("weather-era5", refs_path, responses, only_responded=True)
    assert responded["summary"]["score"] == 1.0

    # Tampered digest fails verification.
    records[0]["label"] = "NAO-"
    _write_refs(refs_path, records)
    with pytest.raises(ValueError, match="not the frozen weather-era5 test split"):
        score_files("weather-era5", refs_path, responses)


def test_load_rejects_non_test_year(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    refs_path = tmp_path / "leak.jsonl"
    digest = _write_refs(refs_path, [{
        "eval_id": "weather-era5:2018-06-01T00Z",
        "init_time": "2018-06-01T00:00:00Z",
        "target_time": "2018-06-04T00:00:00Z",
        "lead_hours": 72,
        "label": "NAO+",
        "summary": {},
    }])
    monkeypatch.setattr(weather_era5, "TEST_ROWS", 1)
    monkeypatch.setattr(weather_era5, "REFERENCES_SHA256", digest)
    with pytest.raises(ValueError, match="outside frozen test years"):
        weather_era5.load_weather_era5(refs_path)
