import hashlib
import json
from pathlib import Path

import pytest

from evalkit.datasets import pde_well
from evalkit.score import score_files


def test_score_pde_cooling_regimes() -> None:
    references = [
        pde_well.PdeClipReference(
            f"pde-well:test:tcool_{label}:traj00:t{idx:03d}",
            f"test:tcool_{label}:traj00",
            idx,
            (idx, idx + 2, idx + 4, idx + 6),
            label,
            float(label),
            {},
        )
        for idx, label in enumerate(("0.03", "0.03", "0.10", "0.10", "1.00", "3.16"))
    ]
    metrics, rows = pde_well.PdeWell().score_items(references, {
        "pde-well:test:tcool_0.03:traj00:t000": {"content": "fast cooling</think><answer>0.03</answer>"},
        "pde-well:test:tcool_0.03:traj00:t001": {"content": "<answer>0.10</answer>"},
        "pde-well:test:tcool_0.10:traj00:t002": {"content": "0.1"},
        "pde-well:test:tcool_0.10:traj00:t003": {"content": "0.10", "status": "truncated"},
        "pde-well:test:tcool_1.00:traj00:t004": {"content": "```text\n1\n```"},
    })
    assert [row["prediction"] for row in rows] == ["0.03", "0.10", "0.10", None, "1.00", None]
    assert metrics["accuracy"] == pytest.approx(3 / 6)
    assert metrics["metric"] == "Macro-F1"
    assert metrics["invalid"] == 2
    assert metrics["missing"] == 1
    assert metrics["per_class"]["0.03"]["f1"] == pytest.approx(2 / 3)
    assert metrics["per_class"]["0.10"]["f1"] == pytest.approx(2 / 4)
    assert metrics["per_class"]["1.00"]["f1"] == 1.0
    assert metrics["per_class"]["3.16"]["f1"] == 0.0
    assert metrics["score"] == metrics["macro_f1"] == pytest.approx((2 / 3 + 0.5 + 1.0 + 0.0) / 4)
    assert metrics["log10_mae"] is not None and metrics["log10_mae"] > 0.0


def _write_refs(path: Path, records: list[dict[str, object]]) -> str:
    path.write_text("\n".join(json.dumps(row) for row in records) + "\n", encoding="utf-8")
    pairs = [[row["eval_id"], row["trajectory_id"], row["t_start"], row["label"]] for row in records]
    return hashlib.sha256(json.dumps(pairs, separators=(",", ":")).encode()).hexdigest()


def test_load_and_score_frozen_references(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    records: list[dict[str, object]] = [
        {
            "eval_id": "pde-well:test:tcool_0.03:traj00:t000",
            "split": "test",
            "trajectory_id": "test:tcool_0.03:traj00",
            "t_start": 0,
            "frame_indices": [0, 2, 4, 6],
            "label": "0.03",
            "tcool": 0.03,
            "summary": {"rho_mean": 34.0},
        },
        {
            "eval_id": "pde-well:test:tcool_3.16:traj00:t010",
            "split": "test",
            "trajectory_id": "test:tcool_3.16:traj00",
            "t_start": 10,
            "frame_indices": [10, 12, 14, 16],
            "label": "3.16",
            "tcool": 3.16,
            "summary": {"rho_mean": 35.1},
        },
    ]
    refs_path = tmp_path / "refs.jsonl"
    digest = _write_refs(refs_path, records)
    monkeypatch.setattr(pde_well, "TEST_ROWS", 2)
    monkeypatch.setattr(pde_well, "REFERENCES_SHA256", digest)

    loaded = pde_well.load_pde_well(refs_path)
    assert [ref.label for ref in loaded] == ["0.03", "3.16"]

    responses = tmp_path / "responses.jsonl"
    responses.write_text(
        "\n".join([
            json.dumps({"eval_id": "pde-well:test:tcool_0.03:traj00:t000", "content": "<answer>0.03</answer>"}),
            json.dumps({"eval_id": "pde-well:unknown", "content": "<answer>3.16</answer>"}),
        ]) + "\n",
        encoding="utf-8",
    )
    result = score_files("pde-well", refs_path, responses)
    assert result["summary"]["score"] == 0.5
    assert result["summary"]["responses"]["unexpected_ids"] == 1
    responded = score_files("pde-well", refs_path, responses, only_responded=True)
    assert responded["summary"]["score"] == 1.0

    # Tampered digest fails verification.
    records[0]["label"] = "0.06"
    records[0]["tcool"] = 0.06
    _write_refs(refs_path, records)
    with pytest.raises(ValueError, match="not the frozen pde-well test split"):
        score_files("pde-well", refs_path, responses)


def test_load_rejects_non_test_split(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    refs_path = tmp_path / "leak.jsonl"
    digest = _write_refs(refs_path, [{
        "eval_id": "pde-well:train:tcool_0.03:traj00:t000",
        "split": "train",
        "trajectory_id": "train:tcool_0.03:traj00",
        "t_start": 0,
        "frame_indices": [0, 2, 4, 6],
        "label": "0.03",
        "tcool": 0.03,
        "summary": {},
    }])
    monkeypatch.setattr(pde_well, "TEST_ROWS", 1)
    monkeypatch.setattr(pde_well, "REFERENCES_SHA256", digest)
    with pytest.raises(ValueError, match="non-test split"):
        pde_well.load_pde_well(refs_path)


def test_load_rejects_nan_tcool(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    refs_path = tmp_path / "nan.jsonl"
    row = {
        "eval_id": "pde-well:test:tcool_0.03:traj00:t000",
        "split": "test",
        "trajectory_id": "test:tcool_0.03:traj00",
        "t_start": 0,
        "frame_indices": [0, 2, 4, 6],
        "label": "0.03",
        "tcool": float("nan"),
        "summary": {},
    }
    digest = _write_refs(refs_path, [row])
    monkeypatch.setattr(pde_well, "TEST_ROWS", 1)
    monkeypatch.setattr(pde_well, "REFERENCES_SHA256", digest)
    with pytest.raises(ValueError, match="invalid label/tcool"):
        pde_well.load_pde_well(refs_path)
