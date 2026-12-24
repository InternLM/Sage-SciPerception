"""OC20 IS2RE OOD adsorption energy scoring, reference lock, and CLI tests."""

import hashlib
import json
from pathlib import Path

import pytest

from evalkit.cli import main
from evalkit.datasets import cat_oc20
from evalkit.datasets.cat_oc20 import (
    AdsorptionReference,
    CatOc20,
    load_cat_oc20,
    parse_energy,
    regression,
)


@pytest.mark.parametrize(("content", "expected"), [
    ("-1.52", -1.52),
    ('"-1.52"', -1.52),
    ("<answer>2.0</answer></think><ANSWER>-0.5</ANSWER><answer>-2.125</answer>", -2.125),
    ('<answer>```json\n{"value": "-0.75"}\n```</answer>', -0.75),
    ("", None),
    ("<answer>-1.52 eV</answer>", None),
    ("<answer>NaN</answer>", None),
    ("1e400", None),
    ('{"value": true}', None),
    ('{"energy": -1.0}', None),
])
def test_parse_energy(content: str, expected: float | None) -> None:
    assert parse_energy(content) == expected


@pytest.fixture
def frozen_refs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    items: list[tuple[str, str, str, str, str, float]] = [
        ("oc20:1001", "AlZr", "HNO2", "[0, 1, 1]", "val_ood_both", -4.0),
        ("oc20:1002", "Hf2ReRu", "CHO", "[2, 2, 1]", "val_ood_both", -2.0),
        ("oc20:1003", "Ni6SbTe2", "CHO", "[1, 0, 2]", "val_ood_cat", 0.0),
        ("oc20:1004", "Pt3Cu", "CO", "[1, 1, 1]", "val_ood_cat", 2.0),
    ]
    path = tmp_path / "test_references.jsonl"
    rows = [
        {
            "eval_id": eid,
            "catalyst_formula": cat,
            "adsorbate_formula": ads,
            "miller_index": miller,
            "ood_split": ood_split,
            "reference": val,
            "task_type": "adsorption_energy",
        }
        for eid, cat, ads, miller, ood_split, val in items
    ]
    path.write_text("\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8")
    pairs = [[eid, val] for eid, _, _, _, _, val in items]
    digest = hashlib.sha256(json.dumps(pairs, separators=(",", ":")).encode()).hexdigest()
    monkeypatch.setattr(cat_oc20, "TEST_ROWS", len(items))
    monkeypatch.setattr(cat_oc20, "REFERENCES_SHA256", digest)
    return path


def test_score_cli_mad_mae_and_ood_breakdown(
    frozen_refs: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str],
) -> None:
    responses = tmp_path / "responses.jsonl"
    records = [
        {"eval_id": "oc20:1001", "content": "<answer>-3.5</answer>"},
        {"eval_id": "oc20:1002", "content": "<answer>99.0</answer>"},
        {"eval_id": "oc20:1002", "content": "<answer>-2.0</answer>"},
        {"eval_id": "oc20:1003", "content": "<answer>0.0</answer>", "status": "truncated"},
        {"eval_id": "oc20:extra", "content": "<answer>-1.0</answer>"},
    ]
    responses.write_text("\n".join(json.dumps(row) for row in records) + "\n", encoding="utf-8")
    out = tmp_path / "score"
    main(["score", "--task", "cat-oc20", "--references", str(frozen_refs),
          "--responses", str(responses), "--out-dir", str(out)])
    summary = json.loads(capsys.readouterr().out)
    assert summary["protocol"] == "oc20-is2re-ood-v1"
    assert summary["metric"] == "MAD/MAE"
    assert summary["n"] == 4
    assert summary["scored"] == 2
    assert summary["coverage"] == pytest.approx(0.5)
    assert summary["mae"] == pytest.approx(0.25)
    assert summary["mad"] == pytest.approx(1.0)
    assert summary["mad_mae"] == pytest.approx(4.0)
    assert summary["score"] == pytest.approx(4.0)
    assert summary["invalid"] == 1
    assert summary["missing"] == 1
    assert summary["responses"]["superseded_records"] == 1
    assert summary["responses"]["unexpected_ids"] == 1
    assert summary["by_split"]["val_ood_both"]["mad_mae"] == pytest.approx(4.0)
    assert summary["by_split"]["val_ood_cat"]["scored"] == 0
    rows = [json.loads(line) for line in (out / "scores.jsonl").read_text(encoding="utf-8").splitlines()]
    assert [row["prediction"] for row in rows] == [-3.5, -2.0, None, None]
    assert [row["status"] for row in rows] == ["ok", "ok", "truncated", "missing"]


def test_reference_lock_rejects_tampering(frozen_refs: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(cat_oc20, "REFERENCES_SHA256", "0" * 64)
    with pytest.raises(ValueError, match="not the frozen OC20 test split"):
        load_cat_oc20(frozen_refs)


def test_rejects_wrong_task_type(tmp_path: Path) -> None:
    refs = tmp_path / "bad.jsonl"
    refs.write_text('{"eval_id":"oc20:1","reference":-1.0,"task_type":"formation_energy"}\n', encoding="utf-8")
    with pytest.raises(ValueError, match="expected adsorption_energy"):
        CatOc20().load(refs)


def test_degenerate_regression() -> None:
    assert regression(3, [])["mad_mae"] is None
    assert regression(2, [(-1.0, -1.0), (-1.0, -1.0)]) == {
        "n": 2, "scored": 2, "coverage": 1.0, "mae": 0.0, "rmse": 0.0, "r2": None, "mad": 0.0, "mad_mae": None,
    }


def test_score_items_direct() -> None:
    refs = [AdsorptionReference("oc20:1", -3.0), AdsorptionReference("oc20:2", 1.0)]
    metrics, _ = CatOc20().score_items(refs, {
        "oc20:1": {"content": "-2.5", "status": "ok"},
        "oc20:2": {"content": "<answer>0.5</answer>", "status": "ok"},
    })
    assert metrics["mae"] == pytest.approx(0.5)
    assert metrics["mad_mae"] == pytest.approx(4.0)
