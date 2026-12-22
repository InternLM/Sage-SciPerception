"""QM9 3D HOMO-LUMO gap scoring, reference lock, and CLI tests."""

import hashlib
import json
from pathlib import Path

import pytest

from evalkit.cli import main
from evalkit.datasets import mol3d_qm9
from evalkit.datasets.mol3d_qm9 import GapReference, Mol3dQm9, load_mol3d_qm9, parse_gap, regression


@pytest.mark.parametrize(("content", "expected"), [
    ("6.85", 6.85),
    ('"6.85"', 6.85),
    ("<answer>9.1</answer></think><ANSWER>4.0</ANSWER><answer>6.125</answer>", 6.125),
    ('<answer>```json\n{"value": "5.5"}\n```</answer>', 5.5),
    ("", None),
    ("<answer>6.85 eV</answer>", None),
    ("<answer>NaN</answer>", None),
    ("1e400", None),
    ('{"value": true}', None),
    ('{"gap": 6.0}', None),
])
def test_parse_gap(content: str, expected: float | None) -> None:
    assert parse_gap(content) == expected


@pytest.fixture
def frozen_refs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    items: list[tuple[str, str, str, float]] = [
        ("qm9:gdb_1", "C", "IK1", 10.0),
        ("qm9:gdb_2", "N", "IK2", 8.0),
        ("qm9:gdb_3", "O", "IK3", 6.0),
        ("qm9:gdb_4", "CCO", "IK4", 4.0),
    ]
    path = tmp_path / "test_references.jsonl"
    rows = [
        {"eval_id": eid, "smiles": smi, "inchi_key": ik, "reference": val, "task_type": "homo_lumo_gap"}
        for eid, smi, ik, val in items
    ]
    path.write_text("\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8")
    pairs = [[eid, val] for eid, _, _, val in items]
    digest = hashlib.sha256(json.dumps(pairs, separators=(",", ":")).encode()).hexdigest()
    monkeypatch.setattr(mol3d_qm9, "TEST_ROWS", len(items))
    monkeypatch.setattr(mol3d_qm9, "REFERENCES_SHA256", digest)
    return path


def test_score_cli_mad_mae_and_latest_attempt(
    frozen_refs: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str],
) -> None:
    responses = tmp_path / "responses.jsonl"
    records = [
        {"eval_id": "qm9:gdb_1", "content": "<answer>9.0</answer>"},
        {"eval_id": "qm9:gdb_2", "content": "<answer>99.0</answer>"},
        {"eval_id": "qm9:gdb_2", "content": "<answer>8.0</answer>"},
        {"eval_id": "qm9:gdb_3", "content": "<answer>6.0</answer>", "status": "truncated"},
        {"eval_id": "qm9:extra", "content": "<answer>5.0</answer>"},
    ]
    responses.write_text("\n".join(json.dumps(row) for row in records) + "\n", encoding="utf-8")
    out = tmp_path / "score"
    main(["score", "--task", "mol3d-qm9", "--references", str(frozen_refs),
          "--responses", str(responses), "--out-dir", str(out)])
    summary = json.loads(capsys.readouterr().out)
    assert summary["protocol"] == "qm9-3d-gap-v1"
    assert summary["metric"] == "MAD/MAE"
    assert summary["n"] == 4
    assert summary["scored"] == 2
    assert summary["coverage"] == pytest.approx(0.5)
    assert summary["mae"] == pytest.approx(0.5)
    assert summary["mad"] == pytest.approx(1.0)
    assert summary["mad_mae"] == pytest.approx(2.0)
    assert summary["score"] == pytest.approx(2.0)
    assert summary["invalid"] == 1
    assert summary["missing"] == 1
    assert summary["responses"]["superseded_records"] == 1
    assert summary["responses"]["unexpected_ids"] == 1
    rows = [json.loads(line) for line in (out / "scores.jsonl").read_text(encoding="utf-8").splitlines()]
    assert [row["prediction"] for row in rows] == [9.0, 8.0, None, None]
    assert [row["status"] for row in rows] == ["ok", "ok", "truncated", "missing"]


def test_reference_lock_rejects_tampering(frozen_refs: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(mol3d_qm9, "REFERENCES_SHA256", "0" * 64)
    with pytest.raises(ValueError, match="not the frozen QM9 test split"):
        load_mol3d_qm9(frozen_refs)


def test_rejects_wrong_task_type(tmp_path: Path) -> None:
    refs = tmp_path / "bad.jsonl"
    refs.write_text('{"eval_id":"qm9:gdb_1","reference":6.0,"task_type":"dipole_moment"}\n', encoding="utf-8")
    with pytest.raises(ValueError, match="expected homo_lumo_gap"):
        Mol3dQm9().load(refs)


def test_degenerate_regression() -> None:
    assert regression(3, [])["mad_mae"] is None
    assert regression(2, [(5.0, 5.0), (5.0, 5.0)]) == {
        "n": 2, "scored": 2, "coverage": 1.0, "mae": 0.0, "rmse": 0.0, "r2": None, "mad": 0.0, "mad_mae": None,
    }


def test_score_items_direct() -> None:
    refs = [GapReference("qm9:gdb_1", 5.0), GapReference("qm9:gdb_2", 9.0)]
    metrics, _ = Mol3dQm9().score_items(refs, {
        "qm9:gdb_1": {"content": "5.5", "status": "ok"},
        "qm9:gdb_2": {"content": "<answer>8.5</answer>", "status": "ok"},
    })
    assert metrics["mae"] == pytest.approx(0.5)
    assert metrics["mad_mae"] == pytest.approx(4.0)
