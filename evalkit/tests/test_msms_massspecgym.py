import json
from pathlib import Path

import pytest

from evalkit.datasets import msms_massspecgym as msg
from evalkit.score import score_files


def _candidates(prefix: str) -> dict[str, str]:
    return {label: f"{prefix}{index}" for index, label in enumerate(msg.LABELS)}


def test_parse_and_score_choices() -> None:
    c0, c1, c2 = _candidates("C"), _candidates("N"), _candidates("O")
    references = [
        msg.MassSpecReference("massspecgym:MassSpecGymID0000001", "A", c0["A"], c0),
        msg.MassSpecReference("massspecgym:MassSpecGymID0000002", "C", c1["C"], c1),
        msg.MassSpecReference("massspecgym:MassSpecGymID0000003", "H", c2["H"], c2),
        msg.MassSpecReference("massspecgym:MassSpecGymID0000004", "B", c0["B"], c0),
        msg.MassSpecReference("massspecgym:MassSpecGymID0000005", "D", c1["D"], c1),
        msg.MassSpecReference("massspecgym:MassSpecGymID0000006", "E", c2["E"], c2),
    ]
    metrics, rows = msg.MsmsMassSpecGym().score_items(
        references,
        {
            "massspecgym:MassSpecGymID0000001": {"content": "check peaks</think><answer>a</answer>"},
            "massspecgym:MassSpecGymID0000002": {"content": "Option C)"},
            "massspecgym:MassSpecGymID0000003": {"content": f"<answer>{c2['H']}</answer>"},
            "massspecgym:MassSpecGymID0000004": {"content": "B", "status": "truncated"},
            "massspecgym:MassSpecGymID0000005": {"content": "either A or D"},
        },
    )
    assert [row["prediction"] for row in rows] == ["A", "C", "H", None, None, None]
    assert [row["correct"] for row in rows] == [True, True, True, False, False, False]
    assert metrics["metric"] == "Acc@1"
    assert metrics["score"] == metrics["accuracy"] == metrics["acc_at_1"] == pytest.approx(0.5)
    assert metrics["macro_f1"] == pytest.approx(0.5)
    assert metrics["invalid"] == 3
    assert metrics["missing"] == 1


def test_load_and_score_files_roundtrip(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    c0, c1 = _candidates("C"), _candidates("N")
    rows = [
        {"eval_id": "massspecgym:MassSpecGymID1", "answer": "A", "gold_smiles": c0["A"], "candidates": c0},
        {"eval_id": "massspecgym:MassSpecGymID2", "answer": "G", "gold_smiles": c1["G"], "candidates": c1},
    ]
    refs_path = tmp_path / "refs.jsonl"
    refs_path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    loaded = msg.load_massspecgym(refs_path, verify=False)
    digest = msg.references_digest(loaded)
    monkeypatch.setattr(msg, "TEST_ROWS", 2)
    monkeypatch.setattr(msg, "REFERENCES_SHA256", digest)

    responses = tmp_path / "responses.jsonl"
    responses.write_text(
        "\n".join(
            [
                json.dumps({"eval_id": "massspecgym:MassSpecGymID1", "content": "<answer>A</answer>"}),
                json.dumps({"eval_id": "massspecgym:MassSpecGymID2", "content": "<answer>B</answer>"}),
                json.dumps({"eval_id": "massspecgym:unexpected", "content": "<answer>A</answer>"}),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    result = score_files("msms-massspecgym", refs_path, responses)
    assert result["summary"]["score"] == pytest.approx(0.5)
    assert result["summary"]["responses"]["unexpected_ids"] == 1
    assert result["summary"]["protocol"] == "massspecgym-v1"

    rows[0]["answer"] = "B"
    rows[0]["gold_smiles"] = c0["B"]
    refs_path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="not the frozen MassSpecGym test split"):
        score_files("msms-massspecgym", refs_path, responses)
