import json
from pathlib import Path

import pytest

from evalkit.datasets import hep_jetclass as hjc
from evalkit.score import score_files


def test_parse_and_score_discrete_and_auc() -> None:
    references = [
        hjc.JetReference("jetclass2:test:QCD_0350:0", "QCD", 187, "QCD_0350.parquet"),
        hjc.JetReference("jetclass2:test:Res2P_0250:1", "Res2P_bb_cc", 0, "Res2P_0250.parquet"),
        hjc.JetReference("jetclass2:test:Res34P_1075:2", "Res34P_4q_g", 15, "Res34P_1075.parquet"),
        hjc.JetReference("jetclass2:test:Res34P_1075:3", "Res34P_semilep", 131, "Res34P_1075.parquet"),
    ]
    metrics, rows = hjc.HepJetClass().score_items(
        references,
        {
            "jetclass2:test:QCD_0350:0": {"content": "diffuse radiation</think><answer>qcd</answer>"},
            "jetclass2:test:Res2P_0250:1": {"content": "<answer>Res2P_bb_cc</answer>"},
            "jetclass2:test:Res34P_1075:2": {"content": "Res34P_4q_g", "status": "truncated"},
        },
    )
    assert [row["prediction"] for row in rows] == ["QCD", "Res2P_bb_cc", None, None]
    assert [row["correct"] for row in rows] == [True, True, False, False]
    assert metrics["metric"] == "Macro-F1"
    assert metrics["accuracy"] == pytest.approx(0.5)
    assert metrics["macro_f1"] == pytest.approx(0.5)
    assert metrics["macro_ovr_auc"] is None
    assert metrics["invalid"] == 2
    assert metrics["missing"] == 1

    def _one_hot(target: str) -> dict[str, float]:
        return {cls: (0.9 if cls == target else 0.01) for cls in hjc.CLASSES}

    prob_preds = {
        ref.eval_id: {"content": f"<answer>{ref.label}</answer>", "probs": _one_hot(ref.label)}
        for ref in references
    }
    prob_metrics, _ = hjc.HepJetClass().score_items(references, prob_preds)
    assert prob_metrics["macro_f1"] == pytest.approx(1.0)
    assert prob_metrics["accuracy"] == pytest.approx(1.0)
    assert prob_metrics["macro_ovr_auc"] == pytest.approx(1.0)


def test_load_and_score_files_roundtrip(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    rows = [
        {"eval_id": "jetclass2:test:QCD_0350:10", "label": "QCD", "jet_label": 187, "shard": "QCD_0350.parquet"},
        {
            "eval_id": "jetclass2:test:Res2P_0250:20",
            "label": "Res2P_ll",
            "jet_label": 10,
            "shard": "Res2P_0250.parquet",
        },
    ]
    refs_path = tmp_path / "refs.jsonl"
    refs_path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    loaded = hjc.load_hep_jetclass(refs_path, verify=False)
    digest = hjc.references_digest(loaded)
    monkeypatch.setattr(hjc, "TEST_ROWS", 2)
    monkeypatch.setattr(hjc, "REFERENCES_SHA256", digest)

    responses = tmp_path / "responses.jsonl"
    responses.write_text(
        "\n".join(
            [
                json.dumps({"eval_id": "jetclass2:test:QCD_0350:10", "content": "<answer>QCD</answer>"}),
                json.dumps({"eval_id": "jetclass2:test:Res2P_0250:20", "content": "<answer>QCD</answer>"}),
                json.dumps({"eval_id": "jetclass2:test:unexpected:99", "content": "<answer>QCD</answer>"}),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    result = score_files("hep-jetclass", refs_path, responses)
    assert result["summary"]["accuracy"] == pytest.approx(0.5)
    assert result["summary"]["score"] == pytest.approx(1.0 / 3.0)
    assert result["summary"]["responses"]["unexpected_ids"] == 1
    assert result["summary"]["protocol"] == "jetclass2-10class-v1"

    rows[0]["label"] = "Res2P_gg"
    refs_path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="not the frozen hep-jetclass test split"):
        score_files("hep-jetclass", refs_path, responses)
