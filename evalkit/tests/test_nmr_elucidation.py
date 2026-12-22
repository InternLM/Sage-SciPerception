"""Alberts NMR elucidation protocol, reference verification and scoring tests."""

import json
from pathlib import Path
import subprocess
import sys

import pytest

from evalkit.cli import main
from evalkit.datasets import DATASETS
from evalkit.datasets import nmr_elucidation as nmr
from evalkit.datasets.nmr_elucidation import NmrElucidation, Reference, evaluation_id
from evalkit.datasets.qm9s.scoring import select_solver


def write_references(path: Path) -> list[Reference]:
    refs = [
        Reference(evaluation_id(42), "CCO", "C2H6O", 42),
        Reference(evaluation_id(108), "c1ccccc1", "C6H6", 108),
    ]
    path.write_text(
        "".join(
            json.dumps(
                {
                    "eval_id": ref.eval_id,
                    "protocol": nmr.SCORING_PROTOCOL,
                    "source_index": ref.source_index,
                    "formula": ref.formula,
                    "reference": {"row": ref.source_index, "smiles": ref.smiles, "formula": ref.formula},
                }
            )
            + "\n"
            for ref in refs
        ),
        encoding="utf-8",
    )
    return refs


def test_registration_and_reference_protocol(tmp_path: Path) -> None:
    dataset = DATASETS["nmr-elucidation"]
    assert isinstance(dataset, NmrElucidation)
    assert dataset.protocol == "alberts-nmr-v1"
    path = tmp_path / "refs.jsonl"
    refs = write_references(path)
    assert nmr.load_nmr_elucidation(path, verify=False) == refs
    assert nmr.references_digest(refs) == nmr.references_digest(refs[::-1])
    with pytest.raises(ValueError, match="not the frozen Alberts NMR test set"):
        dataset.load(path)
    path.write_text(path.read_text(encoding="utf-8") * 2, encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate evaluation IDs"):
        nmr.load_nmr_elucidation(path, verify=False)


def test_rejects_mismatched_eval_id_or_protocol(tmp_path: Path) -> None:
    path = tmp_path / "bad.jsonl"
    bad_row = {
        "eval_id": "alberts-nmr-000001",
        "protocol": "alberts-nmr-v1",
        "reference": {"row": 2, "smiles": "CCO"},
    }
    path.write_text(json.dumps(bad_row) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="expected an alberts-nmr-v1 NMR reference row"):
        nmr.load_nmr_elucidation(path, verify=False)


def test_import_does_not_load_chemistry() -> None:
    code = (
        "import sys; from evalkit.datasets import DATASETS; "
        "assert 'nmr-elucidation' in DATASETS; "
        "assert not {'rdkit', 'myopic_mces', 'pulp', 'h5py', 'torch'}.intersection(sys.modules)"
    )
    subprocess.run([sys.executable, "-c", code], check=True, capture_output=True)


def test_score_dispatch_without_chemistry_deps(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    references = tmp_path / "refs.jsonl"
    refs = write_references(references)
    monkeypatch.setattr(nmr, "EVAL_ROWS", len(refs))
    monkeypatch.setattr(nmr, "REFERENCES_SHA256", nmr.references_digest(refs))

    def fake_score_rows(items: object, workers: int) -> tuple[dict[str, object], list[dict[str, object]]]:
        overall = {"n": 2, "parsed": 1, "acc@1": 50.0, "tanimoto_morgan": 0.5, "mces": 3.0}
        rows = [
            {"eval_id": refs[0].eval_id, "valid": True, "exact": True, "mces": 0.0, "status": "ok"},
            {"eval_id": refs[1].eval_id, "valid": False, "exact": False, "mces": 6.0, "status": "missing"},
        ]
        metrics = {
            "overall": overall,
            "by_task": {"allspectra": overall},
            "statuses": {"ok": 1, "missing": 1},
            "complete": False,
        }
        return metrics, rows

    monkeypatch.setattr(nmr, "score_rows", fake_score_rows)
    responses = tmp_path / "responses.jsonl"
    rec = {"eval_id": refs[0].eval_id, "status": "ok", "content": "<answer>CCO</answer>"}
    responses.write_text(json.dumps(rec) + "\n", encoding="utf-8")
    out = tmp_path / "score"
    main(["score", "--task", "nmr-elucidation", "--references", str(references), "--responses", str(responses),
          "--out-dir", str(out), "--format", "markdown"])
    stdout = capsys.readouterr().out
    assert "| `nmr-elucidation` | `alberts-nmr-v1` | Acc@1 | 50.0000 | full frozen test set |" in stdout
    summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    assert summary["acc@1"] == 50.0 and summary["tanimoto_morgan"] == 0.5 and summary["mces"] == 3.0
    scored = [json.loads(line) for line in (out / "scores.jsonl").read_text(encoding="utf-8").splitlines()]
    assert [row["task_type"] for row in scored] == ["nmr-1h-13c", "nmr-1h-13c"]


def test_real_rdkit_mces_scoring_when_available(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    pytest.importorskip("rdkit")
    pytest.importorskip("pulp")
    pytest.importorskip("myopic_mces")
    select_solver()
    references = tmp_path / "refs.jsonl"
    refs = write_references(references)
    monkeypatch.setattr(nmr, "EVAL_ROWS", len(refs))
    monkeypatch.setattr(nmr, "REFERENCES_SHA256", nmr.references_digest(refs))
    responses = tmp_path / "responses.jsonl"
    responses.write_text(
        json.dumps({"eval_id": refs[0].eval_id, "status": "ok", "content": "<answer>OCC</answer>"}) + "\n"
        + json.dumps({"eval_id": refs[1].eval_id, "status": "ok", "content": "<answer>C1=CC=CC=C1</answer>"}) + "\n",
        encoding="utf-8",
    )
    main(["score", "--task", "nmr-elucidation", "--references", str(references), "--responses", str(responses)])
    summary = json.loads(capsys.readouterr().out)
    assert summary["complete"] is True
    assert summary["acc@1"] == 100.0
    assert summary["tanimoto_morgan"] == 1.0
    assert summary["mces"] == 0.0
