import hashlib
import json
from pathlib import Path

import pytest

from evalkit.datasets import audio_beans
from evalkit.score import score_files


def _ref(idx: int, labels: tuple[str, ...]) -> audio_beans.BioacousticReference:
    rec = "Recording_1_Segment_30"
    return audio_beans.BioacousticReference(
        f"audio-beans:{rec}:w{idx:03d}", rec, idx * 2.0, (idx + 1) * 2.0, labels, {},
    )


def test_score_multilabel_bioacoustics() -> None:
    references = [
        _ref(0, ("EATO", "NOCA")),
        _ref(1, ("EATO",)),
        _ref(2, ()),
        _ref(3, ("WOTH",)),
        _ref(4, ()),
    ]
    metrics, rows = audio_beans.AudioBeans().score_items(references, {
        "audio-beans:Recording_1_Segment_30:w000": {"content": "trill + whistle</think><answer>noca, EATO</answer>"},
        "audio-beans:Recording_1_Segment_30:w001": {"content": "```text\nEATO, WOTH\n```"},
        "audio-beans:Recording_1_Segment_30:w002": {"content": "<answer>NONE</answer>"},
        "audio-beans:Recording_1_Segment_30:w003": {"content": "<answer>WOTH or EATO</answer>"},
        # w004 missing -> must NOT get exact_match credit even though reference is empty
    })
    assert [row["prediction"] for row in rows] == [["EATO", "NOCA"], ["EATO", "WOTH"], [], None, None]
    assert [row["exact_match"] for row in rows] == [True, False, True, False, False]
    assert metrics["metric"] == "Macro-F1"
    assert metrics["exact_match"] == pytest.approx(2 / 5)
    assert metrics["invalid"] == 1
    assert metrics["missing"] == 1
    assert metrics["per_class"]["EATO"]["f1"] == pytest.approx(1.0)
    assert metrics["per_class"]["NOCA"]["f1"] == pytest.approx(1.0)
    assert metrics["per_class"]["WOTH"]["f1"] == pytest.approx(0.0)
    assert metrics["score"] == metrics["macro_f1"] == pytest.approx(2 / 3)
    assert metrics["micro_f1"] == pytest.approx(2 * 3 / (4 + 4))


def _write_refs(path: Path, records: list[dict[str, object]]) -> str:
    path.write_text("\n".join(json.dumps(row) for row in records) + "\n", encoding="utf-8")
    payload = [
        (
            row["eval_id"],
            row["recording_id"],
            round(float(row["start_sec"]), 3),  # type: ignore[arg-type]
            round(float(row["end_sec"]), 3),  # type: ignore[arg-type]
            row["labels"],
        )
        for row in records
    ]
    return hashlib.sha256(json.dumps(payload, separators=(",", ":")).encode("utf-8")).hexdigest()


def test_load_and_score_frozen_references(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    records: list[dict[str, object]] = [
        {
            "eval_id": "audio-beans:Recording_1_Segment_30:w000",
            "recording_id": "Recording_1_Segment_30",
            "start_sec": 0.0,
            "end_sec": 2.0,
            "labels": ["EATO", "NOCA"],
            "summary": {"rms_db": -28.4},
        },
        {
            "eval_id": "audio-beans:Recording_4_Segment_26:w149",
            "recording_id": "Recording_4_Segment_26",
            "start_sec": 298.0,
            "end_sec": 300.0,
            "labels": [],
            "summary": {"rms_db": -45.2},
        },
    ]
    refs_path = tmp_path / "refs.jsonl"
    digest = _write_refs(refs_path, records)
    monkeypatch.setattr(audio_beans, "TEST_ROWS", 2)
    monkeypatch.setattr(audio_beans, "REFERENCES_SHA256", digest)

    loaded = audio_beans.load_audio_beans(refs_path)
    assert [ref.labels for ref in loaded] == [("EATO", "NOCA"), ()]

    responses = tmp_path / "responses.jsonl"
    rec0 = {"eval_id": "audio-beans:Recording_1_Segment_30:w000", "content": "<answer>EATO, NOCA</answer>"}
    rec1 = {"eval_id": "audio-beans:Recording_4_Segment_26:w149", "content": "<answer>NONE</answer>"}
    rec2 = {"eval_id": "audio-beans:unknown", "content": "<answer>EATO</answer>"}
    responses.write_text("\n".join(json.dumps(r) for r in (rec0, rec1, rec2)) + "\n", encoding="utf-8")
    result = score_files("audio-beans", refs_path, responses)
    assert result["summary"]["score"] == pytest.approx(1.0)
    assert result["summary"]["exact_match"] == pytest.approx(1.0)
    assert result["summary"]["responses"]["unexpected_ids"] == 1

    # Tampered labels fail digest verification.
    records[0]["labels"] = ["EATO"]
    _write_refs(refs_path, records)
    with pytest.raises(ValueError, match="not the frozen audio-beans test split"):
        score_files("audio-beans", refs_path, responses)


def test_load_rejects_non_holdout_recording(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    refs_path = tmp_path / "leak.jsonl"
    digest = _write_refs(refs_path, [{
        "eval_id": "audio-beans:Recording_1_Segment_01:w000",
        "recording_id": "Recording_1_Segment_01",
        "start_sec": 0.0,
        "end_sec": 2.0,
        "labels": ["EATO"],
        "summary": {},
    }])
    monkeypatch.setattr(audio_beans, "TEST_ROWS", 1)
    monkeypatch.setattr(audio_beans, "REFERENCES_SHA256", digest)
    with pytest.raises(ValueError, match="outside frozen recording-disjoint holdout"):
        audio_beans.load_audio_beans(refs_path)
