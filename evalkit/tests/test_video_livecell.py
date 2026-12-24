import hashlib
import json
from pathlib import Path

import pytest

from evalkit.datasets import video_livecell
from evalkit.score import score_files


def test_score_cell_line_classes() -> None:
    references = [
        video_livecell.ClipReference(f"livecell:seq:{index}", label)
        for index, label in enumerate(
            (
                "A172",
                "A172",
                "Huh7",
                "Huh7",
                "SkBr3",
                "SkBr3",
            )
        )
    ]
    metrics, rows = video_livecell.VideoLiveCell().score_items(
        references,
        {
            "livecell:seq:0": {"content": "elongated motile cells</think><answer>a172</answer>"},
            "livecell:seq:1": {"content": "Huh7"},
            "livecell:seq:2": {"content": "Huh7", "status": "truncated"},
            "livecell:seq:3": {"content": "Huh7 or MCF7"},
            "livecell:seq:4": {"content": "```text\nSKBR3\n```"},
        },
    )
    assert [row["prediction"] for row in rows] == [
        "A172",
        "Huh7",
        None,
        None,
        "SkBr3",
        None,
    ]
    assert metrics["accuracy"] == 2 / 6
    assert metrics["metric"] == "Macro-F1"
    assert metrics["score"] == metrics["macro_f1"] == pytest.approx(4 / 9)
    assert metrics["invalid"] == 3
    assert metrics["missing"] == 1
    assert metrics["per_class"]["Huh7"] == {"support": 2, "tp": 0, "fp": 1, "fn": 2, "f1": 0.0}


@pytest.fixture
def frozen_refs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    records = [
        {
            "eval_id": "livecell:A172:C7:loc1:c1:t00",
            "cell_type": "A172",
            "well": "C7",
            "sequence_id": "A172:C7:loc1:c1",
            "num_frames": 8,
        },
        {
            "eval_id": "livecell:Huh7:A12:loc1:c1:t00",
            "cell_type": "Huh7",
            "well": "A12",
            "sequence_id": "Huh7:A12:loc1:c1",
            "num_frames": 8,
        },
    ]
    pairs = [(r["eval_id"], r["cell_type"]) for r in records]
    digest = hashlib.sha256(json.dumps(pairs, separators=(",", ":")).encode()).hexdigest()
    monkeypatch.setattr(video_livecell, "TEST_ROWS", 2)
    monkeypatch.setattr(video_livecell, "REFERENCES_SHA256", digest)
    path = tmp_path / "test_references.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in records), encoding="utf-8")
    return path


def test_score_files_loads_frozen_video_livecell(frozen_refs: Path) -> None:
    loaded = video_livecell.load_video_livecell(frozen_refs)
    assert [(r.eval_id, r.label) for r in loaded] == [
        ("livecell:A172:C7:loc1:c1:t00", "A172"),
        ("livecell:Huh7:A12:loc1:c1:t00", "Huh7"),
    ]
    responses = frozen_refs.with_name("responses.jsonl")
    records = [
        {"eval_id": "livecell:A172:C7:loc1:c1:t00", "content": "<answer>A172</answer>"},
        {"eval_id": "livecell:unknown", "content": "Huh7"},
    ]
    responses.write_text("\n".join(map(json.dumps, records)), encoding="utf-8")

    result = score_files("video-livecell", frozen_refs, responses)
    assert [row["eval_id"] for row in result["rows"]] == [
        "livecell:A172:C7:loc1:c1:t00",
        "livecell:Huh7:A12:loc1:c1:t00",
    ]
    assert result["summary"]["responses"]["unexpected_ids"] == 1
    assert result["summary"]["score"] == 0.5
    assert result["summary"]["accuracy"] == 0.5

    responded = score_files("video-livecell", frozen_refs, responses, only_responded=True)
    assert responded["summary"]["score"] == 1.0
    assert [row["eval_id"] for row in responded["rows"]] == ["livecell:A172:C7:loc1:c1:t00"]

    tampered = frozen_refs.with_name("tampered.jsonl")
    tampered.write_text(frozen_refs.read_text(encoding="utf-8").replace("Huh7", "MCF7"), encoding="utf-8")
    with pytest.raises(ValueError, match="not the frozen LIVECell holdout split"):
        score_files("video-livecell", tampered, responses)


def test_load_rejects_bad_records(frozen_refs: Path) -> None:
    bad_label = frozen_refs.with_name("bad_label.jsonl")
    bad_label.write_text(
        json.dumps({"eval_id": "livecell:1", "cell_type": "UnknownLine", "num_frames": 8}) + "\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="unknown LIVECell cell_type label"):
        video_livecell.load_video_livecell(bad_label)

    dup = frozen_refs.with_name("dup.jsonl")
    line = json.dumps({"eval_id": "livecell:1", "cell_type": "Huh7", "num_frames": 8}) + "\n"
    dup.write_text(line + line, encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate eval_id"):
        video_livecell.load_video_livecell(dup)

    bad_frames = frozen_refs.with_name("bad_frames.jsonl")
    bad_frames.write_text(
        json.dumps({"eval_id": "livecell:1", "cell_type": "Huh7", "num_frames": 4}) + "\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="expected 8 frames per clip"):
        video_livecell.load_video_livecell(bad_frames)
