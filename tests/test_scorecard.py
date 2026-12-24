"""Tests for community benchmark scorecards (`scip scorecard`) and EvalKit primary metric formatting."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from evalkit.cli import _format_markdown, primary_metric
from evalkit.datasets import DATASETS
from evalkit.datasets import hpancreas as hpancreas_ds
from scipkit import cli as scip_cli
from scipkit import scorecard

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_committed_scorecards_are_valid_and_render_cleanly() -> None:
    entries_dir = REPO_ROOT / "scorecards" / "entries"
    entries, errors = scorecard.validate_directory(entries_dir)
    assert not errors, f"Committed scorecards failed validation: {errors}"
    assert len(entries) >= 2

    rendered = scorecard.render_markdown(entries)
    assert "| Task | Protocol | Metric | Score | Model | Backbone | Encoder | Date | Link |" in rendered
    for entry in entries:
        assert f"`{entry['task']}`" in rendered
        assert f"`{entry['protocol']}`" in rendered


def test_primary_metric_covers_all_registered_datasets() -> None:
    sample_summaries = {
        "astro-desi": {"task": "astro-desi", "metric": "MAD/MAE", "score": 19.9371},
        "atom3d-psr": {"task": "atom3d-psr", "mean_spearman": 0.3536},
        "audio-beans": {"task": "audio-beans", "metric": "Macro-F1", "score": 0.3354},
        "beacon-ncrna": {"task": "beacon-ncrna", "metric": "Acc", "score": 0.9735},
        "cat-oc20": {"task": "cat-oc20", "metric": "MAD/MAE", "score": 2.5974},
        "em-uhcsdb": {"task": "em-uhcsdb", "metric": "Macro-F1", "score": 0.6138},
        "eo-eurosat": {"task": "eo-eurosat", "metric": "Macro-F1", "score": 0.9469},
        "epi-encode": {"task": "epi-encode", "metric": "Macro-F1", "score": 0.6263},
        "gue-splice": {"task": "gue-splice", "mcc": 0.8787},
        "hep-jetclass": {"task": "hep-jetclass", "metric": "Macro-F1", "score": 0.6697},
        "hpancreas": {"task": "hpancreas", "metric": "Macro-F1", "score": 0.7973},
        "llm4mat-jarvis": {"task": "llm4mat-jarvis", "mad_mae": 15.03},
        "med3d-ct": {"task": "med3d-ct", "metric": "Macro-F1", "score": 0.9005},
        "micro-bbbc021": {"task": "micro-bbbc021", "metric": "Macro-F1", "score": 0.6533},
        "mol-multispectra": {"task": "mol-multispectra", "metric": "InChIKey14@1", "score": 0.0708},
        "mol3d-qm9": {"task": "mol3d-qm9", "metric": "MAD/MAE", "score": 8.5756},
        "mpbind-ba1": {"task": "mpbind-ba1", "protein_mean_f1": 0.6112},
        "msms-massspecgym": {"task": "msms-massspecgym", "metric": "Acc@1", "score": 0.3608},
        "neuro-fmri": {"task": "neuro-fmri", "metric": "Macro-F1", "score": 0.5594},
        "nmr-elucidation": {"task": "nmr-elucidation", "metric": "Acc@1", "score": 56.75},
        "pde-well": {"task": "pde-well", "metric": "Macro-F1", "score": 0.7411},
        "qm9s-allspectra": {"task": "qm9s-allspectra", "overall": {"acc@1": 49.75}},
        "scits-neu06": {"task": "scits-neu06", "macro_f1": 0.7201},
        "scits-phu01": {"task": "scits-phu01", "macro_f1": 0.7153},
        "sensor-pamap2": {"task": "sensor-pamap2", "metric": "Macro-F1", "score": 0.8832},
        "simxrd-ol": {"task": "simxrd-ol", "accuracy": 0.636},
        "video-livecell": {"task": "video-livecell", "metric": "Macro-F1", "score": 1.0},
        "weather-era5": {"task": "weather-era5", "metric": "Macro-F1", "score": 0.7111},
        "wsi-pathology": {"task": "wsi-pathology", "metric": "Macro-F1", "score": 0.9077},
    }
    assert set(sample_summaries) == set(DATASETS)
    for task, summary in sample_summaries.items():
        metric, score = primary_metric(summary)
        assert metric
        assert isinstance(score, float)
        md = _format_markdown({**summary, "protocol": DATASETS[task].protocol, "scope": scorecard.FULL_SCOPE})
        assert f"`{task}`" in md
        assert metric in md
        assert f"{score:.4f}" in md


def test_scorecard_cli_end_to_end_from_eval_score(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    fake_refs = [
        hpancreas_ds.CellReference("hpancreas:cell-0", "alpha"),
        hpancreas_ds.CellReference("hpancreas:cell-1", "beta"),
    ]
    monkeypatch.setattr(hpancreas_ds, "load_hpancreas", lambda _path: list(fake_refs))
    ref_file = tmp_path / "demo_test.h5ad"
    ref_file.write_bytes(b"synthetic")
    responses = tmp_path / "responses.jsonl"
    responses.write_text(
        "\n".join(
            [
                json.dumps({"eval_id": "hpancreas:cell-0", "content": "<answer>alpha</answer>", "status": "ok"}),
                json.dumps({"eval_id": "hpancreas:cell-1", "content": "<answer>beta</answer>", "status": "ok"}),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    score_dir = tmp_path / "score"
    scip_cli.main(
        [
            "eval",
            "score",
            "--task",
            "hpancreas",
            "--references",
            str(ref_file),
            "--responses",
            str(responses),
            "--out-dir",
            str(score_dir),
            "--format",
            "markdown",
        ]
    )
    eval_md = capsys.readouterr().out
    assert "| `hpancreas` | `scgpt-hpancreas-v1` | Macro-F1 | 1.0000 | full frozen test set |" in eval_md

    entry_file = tmp_path / "entries" / "community-hpancreas.json"
    scip_cli.main(
        [
            "scorecard",
            "add",
            "--summary",
            str(score_dir / "summary.json"),
            "--model",
            "Community Demo",
            "--backbone",
            "Qwen/Qwen3-8B",
            "--encoder",
            "scGPT whole-human",
            "--url",
            "https://huggingface.co/example/demo",
            "--date",
            "2026-12-22",
            "--out",
            str(entry_file),
            "--markdown",
        ]
    )
    add_out = capsys.readouterr().out
    assert str(entry_file) in add_out
    assert "| `hpancreas` | `scgpt-hpancreas-v1` | Macro-F1 | 1.0000 | full frozen test set |" in add_out
    written = json.loads(entry_file.read_text(encoding="utf-8"))
    assert "responses" not in written  # local response paths are never copied into scorecards

    scip_cli.main(["scorecard", "validate", str(entry_file.parent)])
    assert "Validated 1 scorecard entry(ies)" in capsys.readouterr().out

    rendered_path = tmp_path / "leaderboard.md"
    scip_cli.main(["scorecard", "render", str(entry_file.parent), "--out", str(rendered_path)])
    capsys.readouterr()
    rendered_text = rendered_path.read_text(encoding="utf-8")
    assert "Community Demo" in rendered_text
    assert "Qwen/Qwen3-8B" in rendered_text


def test_scorecard_validation_rejects_invalid_entries(tmp_path: Path) -> None:
    base = {
        "schema": scorecard.SCHEMA,
        "task": "hpancreas",
        "protocol": "scgpt-hpancreas-v1",
        "metric": "Macro-F1",
        "score": 0.81,
        "scope": scorecard.FULL_SCOPE,
        "model": "Demo",
        "backbone": "Backbone",
        "encoder": "Encoder",
        "date": "2026-12-22",
    }
    assert scorecard.validate_entry(base) == []

    assert any("unknown EvalKit task" in err for err in scorecard.validate_entry({**base, "task": "missing-task"}))
    assert any("protocol" in err for err in scorecard.validate_entry({**base, "protocol": "wrong-v0"}))
    assert any("scope" in err for err in scorecard.validate_entry({**base, "scope": "subset: frozen IDs"}))
    assert any("score" in err for err in scorecard.validate_entry({**base, "score": float("nan")}))
    assert any("https://" in err for err in scorecard.validate_entry({**base, "url": "http://insecure.example"}))

    leaked_path = "/" + "home" + "/alice/run"
    assert any("local filesystem path" in err for err in scorecard.validate_entry({**base, "notes": leaked_path}))

    bad_dir = tmp_path / "bad"
    bad_dir.mkdir()
    (bad_dir / "broken.json").write_text(json.dumps({**base, "scope": "subset"}), encoding="utf-8")
    with pytest.raises(SystemExit) as exc:
        scip_cli.main(["scorecard", "validate", str(bad_dir)])
    assert exc.value.code == 1
