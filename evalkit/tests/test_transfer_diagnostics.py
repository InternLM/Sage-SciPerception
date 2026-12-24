"""Deterministic CPU unit tests for multi-modal transfer & interference diagnostic reports."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from evalkit.transfer import (
    CANONICAL_ARMS,
    SCORECARD_SCHEMA,
    TRANSFER_SCHEMA,
    ArmScore,
    arm_score_from_evalkit_summary,
    arm_score_from_scorecard,
    build_transfer_report,
    infer_higher_is_better,
    render_transfer_json,
    render_transfer_markdown,
    to_scorecard_entry,
    write_transfer_report,
)


def _sample_scores() -> list[ArmScore]:
    neu = ("scits-neu06", "Macro-F1", True, "scits-neu06-v1", "eeg")
    return [
        # Task 1: higher-is-better classification (positive transfer on aligned + unfrozen + RLVR + refine)
        ArmScore(neu[0], "text_only", 0.22, neu[1], neu[2], neu[3], neu[4], "baseline", True),
        ArmScore(neu[0], "gate1_readout", 0.74, neu[1], neu[2], neu[3], neu[4], "baseline", True),
        ArmScore(neu[0], "single_modality_with_side", 0.72, neu[1], neu[2], neu[3], neu[4], "sft", True),
        ArmScore(neu[0], "single_modality_no_side", 0.66, neu[1], neu[2], neu[3], neu[4], "sft", True),
        ArmScore(neu[0], "no_alignment_joint", 0.64, neu[1], neu[2], neu[3], neu[4], "sft", True),
        ArmScore(neu[0], "aligned_joint", 0.70, neu[1], neu[2], neu[3], neu[4], "sft", True),
        ArmScore(neu[0], "unfrozen_encoder_joint", 0.75, neu[1], neu[2], neu[3], neu[4], "sft", True),
        ArmScore(neu[0], "rlvr_joint", 0.78, neu[1], neu[2], neu[3], neu[4], "rlvr", True),
        ArmScore(neu[0], "iterative_refinement", 0.80, neu[1], neu[2], neu[3], neu[4], "iterative_refinement", True),
        # Task 2: lower-is-better regression MAE (no-align interferes, aligned transfers positively!)
        ArmScore("mol3d-mae", "text_only", 1.20, "MAE", False, "mol3d-mae-v1", "mol3d", "baseline", False),
        ArmScore("mol3d-mae", "gate1_readout", 0.18, "MAE", False, "mol3d-mae-v1", "mol3d", "baseline", False),
        ArmScore("mol3d-mae", "single_modality_no_side", 0.30, "MAE", False, "mol3d-mae-v1", "mol3d", "sft", False),
        ArmScore("mol3d-mae", "no_alignment_joint", 0.36, "MAE", False, "mol3d-mae-v1", "mol3d", "sft", False),
        ArmScore("mol3d-mae", "aligned_joint", 0.25, "MAE", False, "mol3d-mae-v1", "mol3d", "sft", False),
    ]


def test_transfer_report_positive_negative_and_oriented_metrics() -> None:
    report = build_transfer_report(
        _sample_scores(),
        gradient_diagnostics={
            "balanced": True,
            "loss_max_min_ratio": 1.4,
            "grad_max_min_ratio": 1.8,
            "conflicting_pairs": {},
        },
    )
    assert report["schema"] == TRANSFER_SCHEMA
    assert report["arms"] == list(CANONICAL_ARMS)

    by_task = {row["task"]: row for row in report["tasks"]}
    neu = by_task["scits-neu06"]
    assert neu["delta_vs_reference"]["no_alignment_joint"] == pytest.approx(-0.02)
    assert neu["transfer_classification"]["no_alignment_joint"] == "negative_interference"
    assert neu["delta_vs_reference"]["aligned_joint"] == pytest.approx(0.04)
    assert neu["transfer_classification"]["aligned_joint"] == "positive_transfer"
    assert neu["side_dependency_gap"] == pytest.approx(0.06)
    assert neu["alignment_gain"] == pytest.approx(0.06)
    assert neu["unfreeze_gain"] == pytest.approx(0.05)
    assert neu["readout_ceiling_gap"]["unfrozen_encoder_joint"] == pytest.approx(0.01)
    assert neu["gain_over_text_only"]["aligned_joint"] == pytest.approx(0.48)
    assert neu["rlvr_gain"] == pytest.approx(0.03)
    assert neu["refinement_gain"] == pytest.approx(0.02)

    # Lower-is-better MAE: 0.25 vs 0.30 is +0.05 positive transfer; 0.36 vs 0.30 is -0.06 negative interference.
    mae = by_task["mol3d-mae"]
    assert mae["delta_vs_reference"]["aligned_joint"] == pytest.approx(0.05)
    assert mae["transfer_classification"]["aligned_joint"] == "positive_transfer"
    assert mae["delta_vs_reference"]["no_alignment_joint"] == pytest.approx(-0.06)
    assert mae["transfer_classification"]["no_alignment_joint"] == "negative_interference"
    assert mae["alignment_gain"] == pytest.approx(0.11)

    summary = report["summary"]
    assert summary["tasks"] == 2
    assert summary["transfer_counts_by_arm"]["aligned_joint"] == {
        "positive_transfer": 2,
        "negative_interference": 0,
        "neutral": 0,
    }
    assert summary["transfer_counts_by_arm"]["no_alignment_joint"] == {
        "positive_transfer": 0,
        "negative_interference": 2,
        "neutral": 0,
    }
    assert summary["multi_step_summary"] == {
        "tasks": ["scits-neu06"],
        "mean_rlvr_gain": pytest.approx(0.03),
        "mean_refinement_gain": pytest.approx(0.02),
    }


def test_evalkit_summary_and_scorecard_round_trip() -> None:
    assert infer_higher_is_better("MAD/MAE") is True
    assert infer_higher_is_better("Macro-F1") is True
    assert infer_higher_is_better("MAE") is False
    assert infer_higher_is_better("RMSE") is False

    evalkit_summary = {
        "task": "astro-desi",
        "protocol": "astroclip-desi-v1",
        "scope": "full frozen test set",
        "score": {"mad_mae": 19.9371},
    }
    arm_score = arm_score_from_evalkit_summary(evalkit_summary, "aligned_joint", modality="astro")
    assert arm_score.metric == "MAD/MAE"
    assert arm_score.score == pytest.approx(19.9371)
    assert arm_score.higher_is_better is True

    sc_entry = to_scorecard_entry(
        arm_score,
        model="Synergistic-v0.4",
        backbone="zai-org/GLM-5.3-Flash-BF16",
        encoder="SpecFormer",
        date="2026-12-24",
        projector="synergistic-3mod",
    )
    assert sc_entry["schema"] == SCORECARD_SCHEMA
    assert sc_entry["task"] == "astro-desi"
    assert sc_entry["protocol"] == "astroclip-desi-v1"

    round_tripped = arm_score_from_scorecard(sc_entry, "aligned_joint", modality="astro")
    assert round_tripped.score == pytest.approx(arm_score.score)
    assert round_tripped.metric == arm_score.metric


def test_json_markdown_reproducibility_and_writing(tmp_path: Path) -> None:
    report = build_transfer_report(
        _sample_scores(),
        gradient_diagnostics={
            "balanced": False,
            "loss_max_min_ratio": 4.2,
            "grad_max_min_ratio": 2.0,
            "conflicting_pairs": {"eeg::mol3d": -0.25},
        },
    )
    json_1, json_2 = render_transfer_json(report), render_transfer_json(report)
    assert json_1 == json_2
    assert json.loads(json_1)["schema"] == TRANSFER_SCHEMA

    md = render_transfer_markdown(report)
    assert "## Controlled Baseline & Joint Score Matrix" in md
    assert "## Transfer & Interference Delta Matrix" in md
    assert "## Per-Modality Loss & Gradient Balance" in md
    assert "(+)" in md and "(-)" in md

    json_path, md_path = write_transfer_report(report, tmp_path / "out", stem="wave3_transfer")
    assert json_path.read_text(encoding="utf-8") == json_1
    assert md_path.read_text(encoding="utf-8") == md


def test_transfer_report_rejects_invalid_inputs() -> None:
    with pytest.raises(ValueError, match="empty scores"):
        build_transfer_report([])
    with pytest.raises(ValueError, match="duplicate score"):
        build_transfer_report([
            ArmScore("scits-neu06", "aligned_joint", 0.7, "Macro-F1"),
            ArmScore("scits-neu06", "aligned_joint", 0.71, "Macro-F1"),
        ])
    with pytest.raises(ValueError, match="conflicting metric"):
        build_transfer_report([
            ArmScore("scits-neu06", "aligned_joint", 0.7, "Macro-F1"),
            ArmScore("scits-neu06", "text_only", 0.2, "Accuracy"),
        ])
    with pytest.raises(ValueError, match="finite float"):
        ArmScore("scits-neu06", "aligned_joint", float("nan"), "Macro-F1")
