"""Multi-modal joint training vs. single-modality transfer & interference diagnostic reports.

Standardizes controlled baseline comparisons (`text_only`, `gate1_readout`,
`single_modality_with_side`, `single_modality_no_side`, `no_alignment_joint`,
`aligned_joint`, `unfrozen_encoder_joint`, plus `rlvr_joint` and `iterative_refinement`
post-training hooks) and emits reproducible JSON + Markdown delta matrices compatible
with `scip scorecard` (`scip-scorecard-v1`).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import date as date_cls
import json
import math
from pathlib import Path
from typing import Any

from evalkit.datasets import DATASETS

TRANSFER_SCHEMA = "scip-transfer-report-v1"
SCORECARD_SCHEMA = "scip-scorecard-v1"
FULL_SCOPE = "full frozen test set"

CANONICAL_ARMS: tuple[str, ...] = (
    "text_only",
    "gate1_readout",
    "single_modality_with_side",
    "single_modality_no_side",
    "no_alignment_joint",
    "aligned_joint",
    "unfrozen_encoder_joint",
    "rlvr_joint",
    "iterative_refinement",
)

ARM_LABELS: dict[str, str] = {
    "text_only": "Text-Only",
    "gate1_readout": "Gate-1 Readout",
    "single_modality_with_side": "Single (w/ side)",
    "single_modality_no_side": "Single (no-side)",
    "no_alignment_joint": "Joint (no-align)",
    "aligned_joint": "Joint (aligned)",
    "unfrozen_encoder_joint": "Joint (unfrozen)",
    "rlvr_joint": "RLVR Joint",
    "iterative_refinement": "Iter. Refine",
}

_PRIMARY_METRIC_PATHS: dict[str, tuple[str, tuple[str, ...]]] = {
    "astro-desi": ("MAD/MAE", ("score", "mad_mae")),
    "atom3d-psr": ("Mean Spearman", ("mean_spearman",)),
    "beacon-ncrna": ("Acc", ("score", "exact")),
    "gue-splice": ("MCC", ("mcc",)),
    "hpancreas": ("Macro-F1", ("score", "macro_f1")),
    "llm4mat-jarvis": ("MAD/MAE", ("mad_mae",)),
    "micro-bbbc021": ("Macro-F1", ("score", "macro_f1")),
    "mol3d-qm9": ("MAD/MAE", ("score", "mad_mae")),
    "mpbind-ba1": ("Per-protein F1", ("protein_mean_f1",)),
    "msms-massspecgym": ("Acc@1", ("score", "acc_at_1")),
    "nmr-elucidation": ("Acc@1", ("score", "acc@1")),
    "qm9s-allspectra": ("Acc@1 (%)", ("overall", "acc@1")),
    "scits-neu06": ("Macro-F1", ("macro_f1",)),
    "scits-phu01": ("Macro-F1", ("macro_f1",)),
    "simxrd-ol": ("Accuracy", ("accuracy",)),
    "weather-era5": ("Macro-F1", ("score", "macro_f1")),
}
_LOWER_IS_BETTER_TOKENS = ("rmse", "mse", "loss", "error", "perplexity", "brier")


def infer_higher_is_better(metric: str) -> bool:
    """Infer metric direction (`MAD/MAE` is higher-is-better; raw `MAE`/`RMSE`/`Loss` are lower-is-better)."""
    lowered = metric.strip().lower()
    if "mad/mae" in lowered or "r2" in lowered:
        return True
    if lowered == "mae" or lowered.startswith("mae ") or lowered.endswith(" mae"):
        return False
    return not any(token in lowered for token in _LOWER_IS_BETTER_TOKENS)


def extract_primary_metric(summary: Mapping[str, Any]) -> tuple[str, float]:
    """Extract `(metric_name, finite_float_score)` from an EvalKit summary or scorecard entry."""
    if "metric" in summary and "score" in summary:
        value = summary["score"]
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)):
            raise ValueError(f"non-finite primary score {value!r} for task {summary.get('task')!r}")
        return str(summary["metric"]), float(value)
    task = str(summary.get("task", ""))
    spec = _PRIMARY_METRIC_PATHS.get(task)
    if spec is None:
        raise ValueError(f"cannot infer primary metric for unknown task {task!r}")
    label, path = spec
    current: Any = summary
    for key in path:
        if not isinstance(current, Mapping) or key not in current:
            raise ValueError(f"summary for {task!r} missing metric path {'.'.join(path)}")
        current = current[key]
    if isinstance(current, bool) or not isinstance(current, (int, float)) or not math.isfinite(float(current)):
        raise ValueError(f"non-finite score {current!r} at {'.'.join(path)} for {task!r}")
    return label, float(current)


@dataclass(frozen=True)
class ArmScore:
    """Single controlled evaluation measurement for `(task, arm)`."""

    task: str
    arm: str
    score: float
    metric: str
    higher_is_better: bool = True
    protocol: str = ""
    modality: str = ""
    stage: str = "sft"
    multi_step: bool = False
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.task.strip() or not self.arm.strip() or not self.metric.strip():
            raise ValueError("task, arm, and metric must be non-empty strings")
        if isinstance(self.score, bool) or not math.isfinite(float(self.score)):
            raise ValueError(f"score must be finite float, got {self.score!r}")


def arm_score_from_evalkit_summary(
    summary: Mapping[str, Any],
    arm: str,
    *,
    modality: str = "",
    stage: str = "sft",
    higher_is_better: bool | None = None,
    multi_step: bool = False,
) -> ArmScore:
    """Build an `ArmScore` from an EvalKit `summary.json` dict."""
    task = str(summary.get("task", "")).strip()
    metric, score = extract_primary_metric(summary)
    direction = infer_higher_is_better(metric) if higher_is_better is None else higher_is_better
    protocol = str(summary.get("protocol", "")) or (DATASETS[task].protocol if task in DATASETS else "")
    return ArmScore(
        task, arm, score, metric, direction, protocol, modality, stage, multi_step, {"scope": summary.get("scope", "")}
    )


def arm_score_from_scorecard(
    entry: Mapping[str, Any],
    arm: str,
    *,
    modality: str = "",
    stage: str = "sft",
    higher_is_better: bool | None = None,
    multi_step: bool = False,
) -> ArmScore:
    """Ingest a `scip-scorecard-v1` entry as a controlled evaluation arm."""
    if entry.get("schema") != SCORECARD_SCHEMA:
        raise ValueError(f"expected schema {SCORECARD_SCHEMA!r}, got {entry.get('schema')!r}")
    return arm_score_from_evalkit_summary(
        entry, arm, modality=modality, stage=stage, higher_is_better=higher_is_better, multi_step=multi_step
    )


def to_scorecard_entry(
    arm_score: ArmScore,
    *,
    model: str,
    backbone: str,
    encoder: str,
    date: str | None = None,
    scope: str = FULL_SCOPE,
    projector: str = "",
    url: str = "",
    notes: str = "",
) -> dict[str, Any]:
    """Convert an `ArmScore` into a `scip-scorecard-v1` entry compatible with `scip scorecard`."""
    protocol = arm_score.protocol or (DATASETS[arm_score.task].protocol if arm_score.task in DATASETS else "")
    entry: dict[str, Any] = {
        "schema": SCORECARD_SCHEMA, "task": arm_score.task, "protocol": protocol,
        "metric": arm_score.metric, "score": round(float(arm_score.score), 6), "scope": scope,
        "model": model.strip(), "backbone": backbone.strip(), "encoder": encoder.strip(),
        "date": date or date_cls.today().isoformat(),
    }
    for key, value in (("projector", projector), ("url", url), ("notes", notes)):
        if value.strip():
            entry[key] = value.strip()
    return entry


def _oriented_delta(candidate: float, baseline: float, higher_is_better: bool) -> float:
    return round((candidate - baseline) if higher_is_better else (baseline - candidate), 6)


def _classify_transfer(delta: float, tolerance: float) -> str:
    return "positive_transfer" if delta > tolerance else "negative_interference" if delta < -tolerance else "neutral"


def _ordered_arms(present: set[str]) -> list[str]:
    return [arm for arm in CANONICAL_ARMS if arm in present] + sorted(present - set(CANONICAL_ARMS))


def _pair_delta(arm_map: Mapping[str, ArmScore], left: str, right: str, higher: bool) -> float | None:
    if left not in arm_map or right not in arm_map:
        return None
    return _oriented_delta(arm_map[left].score, arm_map[right].score, higher)


def _build_task_row(
    task: str,
    arm_map: Mapping[str, ArmScore],
    *,
    reference_arm: str,
    ceiling_arm: str,
    text_arm: str,
    tolerance: float,
) -> dict[str, Any]:
    exemplar = next(iter(arm_map.values()))
    higher = exemplar.higher_is_better
    ref, ceiling, text = arm_map.get(reference_arm), arm_map.get(ceiling_arm), arm_map.get(text_arm)
    deltas_vs_ref, labels_vs_ref, ceiling_gaps, gains_over_text = {}, {}, {}, {}
    for arm, rec in sorted(arm_map.items()):
        if ref is not None and arm != reference_arm:
            delta = _oriented_delta(rec.score, ref.score, higher)
            deltas_vs_ref[arm], labels_vs_ref[arm] = delta, _classify_transfer(delta, tolerance)
        if ceiling is not None and arm != ceiling_arm:
            ceiling_gaps[arm] = _oriented_delta(rec.score, ceiling.score, higher)
        if text is not None and arm != text_arm:
            gains_over_text[arm] = _oriented_delta(rec.score, text.score, higher)

    joint_order = ("unfrozen_encoder_joint", "aligned_joint", "no_alignment_joint")
    best_joint = next((a for a in joint_order if a in arm_map), None)
    refine_base = "rlvr_joint" if "rlvr_joint" in arm_map else best_joint
    return {
        "task": task, "protocol": exemplar.protocol, "modality": exemplar.modality, "metric": exemplar.metric,
        "higher_is_better": higher, "multi_step": any(rec.multi_step for rec in arm_map.values()),
        "scores": {arm: round(rec.score, 6) for arm, rec in sorted(arm_map.items())},
        "delta_vs_reference": deltas_vs_ref, "transfer_classification": labels_vs_ref,
        "readout_ceiling_gap": ceiling_gaps, "gain_over_text_only": gains_over_text,
        "side_dependency_gap": _pair_delta(arm_map, "single_modality_with_side", "single_modality_no_side", higher),
        "alignment_gain": _pair_delta(arm_map, "aligned_joint", "no_alignment_joint", higher),
        "unfreeze_gain": _pair_delta(arm_map, "unfrozen_encoder_joint", "aligned_joint", higher),
        "rlvr_gain": _pair_delta(arm_map, "rlvr_joint", best_joint, higher) if best_joint else None,
        "refinement_gain": _pair_delta(arm_map, "iterative_refinement", refine_base, higher) if refine_base else None,
    }


def _aggregate_summary(rows: Sequence[Mapping[str, Any]], arms: Sequence[str]) -> dict[str, Any]:
    mean_delta: dict[str, float] = {}
    counts: dict[str, dict[str, int]] = {}
    for arm in arms:
        deltas = [row["delta_vs_reference"][arm] for row in rows if arm in row["delta_vs_reference"]]
        if deltas:
            mean_delta[arm] = round(sum(deltas) / len(deltas), 6)
            labels = [row["transfer_classification"][arm] for row in rows if arm in row["transfer_classification"]]
            counts[arm] = {
                "positive_transfer": labels.count("positive_transfer"),
                "negative_interference": labels.count("negative_interference"),
                "neutral": labels.count("neutral"),
            }
    multi_rows = [row for row in rows if row["multi_step"]]
    rlvr = [row["rlvr_gain"] for row in multi_rows if row["rlvr_gain"] is not None]
    refine = [row["refinement_gain"] for row in multi_rows if row["refinement_gain"] is not None]
    return {
        "tasks": len(rows), "mean_delta_vs_reference": mean_delta, "transfer_counts_by_arm": counts,
        "multi_step_summary": {
            "tasks": [row["task"] for row in multi_rows],
            "mean_rlvr_gain": round(sum(rlvr) / len(rlvr), 6) if rlvr else None,
            "mean_refinement_gain": round(sum(refine) / len(refine), 6) if refine else None,
        },
    }


def build_transfer_report(
    scores: Sequence[ArmScore],
    *,
    reference_arm: str = "single_modality_no_side",
    ceiling_arm: str = "gate1_readout",
    text_arm: str = "text_only",
    tolerance: float = 1e-4,
    sampling_sensitivity: Sequence[Mapping[str, Any]] | None = None,
    gradient_diagnostics: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Assemble a reproducible multi-modal transfer & interference diagnostic report."""
    if not scores:
        raise ValueError("cannot build transfer report from empty scores")
    by_task: dict[str, dict[str, ArmScore]] = {}
    present_arms: set[str] = set()
    for item in scores:
        task_arms = by_task.setdefault(item.task, {})
        if item.arm in task_arms:
            raise ValueError(f"duplicate score for task={item.task!r}, arm={item.arm!r}")
        if task_arms:
            existing = next(iter(task_arms.values()))
            if existing.metric != item.metric or existing.higher_is_better != item.higher_is_better:
                raise ValueError(f"task {item.task!r}: conflicting metric specs across arms")
        task_arms[item.arm] = item
        present_arms.add(item.arm)

    arms = _ordered_arms(present_arms)
    rows = [
        _build_task_row(
            task, by_task[task], reference_arm=reference_arm, ceiling_arm=ceiling_arm,
            text_arm=text_arm, tolerance=tolerance,
        )
        for task in sorted(by_task)
    ]
    return {
        "schema": TRANSFER_SCHEMA, "reference_arm": reference_arm, "ceiling_arm": ceiling_arm,
        "text_arm": text_arm, "tolerance": tolerance, "arms": arms, "tasks": rows,
        "summary": _aggregate_summary(rows, arms),
        "sampling_sensitivity": list(sampling_sensitivity or ()),
        "gradient_diagnostics": dict(gradient_diagnostics) if gradient_diagnostics is not None else None,
    }


def render_transfer_json(report: Mapping[str, Any]) -> str:
    """Serialize a transfer report deterministically to indented JSON."""
    return json.dumps(report, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False) + "\n"


def _fmt_score(value: float | None, *, signed: bool = False) -> str:
    return "—" if value is None else (f"{value:+.4f}" if signed else f"{value:.4f}")


def render_transfer_markdown(report: Mapping[str, Any]) -> str:
    """Render reproducible Markdown score and transfer-delta matrices."""
    arms, rows, ref_arm = list(report["arms"]), list(report["tasks"]), str(report["reference_arm"])
    joint_arms = [a for a in arms if a not in {ref_arm, str(report["text_arm"]), str(report["ceiling_arm"])}]
    lines = ["## Controlled Baseline & Joint Score Matrix", ""]
    lines.append("| " + " | ".join(["Task", "Metric", *(ARM_LABELS.get(a, a) for a in arms)]) + " |")
    lines.append("| --- | --- |" + " ---: |" * len(arms))
    for row in rows:
        cells = [f"`{row['task']}`", str(row["metric"]), *(_fmt_score(row["scores"].get(a)) for a in arms)]
        lines.append("| " + " | ".join(cells) + " |")

    lines.extend(["", f"## Transfer & Interference Delta Matrix (vs `{ref_arm}`)", ""])
    delta_headers = [
        "Task", *(f"Δ {ARM_LABELS.get(a, a)}" for a in joint_arms),
        "Side Gap", "Align Gain", "Unfreeze Gain", "RLVR Gain", "Refine Gain",
    ]
    lines.append("| " + " | ".join(delta_headers) + " |")
    lines.append("| --- |" + " ---: |" * (len(delta_headers) - 1))
    for row in rows:
        cells = [f"`{row['task']}`"]
        for arm in joint_arms:
            delta, label = row["delta_vs_reference"].get(arm), row["transfer_classification"].get(arm)
            tag = " (+)" if label == "positive_transfer" else " (-)" if label == "negative_interference" else ""
            cells.append(f"{_fmt_score(delta, signed=True)}{tag}" if delta is not None else "—")
        cells.extend(
            _fmt_score(row[k], signed=True)
            for k in ("side_dependency_gap", "alignment_gain", "unfreeze_gain", "rlvr_gain", "refinement_gain")
        )
        lines.append("| " + " | ".join(cells) + " |")

    diag = report.get("gradient_diagnostics")
    if isinstance(diag, Mapping):
        lines.extend([
            "", "## Per-Modality Loss & Gradient Balance", "",
            f"- Balanced: `{diag.get('balanced')}`",
            f"- Loss max/min ratio: `{diag.get('loss_max_min_ratio')}`",
            f"- Grad max/min ratio: `{diag.get('grad_max_min_ratio')}`",
            f"- Conflicting pairs: `{diag.get('conflicting_pairs') or {}}`",
        ])
    return "\n".join(lines) + "\n"


def write_transfer_report(
    report: Mapping[str, Any], out_dir: Path, *, stem: str = "transfer_report"
) -> tuple[Path, Path]:
    """Write deterministic `<stem>.json` and `<stem>.md` transfer diagnostic artifacts."""
    directory = Path(out_dir)
    directory.mkdir(parents=True, exist_ok=True)
    json_path, md_path = directory / f"{stem}.json", directory / f"{stem}.md"
    json_path.write_text(render_transfer_json(report), encoding="utf-8")
    md_path.write_text(render_transfer_markdown(report), encoding="utf-8")
    return json_path, md_path
