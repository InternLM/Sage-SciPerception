"""Radiative cooling-time regime diagnosis on The Well 2D turbulent radiative mixing layers."""

from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
from typing import Any

from evalkit.datasets.base import EvalDataset, answer_span

CLASSES = ("0.03", "0.06", "0.10", "0.18", "0.32", "0.56", "1.00", "1.78", "3.16")
CLIP_FRAMES = 4
FRAME_STRIDE = 2
TEST_ROWS = 855
REFERENCES_SHA256 = "62047d6ea5bbea80cd6fa5c726c6529e851e980307e6b72fda276627dd7721af"
_LABELS = {label: label for label in CLASSES}
_CLASS_VALUES = {label: float(label) for label in CLASSES}


@dataclass(frozen=True)
class PdeClipReference:
    eval_id: str
    trajectory_id: str
    t_start: int
    frame_indices: tuple[int, ...]
    label: str
    tcool: float
    summary: Mapping[str, Any]


def parse_tcool_label(content: str) -> str | None:
    """Parse one canonical t_cool class label from the final answer span."""
    span = answer_span(content).strip()
    if not span:
        return None
    if span in _LABELS:
        return _LABELS[span]
    try:
        value = float(span)
    except ValueError:
        return None
    if not math.isfinite(value):
        return None
    for label, target in _CLASS_VALUES.items():
        if abs(value - target) <= 1e-9:
            return label
    return None


def references_digest(references: Sequence[PdeClipReference]) -> str:
    """Compute canonical SHA-256 over the ordered frozen test split."""
    rows = [[ref.eval_id, ref.trajectory_id, ref.t_start, ref.label] for ref in references]
    return hashlib.sha256(json.dumps(rows, separators=(",", ":")).encode()).hexdigest()


def load_pde_well(path: Path) -> list[PdeClipReference]:
    """Read and SHA-256 verify the frozen trajectory-disjoint turbulent_radiative_layer_2D test split."""
    refs: list[PdeClipReference] = []
    seen: set[str] = set()
    with Path(path).open(encoding="utf-8") as stream:
        for lineno, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
                eval_id = str(record["eval_id"])
                split = str(record["split"])
                trajectory_id = str(record["trajectory_id"])
                t_start = int(record["t_start"])
                frames = tuple(int(i) for i in record["frame_indices"])
                label = str(record["label"])
                tcool = float(record["tcool"])
                summary = record.get("summary", {})
            except (ValueError, KeyError, TypeError) as exc:
                raise ValueError(f"{path}:{lineno}: malformed pde-well reference record") from exc
            if eval_id in seen or not eval_id.startswith("pde-well:"):
                raise ValueError(f"{path}:{lineno}: invalid or duplicate eval_id {eval_id!r}")
            if split != "test" or not trajectory_id.startswith("test:"):
                raise ValueError(f"{path}:{lineno}: non-test split record leaked into frozen test references")
            if label not in _LABELS or not math.isfinite(tcool) or abs(tcool - _CLASS_VALUES[label]) > 1e-6:
                raise ValueError(f"{path}:{lineno}: invalid label/tcool {label!r}/{tcool!r}")
            expected_frames = tuple(t_start + k * FRAME_STRIDE for k in range(CLIP_FRAMES))
            if frames != expected_frames or not isinstance(summary, dict):
                raise ValueError(f"{path}:{lineno}: invalid frame_indices or summary")
            seen.add(eval_id)
            refs.append(PdeClipReference(eval_id, trajectory_id, t_start, frames, label, tcool, summary))
    if len(refs) != TEST_ROWS:
        raise ValueError(f"{path}: expected {TEST_ROWS} frozen pde-well test items, got {len(refs)}")
    digest = references_digest(refs)
    if digest != REFERENCES_SHA256:
        raise ValueError(f"{path} is not the frozen pde-well test split (digest {digest})")
    return refs


class PdeWell(EvalDataset[PdeClipReference]):
    name = "pde-well"
    protocol = "the-well-trl2d-tcool-v1"

    def load(self, references: Path) -> list[PdeClipReference]:
        return load_pde_well(references)

    def metadata(self, references: Sequence[PdeClipReference]) -> dict[str, Any]:
        return {
            "source": {
                "publisher": "Polymathic AI / The Well (Fielding et al. 2020; Ohana et al. 2024)",
                "dataset": "polymathic-ai/turbulent_radiative_layer_2D",
                "fields": ["density", "velocity_x", "velocity_y", "pressure"],
                "clip_frames": CLIP_FRAMES,
                "frame_stride": FRAME_STRIDE,
                "split": "official The Well trajectory-disjoint train (72 traj) / valid (9 traj) / test (9 traj)",
            },
            "references_sha256": REFERENCES_SHA256,
            "classes": list(CLASSES),
            "rules": {
                "parse": "exact canonical t_cool class label (or numerically identical value) in the final answer span",
                "status": "only ok replies are parsed; missing or non-ok replies count as incorrect",
                "macro_f1": "unweighted mean of F1 over reference classes present in the scored rows",
                "log10_mae": "secondary mean absolute error in log10(t_cool) over valid parsed predictions",
            },
        }

    def score_items(
        self,
        references: Sequence[PdeClipReference],
        predictions: Mapping[str, Mapping[str, Any]],
        *,
        workers: int = 1,
    ) -> tuple[dict[str, Any], list[dict[str, Any]]]:
        rows: list[dict[str, Any]] = []
        statuses: Counter[str] = Counter()
        actual: Counter[str] = Counter()
        predicted: Counter[str | None] = Counter()
        correct: Counter[str] = Counter()
        log_errors: list[float] = []
        for ref in references:
            record = predictions.get(ref.eval_id)
            status = str(record.get("status", "ok")) if record is not None else "missing"
            content = record.get("content") if record is not None else None
            label = parse_tcool_label(content) if status == "ok" and isinstance(content, str) else None
            hit = label == ref.label
            log_err = abs(math.log10(_CLASS_VALUES[label]) - math.log10(ref.tcool)) if label is not None else None
            if log_err is not None:
                log_errors.append(log_err)
            statuses[status] += 1
            actual[ref.label] += 1
            predicted[label] += 1
            correct[ref.label] += hit
            rows.append({
                "eval_id": ref.eval_id,
                "trajectory_id": ref.trajectory_id,
                "t_start": ref.t_start,
                "reference": ref.label,
                "prediction": label,
                "valid": label is not None,
                "correct": hit,
                "log10_abs_error": log_err,
                "status": status,
            })

        per_class = {}
        for label in CLASSES:
            if actual[label]:
                tp = correct[label]
                per_class[label] = {
                    "support": actual[label],
                    "tp": tp,
                    "fp": predicted[label] - tp,
                    "fn": actual[label] - tp,
                    "f1": 2 * tp / (actual[label] + predicted[label]),
                }
        n = len(rows)
        macro_f1 = sum(row["f1"] for row in per_class.values()) / len(per_class) if per_class else 0.0
        return {
            "metric": "Macro-F1",
            "score": macro_f1,
            "macro_f1": macro_f1,
            "accuracy": correct.total() / n if n else 0.0,
            "log10_mae": sum(log_errors) / len(log_errors) if log_errors else None,
            "n": n,
            "correct": correct.total(),
            "invalid": predicted[None],
            "missing": statuses["missing"],
            "statuses": dict(sorted(statuses.items())),
            "per_class": per_class,
        }, rows
