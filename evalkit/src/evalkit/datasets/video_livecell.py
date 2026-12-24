"""Cell-line phenotype & growth-dynamics recognition on well-disjoint LIVECell time-lapse video clips."""

from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from typing import Any

from evalkit.datasets.base import EvalDataset, answer_span

CLASSES = (
    "A172",
    "BT474",
    "BV2",
    "Huh7",
    "MCF7",
    "SHSY5Y",
    "SKOV3",
    "SkBr3",
)
CLIP_FRAMES = 8
TEST_ROWS = 1008
REFERENCES_SHA256 = "eaca0ab6539f6af825537c7001b8258cb9183322b4dff791780945c1a2e940b8"
_LABELS = {label.casefold(): label for label in CLASSES}


@dataclass(frozen=True)
class ClipReference:
    eval_id: str
    label: str
    well: str = ""
    sequence_id: str = ""
    num_frames: int = CLIP_FRAMES


def load_video_livecell(path: Path) -> list[ClipReference]:
    """Read frozen LIVECell holdout video clip references from JSONL and verify the ordered split digest."""
    rows: list[ClipReference] = []
    seen: set[str] = set()
    for line_no, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not raw.strip():
            continue
        try:
            record = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise ValueError(f"{path}:{line_no}: invalid JSON record") from exc
        if not isinstance(record, dict) or "eval_id" not in record or "cell_type" not in record:
            raise ValueError(f"{path}:{line_no}: expected LIVECell record with eval_id and cell_type")
        eval_id = str(record["eval_id"])
        label = str(record["cell_type"])
        if label not in CLASSES:
            raise ValueError(f"{path}:{line_no}: unknown LIVECell cell_type label {label!r}")
        if eval_id in seen:
            raise ValueError(f"{path}:{line_no}: duplicate eval_id {eval_id!r}")
        num_frames = int(record.get("num_frames", CLIP_FRAMES))
        if num_frames != CLIP_FRAMES:
            raise ValueError(f"{path}:{line_no}: expected {CLIP_FRAMES} frames per clip, got {num_frames}")
        seen.add(eval_id)
        rows.append(
            ClipReference(
                eval_id=eval_id,
                label=label,
                well=str(record.get("well", "")),
                sequence_id=str(record.get("sequence_id", "")),
                num_frames=num_frames,
            )
        )
    if len(rows) != TEST_ROWS:
        raise ValueError(f"{path}: expected {TEST_ROWS} labeled LIVECell holdout clips, got {len(rows)}")
    pairs = [(row.eval_id, row.label) for row in rows]
    digest = hashlib.sha256(json.dumps(pairs, separators=(",", ":")).encode()).hexdigest()
    if digest != REFERENCES_SHA256:
        raise ValueError(f"{path} is not the frozen LIVECell holdout split (digest {digest})")
    return rows


class VideoLiveCell(EvalDataset[ClipReference]):
    name = "video-livecell"
    protocol = "livecell-timelapse-v1"

    def load(self, references: Path) -> list[ClipReference]:
        return load_video_livecell(references)

    def metadata(self, references: Sequence[ClipReference]) -> dict[str, Any]:
        return {
            "source": {
                "publisher": "Sartorius / LIVECell (Edlund et al., Nature Methods 2021)",
                "dataset": "LIVECell phase-contrast time-lapse microscopy (dsml-biotech-cert/livecell)",
                "split": "official well-disjoint and sequence-disjoint holdout (9 unseen wells, 72 unseen sequences)",
                "clip_frames": CLIP_FRAMES,
                "label_field": "cell_type",
            },
            "references_sha256": REFERENCES_SHA256,
            "classes": list(CLASSES),
            "rules": {
                "parse": "case-insensitive exact cell-line label in the final answer span",
                "status": "only ok replies are parsed; missing or non-ok replies count as incorrect",
                "macro_f1": "unweighted mean of F1 over reference classes present in the scored rows",
            },
        }

    def score_items(
        self,
        references: Sequence[ClipReference],
        predictions: Mapping[str, Mapping[str, Any]],
        *,
        workers: int = 1,
    ) -> tuple[dict[str, Any], list[dict[str, Any]]]:
        rows: list[dict[str, Any]] = []
        statuses: Counter[str] = Counter()
        actual: Counter[str] = Counter()
        predicted: Counter[str | None] = Counter()
        correct: Counter[str] = Counter()
        for ref in references:
            record = predictions.get(ref.eval_id)
            status = str(record.get("status", "ok")) if record is not None else "missing"
            content = record.get("content") if record is not None else None
            answer = answer_span(content) if status == "ok" and isinstance(content, str) else ""
            label = _LABELS.get(answer.casefold())
            hit = label == ref.label
            statuses[status] += 1
            actual[ref.label] += 1
            predicted[label] += 1
            correct[ref.label] += hit
            rows.append(
                {
                    "eval_id": ref.eval_id,
                    "reference": ref.label,
                    "prediction": label,
                    "valid": label is not None,
                    "correct": hit,
                    "status": status,
                }
            )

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
        return (
            {
                "metric": "Macro-F1",
                "score": macro_f1,
                "macro_f1": macro_f1,
                "accuracy": correct.total() / n if n else 0.0,
                "n": n,
                "correct": correct.total(),
                "invalid": predicted[None],
                "missing": statuses["missing"],
                "statuses": dict(sorted(statuses.items())),
                "per_class": per_class,
            },
            rows,
        )
