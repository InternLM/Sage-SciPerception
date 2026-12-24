"""3D abdominal CT organ classification on the official patient-disjoint MedMNIST3D OrganMNIST3D 64^3 split."""

from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
from typing import Any

from evalkit.datasets.base import EvalDataset, answer_span

CLASSES = (
    "liver",
    "kidney-right",
    "kidney-left",
    "femur-right",
    "femur-left",
    "bladder",
    "heart",
    "lung-right",
    "lung-left",
    "spleen",
    "pancreas",
)
TEST_ROWS = 610
REFERENCES_SHA256 = "141c62f07d6f7ad7b9852a9ebf5605b99e3179477f36f1cf5c8df098f569df2a"
_LABELS = {label.casefold(): label for label in CLASSES}


@dataclass(frozen=True)
class VolumeReference:
    eval_id: str
    label: str
    split: str = "test"
    volume_index: int = 0


def load_med3d_ct(path: Path) -> list[VolumeReference]:
    """Read frozen OrganMNIST3D 64^3 test references from JSONL and verify the ordered split digest."""
    rows: list[VolumeReference] = []
    seen: set[str] = set()
    for line_no, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not raw.strip():
            continue
        try:
            record = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise ValueError(f"{path}:{line_no}: invalid JSON record") from exc
        if not isinstance(record, dict) or "eval_id" not in record or "organ" not in record:
            raise ValueError(f"{path}:{line_no}: expected OrganMNIST3D record with eval_id and organ")
        eval_id = str(record["eval_id"])
        label = str(record["organ"])
        if not eval_id.startswith("med3d-ct:organ3d:test:"):
            raise ValueError(f"{path}:{line_no}: invalid OrganMNIST3D test eval_id {eval_id!r}")
        if label not in CLASSES:
            raise ValueError(f"{path}:{line_no}: unknown OrganMNIST3D organ label {label!r}")
        if eval_id in seen:
            raise ValueError(f"{path}:{line_no}: duplicate eval_id {eval_id!r}")
        seen.add(eval_id)
        rows.append(
            VolumeReference(
                eval_id=eval_id,
                label=label,
                split=str(record.get("split", "test")),
                volume_index=int(record.get("volume_index", len(rows))),
            )
        )
    if len(rows) != TEST_ROWS:
        raise ValueError(f"{path}: expected {TEST_ROWS} labeled OrganMNIST3D test volumes, got {len(rows)}")
    pairs = [(row.eval_id, row.label) for row in rows]
    digest = hashlib.sha256(json.dumps(pairs, separators=(",", ":")).encode()).hexdigest()
    if digest != REFERENCES_SHA256:
        raise ValueError(f"{path} is not the frozen OrganMNIST3D test split (digest {digest})")
    return rows


def _binary_auroc(positives: Sequence[bool], scores: Sequence[float]) -> float | None:
    """Exact rank-based binary AUROC with average-rank tie handling."""
    n_pos = sum(positives)
    n_neg = len(positives) - n_pos
    if n_pos == 0 or n_neg == 0:
        return None
    paired = sorted(zip(scores, positives, strict=True), key=lambda item: item[0])
    rank_sum = 0.0
    idx = 0
    total = len(paired)
    while idx < total:
        end = idx + 1
        while end < total and paired[end][0] == paired[idx][0]:
            end += 1
        avg_rank = 0.5 * (idx + 1 + end)
        pos_in_tie = sum(1 for pos in range(idx, end) if paired[pos][1])
        rank_sum += avg_rank * pos_in_tie
        idx = end
    return (rank_sum - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)


def _macro_auroc(
    references: Sequence[VolumeReference],
    predictions: Mapping[str, Mapping[str, Any]],
) -> float | None:
    """Compute one-vs-rest Macro-AUROC when every scored reference carries a valid probability vector."""
    if not references:
        return None
    prob_rows: list[list[float]] = []
    for ref in references:
        record = predictions.get(ref.eval_id)
        raw_probs = record.get("probs") if record is not None else None
        if not isinstance(raw_probs, Sequence) or isinstance(raw_probs, (str, bytes)) or len(raw_probs) != len(CLASSES):
            return None
        try:
            parsed = [float(value) for value in raw_probs]
        except (TypeError, ValueError):
            return None
        if not all(math.isfinite(value) for value in parsed):
            return None
        prob_rows.append(parsed)
    class_aurocs: list[float] = []
    for cls_idx, label in enumerate(CLASSES):
        auroc = _binary_auroc(
            [ref.label == label for ref in references],
            [row[cls_idx] for row in prob_rows],
        )
        if auroc is not None:
            class_aurocs.append(auroc)
    return sum(class_aurocs) / len(class_aurocs) if class_aurocs else None


class Med3dCt(EvalDataset[VolumeReference]):
    name = "med3d-ct"
    protocol = "medmnist3d-organ-v1"

    def load(self, references: Path) -> list[VolumeReference]:
        return load_med3d_ct(references)

    def metadata(self, references: Sequence[VolumeReference]) -> dict[str, Any]:
        return {
            "source": {
                "publisher": "MedMNIST v2.2 (Yang et al., Scientific Data 2023)",
                "dataset": "OrganMNIST3D (64x64x64)",
                "upstream": "LiTS 3D abdominal CT benchmark",
                "split": "official patient-disjoint CT scan split (115 train / 16 val / 70 frozen test scans)",
                "label_field": "organ",
            },
            "references_sha256": REFERENCES_SHA256,
            "classes": list(CLASSES),
            "rules": {
                "parse": "case-insensitive exact organ class name in the final answer span",
                "status": "only ok replies are parsed; missing or non-ok replies count as incorrect",
                "macro_f1": "unweighted mean of F1 over reference classes present in the scored rows",
                "auroc": "one-vs-rest Macro-AUROC reported when predictions carry calibrated 11-class probabilities",
            },
        }

    def score_items(
        self,
        references: Sequence[VolumeReference],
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
            rows.append({
                "eval_id": ref.eval_id,
                "reference": ref.label,
                "prediction": label,
                "valid": label is not None,
                "correct": hit,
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
        result: dict[str, Any] = {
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
        }
        auroc = _macro_auroc(references, predictions)
        if auroc is not None:
            result["auroc"] = auroc
        return result, rows
