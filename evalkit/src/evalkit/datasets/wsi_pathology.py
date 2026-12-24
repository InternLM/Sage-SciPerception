"""Metastatic tumor detection on slide-disjoint Camelyon16 / PatchCamelyon H&E histopathology patches."""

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
    "Normal tissue",
    "Metastatic tumor",
)
POSITIVE_CLASS = "Metastatic tumor"
TEST_ROWS = 2048
REFERENCES_SHA256 = "1d4f5d5309001ad2492599c7d5b4a22e5d337c212dc74e337c169800bd1ea338"
_LABELS = {label.casefold(): label for label in CLASSES}


@dataclass(frozen=True)
class WsiPatchReference:
    eval_id: str
    label: str
    wsi: str = ""
    coord_x: int = 0
    coord_y: int = 0


def load_wsi_pathology(path: Path) -> list[WsiPatchReference]:
    """Read frozen PatchCamelyon holdout patch references from JSONL and verify the ordered split digest."""
    rows: list[WsiPatchReference] = []
    seen: set[str] = set()
    for line_no, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not raw.strip():
            continue
        try:
            record = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise ValueError(f"{path}:{line_no}: invalid JSON record") from exc
        if not isinstance(record, dict) or "eval_id" not in record or "label" not in record:
            raise ValueError(f"{path}:{line_no}: expected WSI pathology record with eval_id and label")
        eval_id = str(record["eval_id"])
        label = str(record["label"])
        if label not in CLASSES:
            raise ValueError(f"{path}:{line_no}: unknown WSI pathology label {label!r}")
        if eval_id in seen:
            raise ValueError(f"{path}:{line_no}: duplicate eval_id {eval_id!r}")
        seen.add(eval_id)
        rows.append(
            WsiPatchReference(
                eval_id=eval_id,
                label=label,
                wsi=str(record.get("wsi", "")),
                coord_x=int(record.get("coord_x", 0)),
                coord_y=int(record.get("coord_y", 0)),
            )
        )
    if len(rows) != TEST_ROWS:
        raise ValueError(f"{path}: expected {TEST_ROWS} labeled WSI pathology holdout patches, got {len(rows)}")
    pairs = [(row.eval_id, row.label) for row in rows]
    digest = hashlib.sha256(json.dumps(pairs, separators=(",", ":")).encode()).hexdigest()
    if digest != REFERENCES_SHA256:
        raise ValueError(f"{path} is not the frozen WSI pathology holdout split (digest {digest})")
    return rows


def _binary_auroc(targets: Sequence[int], scores: Sequence[float]) -> float | None:
    """Exact Mann-Whitney U AUROC with average-rank tie handling."""
    n_pos = sum(targets)
    n_neg = len(targets) - n_pos
    if n_pos == 0 or n_neg == 0:
        return None
    order = sorted(range(len(scores)), key=scores.__getitem__)
    rank_sum = 0.0
    i = 0
    while i < len(order):
        j = i + 1
        while j < len(order) and scores[order[j]] == scores[order[i]]:
            j += 1
        avg_rank = 0.5 * (i + 1 + j)
        pos_in_group = sum(targets[order[k]] for k in range(i, j))
        rank_sum += avg_rank * pos_in_group
        i = j
    return (rank_sum - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)


def _extract_prob(record: Mapping[str, Any] | None) -> float | None:
    if record is None:
        return None
    for key in ("probability", "score"):
        val = record.get(key)
        if isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(val):
            return float(val)
    return None


class WsiPathology(EvalDataset[WsiPatchReference]):
    name = "wsi-pathology"
    protocol = "pcam-camelyon16-v1"

    def load(self, references: Path) -> list[WsiPatchReference]:
        return load_wsi_pathology(references)

    def metadata(self, references: Sequence[WsiPatchReference]) -> dict[str, Any]:
        return {
            "source": {
                "publisher": "PatchCamelyon v1 (Camelyon16 H&E sentinel lymph node WSIs, Zenodo 2546921)",
                "dataset": "PatchCamelyon (PCam)",
                "split": "strictly WSI-disjoint Camelyon16 official test holdout (stratified across test WSIs)",
                "label_field": "label",
            },
            "references_sha256": REFERENCES_SHA256,
            "classes": list(CLASSES),
            "rules": {
                "parse": "case-insensitive exact class name in the final answer span",
                "status": "only ok replies are parsed; missing or invalid replies count as incorrect",
                "macro_f1": "unweighted mean of F1 over reference classes present in the scored rows",
                "auroc": "exact Mann-Whitney U AUROC when all scored predictions carry numeric probability/score",
            },
        }

    def score_items(
        self,
        references: Sequence[WsiPatchReference],
        predictions: Mapping[str, Mapping[str, Any]],
        *,
        workers: int = 1,
    ) -> tuple[dict[str, Any], list[dict[str, Any]]]:
        rows: list[dict[str, Any]] = []
        statuses: Counter[str] = Counter()
        actual: Counter[str] = Counter()
        predicted: Counter[str | None] = Counter()
        correct: Counter[str] = Counter()
        targets: list[int] = []
        probs: list[float] = []
        has_all_probs = bool(references)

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
            prob = _extract_prob(record) if status == "ok" else None
            if prob is None:
                has_all_probs = False
            else:
                targets.append(1 if ref.label == POSITIVE_CLASS else 0)
                probs.append(prob)
            rows.append(
                {
                    "eval_id": ref.eval_id,
                    "reference": ref.label,
                    "prediction": label,
                    "valid": label is not None,
                    "correct": hit,
                    "status": status,
                    **({"probability": prob} if prob is not None else {}),
                }
            )

        per_class = {}
        for label in CLASSES:
            if actual[label]:
                tp = correct[label]
                denom = actual[label] + predicted[label]
                per_class[label] = {
                    "support": actual[label],
                    "tp": tp,
                    "fp": predicted[label] - tp,
                    "fn": actual[label] - tp,
                    "f1": (2 * tp / denom) if denom else 0.0,
                }
        n = len(rows)
        macro_f1 = sum(row["f1"] for row in per_class.values()) / len(per_class) if per_class else 0.0
        pos_sup = actual[POSITIVE_CLASS]
        neg_sup = actual[CLASSES[0]]
        sensitivity = correct[POSITIVE_CLASS] / pos_sup if pos_sup else 0.0
        specificity = correct[CLASSES[0]] / neg_sup if neg_sup else 0.0
        acc = correct.total() / n if n else 0.0
        balanced_acc = 0.5 * (sensitivity + specificity) if (pos_sup and neg_sup) else acc
        auroc = _binary_auroc(targets, probs) if has_all_probs else None
        return (
            {
                "metric": "Macro-F1",
                "score": macro_f1,
                "macro_f1": macro_f1,
                "accuracy": correct.total() / n if n else 0.0,
                "balanced_accuracy": balanced_acc,
                "sensitivity": sensitivity,
                "specificity": specificity,
                "auroc": auroc,
                "n": n,
                "correct": correct.total(),
                "invalid": predicted[None],
                "missing": statuses["missing"],
                "statuses": dict(sorted(statuses.items())),
                "per_class": per_class,
            },
            rows,
        )
