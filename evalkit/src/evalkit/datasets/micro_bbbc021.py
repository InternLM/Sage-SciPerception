"""Mechanism-of-Action classification on compound- and plate-disjoint BBBC021 microscopy FOVs."""

from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from typing import Any

from evalkit.datasets.base import EvalDataset, answer_span

CLASSES = (
    "Actin disruptors",
    "Aurora kinase inhibitors",
    "Cholesterol-lowering",
    "DNA damage",
    "DNA replication",
    "Eg5 inhibitors",
    "Epithelial",
    "Kinase inhibitors",
    "Microtubule destabilizers",
    "Microtubule stabilizers",
    "Protein degradation",
    "Protein synthesis",
)
TEST_ROWS = 392
REFERENCES_SHA256 = "82d07353e340c3e25da9713d267f74e1fa27aaa70733344877f8842dd2e69a13"
_LABELS = {label.casefold(): label for label in CLASSES}


@dataclass(frozen=True)
class FovReference:
    eval_id: str
    label: str
    compound: str = ""
    plate: str = ""


def load_micro_bbbc021(path: Path) -> list[FovReference]:
    """Read frozen BBBC021 holdout FOV references from JSONL and verify the ordered split digest."""
    rows: list[FovReference] = []
    seen: set[str] = set()
    for line_no, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not raw.strip():
            continue
        try:
            record = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise ValueError(f"{path}:{line_no}: invalid JSON record") from exc
        if not isinstance(record, dict) or "eval_id" not in record or "moa" not in record:
            raise ValueError(f"{path}:{line_no}: expected BBBC021 record with eval_id and moa")
        eval_id = str(record["eval_id"])
        label = str(record["moa"])
        if label not in CLASSES:
            raise ValueError(f"{path}:{line_no}: unknown BBBC021 MoA label {label!r}")
        if eval_id in seen:
            raise ValueError(f"{path}:{line_no}: duplicate eval_id {eval_id!r}")
        seen.add(eval_id)
        rows.append(
            FovReference(
                eval_id=eval_id,
                label=label,
                compound=str(record.get("compound", "")),
                plate=str(record.get("plate", "")),
            )
        )
    if len(rows) != TEST_ROWS:
        raise ValueError(f"{path}: expected {TEST_ROWS} labeled BBBC021 holdout FOVs, got {len(rows)}")
    pairs = [(row.eval_id, row.label) for row in rows]
    digest = hashlib.sha256(json.dumps(pairs, separators=(",", ":")).encode()).hexdigest()
    if digest != REFERENCES_SHA256:
        raise ValueError(f"{path} is not the frozen BBBC021 holdout split (digest {digest})")
    return rows


class MicroBbbc021(EvalDataset[FovReference]):
    name = "micro-bbbc021"
    protocol = "bbbc021-moa-v1"

    def load(self, references: Path) -> list[FovReference]:
        return load_micro_bbbc021(references)

    def metadata(self, references: Sequence[FovReference]) -> dict[str, Any]:
        return {
            "source": {
                "publisher": "Broad Institute (BBBC021 v1)",
                "dataset": "BBBC021",
                "split": "compound-disjoint and plate-disjoint holdout (12 unseen compounds, 19 unseen plates)",
                "label_field": "moa",
            },
            "references_sha256": REFERENCES_SHA256,
            "classes": list(CLASSES),
            "rules": {
                "parse": "case-insensitive exact MoA class name in the final answer span",
                "status": "only ok replies are parsed; missing or invalid replies count as incorrect",
                "macro_f1": "unweighted mean of F1 over reference classes present in the scored rows",
            },
        }

    def score_items(
        self,
        references: Sequence[FovReference],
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
