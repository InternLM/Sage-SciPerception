"""Primary microconstituent classification on specimen-disjoint UHCSDB SEM micrographs."""

from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from typing import Any

from evalkit.datasets.base import EvalDataset, answer_span

CLASSES = (
    "martensite",
    "network",
    "pearlite",
    "pearlite+spheroidite",
    "pearlite+widmanstatten",
    "spheroidite",
    "spheroidite+widmanstatten",
)
TEST_ROWS = 231
REFERENCES_SHA256 = "f940f0f96c956d5dd5a915ea82ec0a0482ef81eea5c86671914a323f3677c951"
_LABELS = {label.casefold(): label for label in CLASSES}


@dataclass(frozen=True)
class MicrographReference:
    eval_id: str
    label: str
    sample_key: int | None = None
    specimen_label: str = ""


def load_em_uhcsdb(path: Path) -> list[MicrographReference]:
    """Read frozen UHCSDB holdout micrograph references from JSONL and verify the ordered split digest."""
    rows: list[MicrographReference] = []
    seen: set[str] = set()
    for line_no, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not raw.strip():
            continue
        try:
            record = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise ValueError(f"{path}:{line_no}: invalid JSON record") from exc
        if not isinstance(record, dict) or "eval_id" not in record or "primary_microconstituent" not in record:
            raise ValueError(
                f"{path}:{line_no}: expected UHCSDB record with eval_id and primary_microconstituent"
            )
        eval_id = str(record["eval_id"])
        label = str(record["primary_microconstituent"])
        if label not in CLASSES:
            raise ValueError(f"{path}:{line_no}: unknown UHCSDB microconstituent label {label!r}")
        if eval_id in seen:
            raise ValueError(f"{path}:{line_no}: duplicate eval_id {eval_id!r}")
        seen.add(eval_id)
        raw_sk = record.get("sample_key")
        sample_key = int(raw_sk) if raw_sk is not None else None
        rows.append(
            MicrographReference(
                eval_id=eval_id,
                label=label,
                sample_key=sample_key,
                specimen_label=str(record.get("specimen_label", "")),
            )
        )
    if len(rows) != TEST_ROWS:
        raise ValueError(f"{path}: expected {TEST_ROWS} labeled UHCSDB holdout micrographs, got {len(rows)}")
    pairs = [(row.eval_id, row.label) for row in rows]
    digest = hashlib.sha256(json.dumps(pairs, separators=(",", ":")).encode("utf-8")).hexdigest()
    if digest != REFERENCES_SHA256:
        raise ValueError(f"{path} is not the frozen UHCSDB holdout split (digest {digest})")
    return rows


class EmUhcsdb(EvalDataset[MicrographReference]):
    name = "em-uhcsdb"
    protocol = "uhcsdb-microconstituent-v1"

    def load(self, references: Path) -> list[MicrographReference]:
        return load_em_uhcsdb(references)

    def metadata(self, references: Sequence[MicrographReference]) -> dict[str, Any]:
        return {
            "source": {
                "publisher": "Carnegie Mellon University / NIST (UHCSDB, Hecht et al. 2017)",
                "dataset": "UHCSDB",
                "split": "specimen-disjoint holdout (12 unseen physical steel specimens, 231 SEM micrographs)",
                "label_field": "primary_microconstituent",
            },
            "references_sha256": REFERENCES_SHA256,
            "classes": list(CLASSES),
            "rules": {
                "parse": "case-insensitive exact primary microconstituent class name in the final answer span",
                "status": "only ok replies are parsed; missing or invalid replies count as incorrect",
                "macro_f1": "unweighted mean of F1 over reference classes present in the scored rows",
            },
        }

    def score_items(
        self,
        references: Sequence[MicrographReference],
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
