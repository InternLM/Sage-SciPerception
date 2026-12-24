"""Resting-state fMRI diagnostic classification on the ABIDE PCP Craddock-400 subject-disjoint split."""

from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from typing import Any

from evalkit.datasets.base import EvalDataset, answer_span

CLASSES = ("TC", "ASD")
TEST_ROWS = 307
REFERENCES_SHA256 = "a30354f727383ad75e8cf7f0460a6d0328651647961ceb9fb8470cf669df14ce"
_LABELS = {label.casefold(): label for label in CLASSES}


@dataclass(frozen=True)
class FmriReference:
    eval_id: str
    subject_id: str
    site_id: str
    label: str
    summary: Mapping[str, Any]


def load_neuro_fmri(path: Path) -> list[FmriReference]:
    """Read and verify the frozen strictly subject-disjoint ABIDE PCP CC400 test split."""
    refs: list[FmriReference] = []
    seen_ids: set[str] = set()
    seen_subjects: set[str] = set()
    with Path(path).open(encoding="utf-8") as stream:
        for lineno, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
                eval_id = str(record["eval_id"])
                subject_id = str(record["subject_id"])
                site_id = str(record["site_id"])
                label = str(record["label"])
                summary = record.get("summary", {})
            except (ValueError, KeyError, TypeError) as exc:
                raise ValueError(f"{path}:{lineno}: malformed neuro-fmri reference record") from exc
            if eval_id in seen_ids or not eval_id.startswith("neuro-fmri:"):
                raise ValueError(f"{path}:{lineno}: invalid or duplicate eval_id {eval_id!r}")
            if not subject_id or subject_id in seen_subjects:
                raise ValueError(f"{path}:{lineno}: invalid or duplicate subject_id {subject_id!r}")
            if not site_id or label not in CLASSES or not isinstance(summary, dict):
                raise ValueError(f"{path}:{lineno}: invalid site_id, label, or summary")
            seen_ids.add(eval_id)
            seen_subjects.add(subject_id)
            refs.append(FmriReference(eval_id, subject_id, site_id, label, summary))
    if len(refs) != TEST_ROWS:
        raise ValueError(f"{path}: expected {TEST_ROWS} frozen neuro-fmri test subjects, got {len(refs)}")
    pairs = [(ref.eval_id, ref.subject_id, ref.site_id, ref.label) for ref in refs]
    digest = hashlib.sha256(json.dumps(pairs, separators=(",", ":")).encode()).hexdigest()
    if digest != REFERENCES_SHA256:
        raise ValueError(f"{path} is not the frozen neuro-fmri test split (digest {digest})")
    return refs


class NeuroFmri(EvalDataset[FmriReference]):
    name = "neuro-fmri"
    protocol = "abide-pcp-cc400-v1"

    def load(self, references: Path) -> list[FmriReference]:
        return load_neuro_fmri(references)

    def metadata(self, references: Sequence[FmriReference]) -> dict[str, Any]:
        return {
            "source": {
                "publisher": "ABIDE Preprocessed Connectomes Project (PCP)",
                "dataset": "ABIDE-I CPAC filt_global Craddock-400 (392 ROIs)",
                "split": "strictly subject-disjoint 60/10/30 stratified by (site_id, diagnosis)",
                "sites": len({ref.site_id for ref in references}),
            },
            "references_sha256": REFERENCES_SHA256,
            "classes": list(CLASSES),
            "rules": {
                "parse": "case-insensitive exact diagnostic label (TC or ASD) in the final answer span",
                "status": "only ok replies are parsed; missing or non-ok replies count as incorrect",
                "macro_f1": "unweighted mean of F1 over reference classes present in the scored rows",
            },
        }

    def score_items(
        self,
        references: Sequence[FmriReference],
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
                "subject_id": ref.subject_id,
                "site_id": ref.site_id,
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
        return {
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
        }, rows
