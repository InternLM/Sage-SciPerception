"""Subject-disjoint physical activity recognition on PAMAP2 multi-axis IMU and heart-rate sensors."""

from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from typing import Any

from evalkit.datasets.base import EvalDataset, answer_span

CLASSES = (
    "lying",
    "sitting",
    "standing",
    "walking",
    "running",
    "cycling",
    "Nordic walking",
    "ascending stairs",
    "descending stairs",
    "vacuum cleaning",
    "ironing",
    "rope jumping",
)
ACTIVITY_IDS: Mapping[int, str] = {
    1: "lying",
    2: "sitting",
    3: "standing",
    4: "walking",
    5: "running",
    6: "cycling",
    7: "Nordic walking",
    12: "ascending stairs",
    13: "descending stairs",
    16: "vacuum cleaning",
    17: "ironing",
    24: "rope jumping",
}
CHANNEL_GROUPS = ("wrist_imu", "chest_imu", "ankle_imu", "heart_rate")
SAMPLE_RATE_HZ = 100
WINDOW_SAMPLES = 512
TEST_SUBJECTS = frozenset({105, 106})
TEST_ROWS = 1003
REFERENCES_SHA256 = "8b9acfe2be0467c38f93c2ea52133ca1e6b8d31c984b5f04bf5a0c3f13a757b1"
_LABELS = {label.casefold(): label for label in CLASSES}


@dataclass(frozen=True)
class SensorReference:
    eval_id: str
    subject_id: int
    start_time_s: float
    end_time_s: float
    label: str
    summary: Mapping[str, Any]


def references_digest(references: Sequence[SensorReference]) -> str:
    pairs = [
        (ref.eval_id, ref.subject_id, round(ref.start_time_s, 3), ref.label)
        for ref in references
    ]
    return hashlib.sha256(json.dumps(pairs, separators=(",", ":")).encode()).hexdigest()


def load_sensor_pamap2(path: Path) -> list[SensorReference]:
    """Read and verify the frozen subject-disjoint PAMAP2 physical activity test split."""
    refs: list[SensorReference] = []
    seen: set[str] = set()
    with Path(path).open(encoding="utf-8") as stream:
        for lineno, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
                eval_id = str(record["eval_id"])
                subject_id = int(record["subject_id"])
                start_time_s = float(record["start_time_s"])
                end_time_s = float(record["end_time_s"])
                label = str(record["label"])
                window_samples = int(record["window_samples"])
                sample_rate_hz = int(record["sample_rate_hz"])
                summary = record.get("summary", {})
            except (ValueError, KeyError, TypeError) as exc:
                raise ValueError(f"{path}:{lineno}: malformed sensor-pamap2 reference record") from exc
            if eval_id in seen or not eval_id.startswith("sensor-pamap2:"):
                raise ValueError(f"{path}:{lineno}: invalid or duplicate eval_id {eval_id!r}")
            if (
                label not in CLASSES
                or window_samples != WINDOW_SAMPLES
                or sample_rate_hz != SAMPLE_RATE_HZ
                or not isinstance(summary, dict)
            ):
                raise ValueError(f"{path}:{lineno}: invalid label, window_samples, sample_rate_hz, or summary")
            if subject_id not in TEST_SUBJECTS:
                raise ValueError(
                    f"{path}:{lineno}: subject_id {subject_id} outside frozen test subjects {sorted(TEST_SUBJECTS)}"
                )
            seen.add(eval_id)
            refs.append(SensorReference(eval_id, subject_id, start_time_s, end_time_s, label, summary))
    if len(refs) != TEST_ROWS:
        raise ValueError(f"{path}: expected {TEST_ROWS} frozen sensor-pamap2 test items, got {len(refs)}")
    digest = references_digest(refs)
    if digest != REFERENCES_SHA256:
        raise ValueError(f"{path} is not the frozen sensor-pamap2 test split (digest {digest})")
    return refs


class SensorPamap2(EvalDataset[SensorReference]):
    name = "sensor-pamap2"
    protocol = "pamap2-har-subject-disjoint-v1"

    def load(self, references: Path) -> list[SensorReference]:
        return load_sensor_pamap2(references)

    def metadata(self, references: Sequence[SensorReference]) -> dict[str, Any]:
        return {
            "source": {
                "publisher": "UCI ML Repository #231 (PAMAP2 Physical Activity Monitoring)",
                "sampling_rate_hz": SAMPLE_RATE_HZ,
                "window_samples": WINDOW_SAMPLES,
                "channel_groups": list(CHANNEL_GROUPS),
                "split": f"subject-disjoint holdout test subjects {sorted(TEST_SUBJECTS)}",
            },
            "references_sha256": REFERENCES_SHA256,
            "classes": list(CLASSES),
            "rules": {
                "parse": "case-insensitive exact activity label in the final answer span",
                "status": "only ok replies are parsed; missing or non-ok replies count as incorrect",
                "macro_f1": "unweighted mean of F1 over reference classes present in the scored rows",
            },
        }

    def score_items(
        self,
        references: Sequence[SensorReference],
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
                "start_time_s": ref.start_time_s,
                "end_time_s": ref.end_time_s,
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
