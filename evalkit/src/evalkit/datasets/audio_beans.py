"""Multi-label Eastern North American wild bird vocalization detection on BEANS ENAbirds."""

from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import re
from typing import Any

from evalkit.datasets.base import EvalDataset, answer_span

CLASSES = (
    "AMCR", "AMGO", "AMRE", "AMRO", "BAWW", "BCCH", "BGGN", "BHCO", "BHVI", "BLJA",
    "BTNW", "BWWA", "CARW", "COYE", "EATO", "HETH", "HOWA", "KEWA", "LOWA", "NOCA",
    "NOFL", "OVEN", "RBGR", "RBWO", "RCKI", "REVI", "SCTA", "SWTH", "TUTI", "WBNU",
    "WITU", "WOTH", "YBCU",
)
TEST_RECORDINGS = frozenset({
    "Recording_1_Segment_30", "Recording_1_Segment_31", "Recording_1_Segment_32",
    "Recording_1_Segment_33", "Recording_1_Segment_34", "Recording_1_Segment_35",
    "Recording_1_Segment_36",
    "Recording_2_Segment_12", "Recording_2_Segment_13", "Recording_2_Segment_14",
    "Recording_4_Segment_22", "Recording_4_Segment_23", "Recording_4_Segment_24",
    "Recording_4_Segment_25", "Recording_4_Segment_26",
})
WINDOW_SECONDS = 2.0
TEST_ROWS = 2250
REFERENCES_SHA256 = "d1e9ba417509c5095007c7a9d4fc5b2e3096854a9409bfcec1f30fa7936742d0"
_LABELS = {label.casefold(): label for label in CLASSES}
_EMPTY_TOKENS = frozenset({"none", "no bird", "no birds", "no species", "silence", "background"})
_SPLIT_RE = re.compile(r"[,;/\s]+")


@dataclass(frozen=True)
class BioacousticReference:
    eval_id: str
    recording_id: str
    start_sec: float
    end_sec: float
    labels: tuple[str, ...]
    summary: Mapping[str, Any]


def references_digest(references: Sequence[BioacousticReference]) -> str:
    """Deterministic SHA-256 fingerprint over ordered test window references."""
    payload = [
        (ref.eval_id, ref.recording_id, round(ref.start_sec, 3), round(ref.end_sec, 3), list(ref.labels))
        for ref in references
    ]
    return hashlib.sha256(json.dumps(payload, separators=(",", ":")).encode("utf-8")).hexdigest()


def parse_species_answer(content: str) -> frozenset[str] | None:
    """Parse a deterministic species code set or NONE from the final answer span."""
    span = answer_span(content).strip()
    if not span:
        return None
    normalized = " ".join(span.casefold().split())
    if normalized in _EMPTY_TOKENS:
        return frozenset()
    tokens = [tok for tok in _SPLIT_RE.split(span) if tok]
    if not tokens:
        return None
    parsed: set[str] = set()
    for token in tokens:
        label = _LABELS.get(token.casefold())
        if label is None:
            return None
        parsed.add(label)
    return frozenset(parsed)


def load_audio_beans(path: Path) -> list[BioacousticReference]:
    """Read and verify the frozen recording-disjoint BEANS ENAbirds test split."""
    refs: list[BioacousticReference] = []
    seen: set[str] = set()
    with Path(path).open(encoding="utf-8") as stream:
        for lineno, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
                eval_id = str(record["eval_id"])
                recording_id = str(record["recording_id"])
                start_sec = float(record["start_sec"])
                end_sec = float(record["end_sec"])
                raw_labels = record["labels"]
                summary = record.get("summary", {})
            except (ValueError, KeyError, TypeError) as exc:
                raise ValueError(f"{path}:{lineno}: malformed audio-beans reference record") from exc
            if eval_id in seen or not eval_id.startswith("audio-beans:"):
                raise ValueError(f"{path}:{lineno}: invalid or duplicate eval_id {eval_id!r}")
            if recording_id not in TEST_RECORDINGS:
                raise ValueError(
                    f"{path}:{lineno}: recording_id {recording_id!r} outside frozen recording-disjoint holdout"
                )
            if abs((end_sec - start_sec) - WINDOW_SECONDS) > 1e-3 or start_sec < 0:
                raise ValueError(f"{path}:{lineno}: invalid window [{start_sec}, {end_sec}]")
            if not isinstance(raw_labels, list) or not isinstance(summary, dict):
                raise ValueError(f"{path}:{lineno}: labels must be a list and summary must be a dict")
            labels = tuple(sorted({str(lbl) for lbl in raw_labels}))
            if len(labels) != len(raw_labels) or any(lbl not in CLASSES for lbl in labels):
                raise ValueError(f"{path}:{lineno}: invalid or duplicate species labels {raw_labels!r}")
            seen.add(eval_id)
            refs.append(BioacousticReference(eval_id, recording_id, start_sec, end_sec, labels, summary))
    if len(refs) != TEST_ROWS:
        raise ValueError(f"{path}: expected {TEST_ROWS} frozen audio-beans test items, got {len(refs)}")
    digest = references_digest(refs)
    if digest != REFERENCES_SHA256:
        raise ValueError(f"{path} is not the frozen audio-beans test split (digest {digest})")
    return refs


class AudioBeans(EvalDataset[BioacousticReference]):
    name = "audio-beans"
    protocol = "beans-enabirds-v1"

    def load(self, references: Path) -> list[BioacousticReference]:
        return load_audio_beans(references)

    def metadata(self, references: Sequence[BioacousticReference]) -> dict[str, Any]:
        return {
            "source": {
                "publisher": "Earth Species Project BEANS / Chronister et al. (2021) Powdermill Nature Reserve",
                "dataset": "BEANS ENAbirds (DBD-research-group/beans_enabirds)",
                "window_seconds": WINDOW_SECONDS,
                "split": (
                    "strictly recording-disjoint chronological split across 77 five-minute field recordings "
                    "(47 train / 15 val / 15 frozen test; non-overlapping 2.0s spectrogram windows)"
                ),
            },
            "references_sha256": REFERENCES_SHA256 or references_digest(references),
            "classes": list(CLASSES),
            "test_recordings": sorted(TEST_RECORDINGS),
            "rules": {
                "parse": "case-insensitive comma/whitespace-separated species codes or NONE in the final answer span",
                "status": "only ok replies are parsed; missing, non-ok, or invalid replies score as empty/incorrect",
                "macro_f1": "unweighted mean of per-species F1 over classes with positive support in scored rows",
            },
        }

    def score_items(
        self,
        references: Sequence[BioacousticReference],
        predictions: Mapping[str, Mapping[str, Any]],
        *,
        workers: int = 1,
    ) -> tuple[dict[str, Any], list[dict[str, Any]]]:
        rows: list[dict[str, Any]] = []
        statuses: Counter[str] = Counter()
        actual: Counter[str] = Counter()
        predicted: Counter[str] = Counter()
        tp_counts: Counter[str] = Counter()
        invalid = 0
        exact = 0
        sample_f1_sum = 0.0

        for ref in references:
            record = predictions.get(ref.eval_id)
            status = str(record.get("status", "ok")) if record is not None else "missing"
            content = record.get("content") if record is not None else None
            parsed = parse_species_answer(content) if status == "ok" and isinstance(content, str) else None
            statuses[status] += 1
            valid = parsed is not None
            if not valid and status != "missing":
                invalid += 1
            pred_set = parsed if parsed is not None else frozenset()
            ref_set = frozenset(ref.labels)

            for lbl in ref_set:
                actual[lbl] += 1
            for lbl in pred_set:
                predicted[lbl] += 1
            hits = ref_set & pred_set
            for lbl in hits:
                tp_counts[lbl] += 1

            is_exact = valid and (pred_set == ref_set)
            exact += int(is_exact)
            if not valid:
                item_f1 = 0.0
            elif not ref_set and not pred_set:
                item_f1 = 1.0
            else:
                denom = len(ref_set) + len(pred_set)
                item_f1 = (2.0 * len(hits) / denom) if denom else 0.0
            sample_f1_sum += item_f1

            rows.append({
                "eval_id": ref.eval_id,
                "recording_id": ref.recording_id,
                "start_sec": ref.start_sec,
                "end_sec": ref.end_sec,
                "reference": list(ref.labels),
                "prediction": sorted(pred_set) if valid else None,
                "valid": valid,
                "exact_match": is_exact,
                "sample_f1": item_f1,
                "status": status,
            })

        per_class: dict[str, dict[str, Any]] = {}
        for label in CLASSES:
            if actual[label]:
                tp = tp_counts[label]
                fp = predicted[label] - tp
                fn = actual[label] - tp
                denom = actual[label] + predicted[label]
                per_class[label] = {
                    "support": actual[label],
                    "tp": tp,
                    "fp": fp,
                    "fn": fn,
                    "precision": tp / predicted[label] if predicted[label] else 0.0,
                    "recall": tp / actual[label],
                    "f1": (2.0 * tp / denom) if denom else 0.0,
                }

        n = len(rows)
        macro_f1 = sum(row["f1"] for row in per_class.values()) / len(per_class) if per_class else 0.0
        total_tp = tp_counts.total()
        total_actual = actual.total()
        total_pred = predicted.total()
        micro_f1 = (2.0 * total_tp / (total_actual + total_pred)) if (total_actual + total_pred) else 1.0
        return {
            "metric": "Macro-F1",
            "score": macro_f1,
            "macro_f1": macro_f1,
            "micro_f1": micro_f1,
            "sample_f1": sample_f1_sum / n if n else 0.0,
            "exact_match": exact / n if n else 0.0,
            "n": n,
            "exact_matches": exact,
            "invalid": invalid,
            "missing": statuses["missing"],
            "statuses": dict(sorted(statuses.items())),
            "per_class": per_class,
        }, rows
