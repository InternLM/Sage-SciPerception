"""72-hour ahead Euro-Atlantic 500 hPa synoptic regime forecast on WeatherBench2 ERA5 5.625-deg grids."""

from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from typing import Any

from evalkit.datasets.base import EvalDataset, answer_span

CLASSES = ("NAO+", "NAO-", "Atlantic Ridge", "Scandinavian Blocking")
TEST_YEARS = frozenset({2019, 2020})
TEST_ROWS = 1448
LEAD_HOURS = 72
REFERENCES_SHA256 = "28d7c59266a33dab87f00625f3f0a2a85e4c6047f79997568596dd17512a71af"
_LABELS = {label.casefold(): label for label in CLASSES}


@dataclass(frozen=True)
class SynopticReference:
    eval_id: str
    init_time: str
    target_time: str
    label: str
    summary: Mapping[str, Any]


def load_weather_era5(path: Path) -> list[SynopticReference]:
    """Read and verify the frozen 2019-2020 WeatherBench2 ERA5 synoptic forecast test split."""
    refs: list[SynopticReference] = []
    seen: set[str] = set()
    with Path(path).open(encoding="utf-8") as stream:
        for lineno, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
                eval_id = str(record["eval_id"])
                init_time = str(record["init_time"])
                target_time = str(record["target_time"])
                label = str(record["label"])
                lead_hours = int(record["lead_hours"])
                summary = record.get("summary", {})
            except (ValueError, KeyError, TypeError) as exc:
                raise ValueError(f"{path}:{lineno}: malformed weather-era5 reference record") from exc
            if eval_id in seen or not eval_id.startswith("weather-era5:"):
                raise ValueError(f"{path}:{lineno}: invalid or duplicate eval_id {eval_id!r}")
            if label not in CLASSES or lead_hours != LEAD_HOURS or not isinstance(summary, dict):
                raise ValueError(f"{path}:{lineno}: invalid label, lead_hours, or summary")
            year = int(init_time[:4])
            if year not in TEST_YEARS:
                raise ValueError(
                    f"{path}:{lineno}: init_time year {year} outside frozen test years {sorted(TEST_YEARS)}"
                )
            seen.add(eval_id)
            refs.append(SynopticReference(eval_id, init_time, target_time, label, summary))
    if len(refs) != TEST_ROWS:
        raise ValueError(f"{path}: expected {TEST_ROWS} frozen weather-era5 test items, got {len(refs)}")
    pairs = [(ref.eval_id, ref.init_time, ref.target_time, ref.label) for ref in refs]
    digest = hashlib.sha256(json.dumps(pairs, separators=(",", ":")).encode()).hexdigest()
    if digest != REFERENCES_SHA256:
        raise ValueError(f"{path} is not the frozen weather-era5 test split (digest {digest})")
    return refs


class WeatherEra5(EvalDataset[SynopticReference]):
    name = "weather-era5"
    protocol = "weatherbench2-synoptic-v1"

    def load(self, references: Path) -> list[SynopticReference]:
        return load_weather_era5(references)

    def metadata(self, references: Sequence[SynopticReference]) -> dict[str, Any]:
        return {
            "source": {
                "publisher": "Google Research WeatherBench2 / ECMWF ERA5",
                "dataset": "1959-2023_01_10-6h-64x32_equiangular_conservative.zarr",
                "grid": "5.625-deg equiangular (32 lat x 64 lon)",
                "lead_hours": LEAD_HOURS,
                "split": "train <= 2017 / val 2018 / frozen test 2019-2020 (14-day boundary buffers)",
            },
            "references_sha256": REFERENCES_SHA256,
            "classes": list(CLASSES),
            "rules": {
                "parse": "case-insensitive exact regime label in the final answer span",
                "status": "only ok replies are parsed; missing or non-ok replies count as incorrect",
                "macro_f1": "unweighted mean of F1 over reference classes present in the scored rows",
            },
        }

    def score_items(
        self,
        references: Sequence[SynopticReference],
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
                "init_time": ref.init_time,
                "target_time": ref.target_time,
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
