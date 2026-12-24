"""Multispectral Sentinel-2 land-use/land-cover classification on spatially disjoint EuroSAT-MS scenes."""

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
    "AnnualCrop",
    "Forest",
    "HerbaceousVegetation",
    "Highway",
    "Industrial",
    "Pasture",
    "PermanentCrop",
    "Residential",
    "River",
    "SeaLake",
)
TEST_ROWS = 5400
TEST_MIN_LON = 17.41
REFERENCES_SHA256 = "17d7ba70fa67af46fcec48c2b8c13eaa00f8dd264a378783aa34c750c7d4070d"
_LABELS = {label.casefold(): label for label in CLASSES}


@dataclass(frozen=True)
class SceneReference:
    eval_id: str
    scene_id: str
    label: str
    split: str
    crs: str
    lon: float
    lat: float
    summary: Mapping[str, Any]


def references_digest(references: Sequence[SceneReference]) -> str:
    """Deterministic SHA-256 fingerprint over ordered `(eval_id, scene_id, label)` triples."""
    triples = [(ref.eval_id, ref.scene_id, ref.label) for ref in references]
    return hashlib.sha256(json.dumps(triples, separators=(",", ":")).encode("utf-8")).hexdigest()


def load_eo_eurosat(path: Path) -> list[SceneReference]:
    """Read and verify the frozen geographically disjoint EuroSAT-MS (13-band Sentinel-2) test split."""
    refs: list[SceneReference] = []
    seen_eval: set[str] = set()
    seen_scene: set[str] = set()
    with Path(path).open(encoding="utf-8") as stream:
        for lineno, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
                eval_id = str(record["eval_id"])
                scene_id = str(record["scene_id"])
                label = str(record["label"])
                split = str(record["split"])
                crs = str(record.get("crs", ""))
                lon = float(record["lon"])
                lat = float(record["lat"])
                summary = record.get("summary", {})
            except (ValueError, KeyError, TypeError) as exc:
                raise ValueError(f"{path}:{lineno}: malformed eo-eurosat reference record") from exc
            if eval_id in seen_eval or not eval_id.startswith("eo-eurosat:"):
                raise ValueError(f"{path}:{lineno}: invalid or duplicate eval_id {eval_id!r}")
            if not scene_id or scene_id in seen_scene:
                raise ValueError(f"{path}:{lineno}: invalid or duplicate scene_id {scene_id!r}")
            if label not in CLASSES or not isinstance(summary, dict):
                raise ValueError(f"{path}:{lineno}: invalid label or summary")
            if split != "test":
                raise ValueError(f"{path}:{lineno}: split {split!r} is not frozen test split")
            if not (math.isfinite(lon) and math.isfinite(lat)):
                raise ValueError(f"{path}:{lineno}: non-finite coordinates ({lon}, {lat})")
            if lon < TEST_MIN_LON:
                raise ValueError(f"{path}:{lineno}: longitude {lon} below frozen eastern test boundary {TEST_MIN_LON}")
            seen_eval.add(eval_id)
            seen_scene.add(scene_id)
            refs.append(SceneReference(eval_id, scene_id, label, split, crs, lon, lat, summary))
    if len(refs) != TEST_ROWS:
        raise ValueError(f"{path}: expected {TEST_ROWS} frozen eo-eurosat test items, got {len(refs)}")
    digest = references_digest(refs)
    if digest != REFERENCES_SHA256:
        raise ValueError(f"{path} is not the frozen eo-eurosat test split (digest {digest})")
    return refs


class EoEurosat(EvalDataset[SceneReference]):
    name = "eo-eurosat"
    protocol = "eurosat-ms-spatial-v1"

    def load(self, references: Path) -> list[SceneReference]:
        return load_eo_eurosat(references)

    def metadata(self, references: Sequence[SceneReference]) -> dict[str, Any]:
        return {
            "source": {
                "publisher": "DFKI / TorchGeo (EuroSAT-MS 13-band Sentinel-2)",
                "dataset": "EuroSATallBands.zip",
                "bands": "13 Sentinel-2 L1C multispectral bands (64x64 pixels, 10m native GSD)",
                "split": "official TorchGeo longitude-disjoint spatial split (16,200 train / 5,400 val / 5,400 test)",
            },
            "references_sha256": REFERENCES_SHA256 or references_digest(references),
            "classes": list(CLASSES),
            "rules": {
                "parse": "case-insensitive exact EuroSAT class label in the final answer span",
                "status": "only ok replies are parsed; missing or non-ok replies count as incorrect",
                "macro_f1": "unweighted mean of F1 over reference classes present in the scored rows",
            },
        }

    def score_items(
        self,
        references: Sequence[SceneReference],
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
                "scene_id": ref.scene_id,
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
