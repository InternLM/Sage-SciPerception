"""Spectroscopic redshift estimation on DESI EDR SV3 optical spectra (MultimodalUniverse/desi)."""

from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
from statistics import median
from typing import Any

from evalkit.datasets.base import EvalDataset, answer_span

QUESTION = (
    "Estimate the spectroscopic redshift (z) of this DESI extragalactic source from its optical spectrum "
    "and scientific readout. Reason briefly and return <answer>numeric_value</answer>."
)
TEST_ROWS: int | None = 2048
REFERENCES_SHA256: str | None = "02e9692ebb18c935804778df9562cf9fa682102bfa006f8cea1805683d28d4d1"


@dataclass(frozen=True)
class SpectrumReference:
    eval_id: str
    value: float


def parse_redshift(content: str) -> float | None:
    """Parse a finite redshift number or JSON object from the final answer span."""
    span = answer_span(content)
    if not span:
        return None
    try:
        decoded = json.loads(span)
        if isinstance(decoded, dict):
            decoded = decoded.get("z", decoded.get("redshift", decoded.get("value")))
        if isinstance(decoded, bool):
            return None
        value = float(decoded)
    except (ValueError, TypeError, OverflowError):
        return None
    return value if math.isfinite(value) else None


def references_digest(references: Sequence[SpectrumReference]) -> str:
    """Deterministic SHA-256 fingerprint over ordered `(eval_id, value)` pairs."""
    pairs = [(ref.eval_id, ref.value) for ref in references]
    return hashlib.sha256(json.dumps(pairs, separators=(",", ":")).encode("utf-8")).hexdigest()


def regression_metrics(n: int, pairs: Sequence[tuple[float, float]]) -> dict[str, Any]:
    """Compute regression and astronomy redshift metrics on finite predictions."""
    scored = len(pairs)
    if not scored:
        return {
            "metric": "MAD/MAE",
            "score": None,
            "n": n,
            "scored": 0,
            "coverage": 0.0,
            "mae": None,
            "rmse": None,
            "r2": None,
            "mad_mae": None,
            "sigma_nmad": None,
            "outlier_rate_015": None,
        }
    mean_y = sum(target for target, _ in pairs) / scored
    mae = sum(abs(target - pred) for target, pred in pairs) / scored
    mse = sum((target - pred) ** 2 for target, pred in pairs) / scored
    rmse = math.sqrt(mse)
    total_ss = sum((target - mean_y) ** 2 for target, _ in pairs)
    r2 = 1.0 - (mse * scored) / total_ss if total_ss > 0.0 else None
    mad = sum(abs(target - mean_y) for target, _ in pairs) / scored
    mad_mae = mad / mae if mae > 0.0 else None
    dz_norm = [(pred - target) / (1.0 + target) for target, pred in pairs]
    med_dz = median(dz_norm)
    sigma_nmad = 1.4826 * median(abs(val - med_dz) for val in dz_norm)
    outlier_rate = sum(abs(val) > 0.15 for val in dz_norm) / scored
    return {
        "metric": "MAD/MAE",
        "score": mad_mae,
        "n": n,
        "scored": scored,
        "coverage": scored / n if n else 0.0,
        "mae": mae,
        "rmse": rmse,
        "r2": r2,
        "mad_mae": mad_mae,
        "sigma_nmad": sigma_nmad,
        "outlier_rate_015": outlier_rate,
    }


def load_astro_desi(path: Path) -> list[SpectrumReference]:
    """Load frozen DESI spectroscopic redshift references and verify uniqueness/fingerprint."""
    frozen: list[SpectrumReference] = []
    seen: set[str] = set()
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            if not line.strip():
                continue
            row = json.loads(line)
            eval_id = row.get("eval_id")
            target = row.get("reference")
            if not isinstance(eval_id, str) or not eval_id or eval_id in seen:
                raise ValueError(f"invalid or duplicate astro-desi eval_id: {eval_id!r}")
            if not isinstance(target, (float, int)) or isinstance(target, bool) or not math.isfinite(target):
                raise ValueError(f"{eval_id}: expected finite redshift reference, got {target!r}")
            frozen.append(SpectrumReference(eval_id, float(target)))
            seen.add(eval_id)
    if TEST_ROWS is not None and len(frozen) != TEST_ROWS:
        raise ValueError(f"{path}: expected {TEST_ROWS} frozen astro-desi rows, got {len(frozen)}")
    if REFERENCES_SHA256 is not None:
        digest = references_digest(frozen)
        if digest != REFERENCES_SHA256:
            raise ValueError(f"{path} is not the frozen astro-desi test split (digest {digest})")
    return frozen


class AstroDesi(EvalDataset[SpectrumReference]):
    name = "astro-desi"
    protocol = "astroclip-desi-v1"

    def load(self, references: Path) -> list[SpectrumReference]:
        return load_astro_desi(references)

    def metadata(self, references: Sequence[SpectrumReference]) -> dict[str, Any]:
        return {
            "source": {
                "publisher": "MultimodalUniverse/desi",
                "survey": "DESI EDR SV3",
                "license": "CC BY 4.0",
                "target": "spectroscopic redshift Z (ZWARN clean)",
            },
            "references_sha256": references_digest(references),
            "reference_rows": len(references),
            "units": "dimensionless redshift z",
            "primary_metric": "mad_mae",
            "secondary_metrics": ["r2", "mae", "sigma_nmad", "outlier_rate_015"],
            "rules": {
                "parse": "finite numeric redshift in final answer span (or JSON z/redshift/value)",
                "status": "only ok replies are parsed; missing, truncated, api_error, or invalid count as unscored",
                "missing_prediction_policy": "metrics computed on valid finite predictions; coverage is reported",
            },
        }

    def score_items(
        self,
        references: Sequence[SpectrumReference],
        predictions: Mapping[str, Mapping[str, Any]],
        *,
        workers: int = 1,
    ) -> tuple[dict[str, Any], list[dict[str, Any]]]:
        pairs: list[tuple[float, float]] = []
        rows: list[dict[str, Any]] = []
        statuses: Counter[str] = Counter()
        invalid = 0
        for ref in references:
            record = predictions.get(ref.eval_id)
            status = str(record.get("status", "ok")) if record is not None else "missing"
            content = record.get("content") if record is not None else None
            value = parse_redshift(content) if status == "ok" and isinstance(content, str) else None
            statuses[status] += 1
            if value is not None:
                pairs.append((ref.value, value))
            elif status != "missing":
                invalid += 1
            rows.append({
                "eval_id": ref.eval_id,
                "reference": ref.value,
                "prediction": value,
                "abs_error": abs(value - ref.value) if value is not None else None,
                "valid": value is not None,
                "status": status,
            })
        metrics = regression_metrics(len(references), pairs)
        metrics.update({
            "invalid": invalid,
            "missing": statuses["missing"],
            "statuses": dict(sorted(statuses.items())),
        })
        return metrics, rows
