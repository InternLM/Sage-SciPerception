"""Open Catalyst OC20 IS2RE out-of-domain adsorption energy prediction in eV."""

from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
from typing import Any

from evalkit.datasets.base import EvalDataset, answer_span

PROPERTY = "adsorption_energy"
TEST_ROWS = 2_000
REFERENCES_SHA256 = "b997d2f04486f8365e346f73c4ad4b2aa0ab7ad50e732cd7218170af89fecbea"
QUESTION = (
    "Predict the DFT-relaxed adsorption energy of this catalyst-adsorbate 3D atomic system in eV "
    "(OC20 RPBE convention). Reason briefly and return <answer>numeric_value</answer>."
)


@dataclass(frozen=True)
class AdsorptionReference:
    eval_id: str
    value: float
    catalyst_formula: str = ""
    adsorbate_formula: str = ""
    miller_index: str = ""
    ood_split: str = ""
    equation: str = ""


def parse_energy(content: str) -> float | None:
    """Parse a finite numeric adsorption energy (eV) from the final answer span."""
    try:
        decoded = json.loads(answer_span(content))
        if isinstance(decoded, dict):
            decoded = decoded.get("value")
        if isinstance(decoded, bool):
            return None
        value = float(decoded)
    except (ValueError, TypeError, OverflowError):
        return None
    return value if math.isfinite(value) else None


def regression(n: int, pairs: Sequence[tuple[float, float]]) -> dict[str, Any]:
    """Compute OC20 regression metrics (MAD/MAE, MAE, RMSE, R2, coverage) on finite predictions."""
    scored = len(pairs)
    if not scored:
        return {
            "n": n,
            "scored": 0,
            "coverage": 0.0,
            "mae": None,
            "rmse": None,
            "r2": None,
            "mad": None,
            "mad_mae": None,
        }
    mean = sum(target for target, _ in pairs) / scored
    mae = sum(abs(target - pred) for target, pred in pairs) / scored
    mse = sum((target - pred) ** 2 for target, pred in pairs) / scored
    total = sum((target - mean) ** 2 for target, _ in pairs)
    mad = sum(abs(target - mean) for target, _ in pairs) / scored
    return {
        "n": n,
        "scored": scored,
        "coverage": scored / n,
        "mae": mae,
        "rmse": math.sqrt(mse),
        "r2": 1.0 - (mse * scored) / total if total else None,
        "mad": mad,
        "mad_mae": mad / mae if mae else None,
    }


def load_cat_oc20(path: Path) -> list[AdsorptionReference]:
    """Load and SHA-256 verify the frozen OC20 IS2RE OOD adsorption energy reference JSONL."""
    frozen: list[AdsorptionReference] = []
    seen: set[str] = set()
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            if not line.strip():
                continue
            row = json.loads(line)
            eval_id, target = row["eval_id"], row["reference"]
            if not isinstance(eval_id, str) or not eval_id or eval_id in seen:
                raise ValueError(f"invalid or duplicate OC20 eval_id: {eval_id!r}")
            if row.get("task_type") not in (None, "main", PROPERTY):
                raise ValueError(f"{eval_id}: expected {PROPERTY} reference")
            if not isinstance(target, (float, int)) or isinstance(target, bool) or not math.isfinite(target):
                raise ValueError(f"{eval_id}: expected finite adsorption energy, got {target!r}")
            frozen.append(
                AdsorptionReference(
                    eval_id=eval_id,
                    value=float(target),
                    catalyst_formula=str(row.get("catalyst_formula") or ""),
                    adsorbate_formula=str(row.get("adsorbate_formula") or ""),
                    miller_index=str(row.get("miller_index") or ""),
                    ood_split=str(row.get("ood_split") or ""),
                    equation=str(row.get("equation") or ""),
                )
            )
            seen.add(eval_id)
    if len(frozen) != TEST_ROWS:
        raise ValueError(f"{path}: expected {TEST_ROWS} frozen OC20 test systems, got {len(frozen)}")
    pairs = [[ref.eval_id, ref.value] for ref in frozen]
    digest = hashlib.sha256(json.dumps(pairs, separators=(",", ":")).encode()).hexdigest()
    if digest != REFERENCES_SHA256:
        raise ValueError(f"{path} is not the frozen OC20 test split (digest {digest})")
    return frozen


class CatOc20(EvalDataset[AdsorptionReference]):
    name = "cat-oc20"
    protocol = "oc20-is2re-ood-v1"

    def load(self, references: Path) -> list[AdsorptionReference]:
        return load_cat_oc20(references)

    def metadata(self, references: Sequence[AdsorptionReference]) -> dict[str, Any]:
        split_counts = dict(sorted(Counter(ref.ood_split or "unspecified" for ref in references).items()))
        return {
            "source": {
                "publisher": "Open Catalyst 2020 (Chanussot et al. 2021 / Entalpic/LeMat-Cat-oc20)",
                "split": "official OC20 IS2RE out-of-domain holdout (0 catalyst/adsorbate/ID overlap)",
                "file": "test_references.jsonl",
            },
            "references_sha256": REFERENCES_SHA256,
            "reference_rows": len(references),
            "ood_split_counts": split_counts,
            "units": "eV",
            "property": PROPERTY,
            "primary_metric": "mad_mae",
            "secondary_metric": "mae",
            "missing_prediction_policy": "metrics on finite ok predictions; coverage and statuses are reported",
        }

    def score_items(
        self,
        references: Sequence[AdsorptionReference],
        predictions: Mapping[str, Mapping[str, Any]],
        *,
        workers: int = 1,
    ) -> tuple[dict[str, Any], list[dict[str, Any]]]:
        pairs: list[tuple[float, float]] = []
        split_pairs: dict[str, list[tuple[float, float]]] = defaultdict(list)
        split_totals: Counter[str] = Counter()
        rows: list[dict[str, Any]] = []
        statuses: Counter[str] = Counter()
        invalid = 0
        for ref in references:
            split_key = ref.ood_split or "unspecified"
            split_totals[split_key] += 1
            record = predictions.get(ref.eval_id)
            status = str(record.get("status", "ok")) if record is not None else "missing"
            statuses[status] += 1
            content = record.get("content") if record is not None else None
            value = parse_energy(content) if status == "ok" and isinstance(content, str) else None
            if value is not None:
                pairs.append((ref.value, value))
                split_pairs[split_key].append((ref.value, value))
            elif status != "missing":
                invalid += 1
            rows.append({
                "eval_id": ref.eval_id,
                "ood_split": ref.ood_split,
                "reference": ref.value,
                "prediction": value,
                "abs_error": None if value is None else abs(ref.value - value),
                "status": status,
            })
        stats = regression(len(references), pairs)
        summary: dict[str, Any] = {
            "metric": "MAD/MAE",
            "score": stats["mad_mae"],
            **stats,
            "invalid": invalid,
            "missing": statuses["missing"],
            "statuses": dict(sorted(statuses.items())),
        }
        if len(split_totals) > 1 or ("unspecified" not in split_totals and split_totals):
            summary["by_split"] = {
                key: regression(total, split_pairs[key])
                for key, total in sorted(split_totals.items())
            }
        return summary, rows
