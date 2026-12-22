"""QM9 3D molecular conformer HOMO-LUMO gap prediction in eV."""

from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
from typing import Any

from evalkit.datasets.base import EvalDataset, answer_span

PROPERTY = "homo_lumo_gap"
TEST_ROWS = 10_000
REFERENCES_SHA256 = "feda698dceb1c4c282e4b46e0f17519781121c2ec12a1efa6dabd53dc7a66f6e"
QUESTION = (
    "Predict the HOMO-LUMO energy gap of this 3D organic molecule in eV "
    "(QM9 DFT B3LYP/6-31G(2df,p) convention). Reason briefly and return <answer>numeric_value</answer>."
)


@dataclass(frozen=True)
class GapReference:
    eval_id: str
    value: float
    smiles: str = ""
    inchi_key: str = ""


def parse_gap(content: str) -> float | None:
    """Parse a finite numeric HOMO-LUMO gap from the final answer span."""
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
    """Compute QM9 regression metrics (MAD/MAE, MAE, RMSE, R2, coverage) on finite predictions."""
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


def load_mol3d_qm9(path: Path) -> list[GapReference]:
    """Load and SHA-256 verify the frozen QM9 HOMO-LUMO gap reference JSONL."""
    frozen: list[GapReference] = []
    seen: set[str] = set()
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            if not line.strip():
                continue
            row = json.loads(line)
            eval_id, target = row["eval_id"], row["reference"]
            if not isinstance(eval_id, str) or not eval_id or eval_id in seen:
                raise ValueError(f"invalid or duplicate QM9 eval_id: {eval_id!r}")
            if row.get("task_type") not in (None, "main", PROPERTY):
                raise ValueError(f"{eval_id}: expected {PROPERTY} reference")
            if not isinstance(target, (float, int)) or isinstance(target, bool) or not math.isfinite(target):
                raise ValueError(f"{eval_id}: expected finite HOMO-LUMO gap, got {target!r}")
            frozen.append(
                GapReference(
                    eval_id=eval_id,
                    value=float(target),
                    smiles=str(row.get("smiles") or ""),
                    inchi_key=str(row.get("inchi_key") or ""),
                )
            )
            seen.add(eval_id)
    if len(frozen) != TEST_ROWS:
        raise ValueError(f"{path}: expected {TEST_ROWS} frozen QM9 test molecules, got {len(frozen)}")
    pairs = [[ref.eval_id, ref.value] for ref in frozen]
    digest = hashlib.sha256(json.dumps(pairs, separators=(",", ":")).encode()).hexdigest()
    if digest != REFERENCES_SHA256:
        raise ValueError(f"{path} is not the frozen QM9 test split (digest {digest})")
    return frozen


class Mol3dQm9(EvalDataset[GapReference]):
    name = "mol3d-qm9"
    protocol = "qm9-3d-gap-v1"

    def load(self, references: Path) -> list[GapReference]:
        return load_mol3d_qm9(references)

    def metadata(self, references: Sequence[GapReference]) -> dict[str, Any]:
        return {
            "source": {
                "publisher": "QM9 (Ramakrishnan et al. 2014 / PyTorch Geometric qm9_v3)",
                "split": "canonical deterministic holdout (0 InChIKey/SMILES overlap)",
                "file": "test_references.jsonl",
            },
            "references_sha256": REFERENCES_SHA256,
            "reference_rows": len(references),
            "units": "eV",
            "property": PROPERTY,
            "primary_metric": "mad_mae",
            "secondary_metric": "mae",
            "missing_prediction_policy": "metrics on finite ok predictions; coverage and statuses are reported",
        }

    def score_items(
        self,
        references: Sequence[GapReference],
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
            statuses[status] += 1
            content = record.get("content") if record is not None else None
            value = parse_gap(content) if status == "ok" and isinstance(content, str) else None
            if value is not None:
                pairs.append((ref.value, value))
            elif status != "missing":
                invalid += 1
            rows.append({
                "eval_id": ref.eval_id,
                "reference": ref.value,
                "prediction": value,
                "abs_error": None if value is None else abs(ref.value - value),
                "status": status,
            })
        stats = regression(len(references), pairs)
        return {
            "metric": "MAD/MAE",
            "score": stats["mad_mae"],
            **stats,
            "invalid": invalid,
            "missing": statuses["missing"],
            "statuses": dict(sorted(statuses.items())),
        }, rows
