"""Frozen Alberts et al. (NeurIPS 2024) 1H/13C NMR structure elucidation protocol and EvalKit dataset."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from typing import Any

from evalkit.datasets.base import EvalDataset
from evalkit.datasets.qm9s.scoring import INVALID_RESPONSE_STATUSES, score_rows

DATA_REPO = "fedeotto/nmiracle-datasets"
DATA_REVISION = "c7df22b991c2cf03ec97edd1dc4ea68cbea4cb34"
UPSTREAM_ZENODO = "14770232"
SCORING_PROTOCOL = "alberts-nmr-v1"
EVAL_ROWS = 2_000
EVAL_SEED = 42
MAX_HEAVY_ATOMS = 12
REFERENCES_SHA256 = "8c7d5436d97e9be8a4aabe062759e8c97d19a747088a5befc6f847970a7298f7"
RULES = {
    "eval_id": "alberts-nmr- followed by the six-digit source molecule index",
    "modalities": ["1H-NMR", "13C-NMR"],
    "answer": "text after the last </think>, using the first <answer> span if present, then stripped",
    "canonicalization": "sanitized, single-fragment canonical tautomer SMILES with stereochemistry",
    "invalid_response_statuses": sorted(INVALID_RESPONSE_STATUSES),
    "missing": "a frozen ID without a response record is scored as empty content",
    "invalid_structure": "zero exact match and similarities, with MCES equal to the reference bond count",
    "acc@1": "percentage of scored rows with equal canonical tautomer SMILES",
}


@dataclass(frozen=True)
class Reference:
    eval_id: str
    smiles: str
    formula: str = ""
    source_index: int = -1


def evaluation_id(row: int) -> str:
    return f"alberts-nmr-{row:06d}"


def references_digest(references: Sequence[Reference]) -> str:
    pairs = sorted((ref.eval_id, ref.smiles) for ref in references)
    return hashlib.sha256(json.dumps(pairs, separators=(",", ":")).encode()).hexdigest()


def load_nmr_elucidation(path: Path, *, verify: bool = True) -> list[Reference]:
    """Read frozen Alberts NMR references in scoring order and verify the holdout fingerprint."""
    references: list[Reference] = []
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            if not line.strip():
                continue
            row = json.loads(line)
            eval_id = row["eval_id"]
            target = row["reference"]
            source_index = int(target["row"])
            if row.get("protocol", SCORING_PROTOCOL) != SCORING_PROTOCOL or eval_id != evaluation_id(source_index):
                raise ValueError(f"{eval_id}: expected an {SCORING_PROTOCOL} NMR reference row")
            smiles = target.get("smiles")
            if not isinstance(smiles, str) or not smiles.strip():
                raise ValueError(f"{eval_id}: missing reference SMILES")
            formula = str(target.get("formula") or row.get("formula") or "")
            references.append(Reference(eval_id, smiles.strip(), formula, source_index))
    if len({ref.eval_id for ref in references}) != len(references):
        raise ValueError(f"{path}: duplicate evaluation IDs")
    if verify:
        digest = references_digest(references)
        if len(references) != EVAL_ROWS or digest != REFERENCES_SHA256:
            raise ValueError(f"{path} is not the frozen Alberts NMR test set ({len(references)} rows, digest {digest})")
    return references


class NmrElucidation(EvalDataset[Reference]):
    name = "nmr-elucidation"
    protocol = SCORING_PROTOCOL

    def load(self, references: Path) -> list[Reference]:
        return load_nmr_elucidation(references)

    def metadata(self, references: Sequence[Reference]) -> dict[str, Any]:
        return {
            "source": {
                "publisher": DATA_REPO,
                "revision": DATA_REVISION,
                "upstream_zenodo": UPSTREAM_ZENODO,
                "license": "cdla-sharing-1.0",
                "modalities": ["1H-NMR", "13C-NMR"],
                "split": "test",
                "max_heavy_atoms": MAX_HEAVY_ATOMS,
                "selection_seed": EVAL_SEED,
            },
            "references_sha256": REFERENCES_SHA256,
            "rules": RULES,
            "primary_metric": "acc@1",
        }

    def score_items(
        self,
        references: Sequence[Reference],
        predictions: Mapping[str, Mapping[str, Any]],
        *,
        workers: int = 1,
    ) -> tuple[dict[str, Any], list[dict[str, Any]]]:
        metrics, rows = score_rows(
            [(ref.eval_id, ref.smiles, predictions.get(ref.eval_id)) for ref in references],
            workers,
        )
        overall = metrics["overall"]
        nmr_rows = [{**row, "task_type": "nmr-1h-13c"} for row in rows]
        result = {
            **metrics,
            "by_task": {"nmr-1h-13c": overall} if nmr_rows else {},
            "metric": "Acc@1",
            "score": overall.get("acc@1", 0.0),
            "acc@1": overall.get("acc@1", 0.0),
            "tanimoto_morgan": overall.get("tanimoto_morgan", 0.0),
            "mces": overall.get("mces"),
        }
        return result, nmr_rows
