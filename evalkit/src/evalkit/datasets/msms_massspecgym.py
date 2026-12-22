"""Isomeric candidate structure elucidation on the official MassSpecGym MCES-holdout split."""

from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import re
from typing import Any

from evalkit.datasets.base import EvalDataset, answer_span

LABELS = ("A", "B", "C", "D", "E", "F", "G", "H")
TEST_ROWS = 2819
REFERENCES_SHA256 = "8819565500c52781e3dd8160ba03966ecd44168755bf67b53f6a3f77378817fb"
_LABEL_MAP = {label.casefold(): label for label in LABELS}
_OPTION_RE = re.compile(r"^(?:(?:option|candidate|choice|answer)\s*[:#-]?\s*)?([A-H])(?:[).:\s]*)$", re.IGNORECASE)


@dataclass(frozen=True)
class MassSpecReference:
    eval_id: str
    answer: str
    gold_smiles: str
    candidates: dict[str, str]


def references_digest(references: Sequence[MassSpecReference]) -> str:
    payload = [
        [ref.eval_id, ref.answer, ref.gold_smiles, [ref.candidates[label] for label in LABELS]]
        for ref in references
    ]
    return hashlib.sha256(json.dumps(payload, separators=(",", ":")).encode()).hexdigest()


def load_massspecgym(path: Path, *, verify: bool = True) -> list[MassSpecReference]:
    """Read frozen MassSpecGym 8-way isomeric candidate references and verify the split digest."""
    references: list[MassSpecReference] = []
    seen_ids: set[str] = set()
    with path.open(encoding="utf-8") as stream:
        for lineno, line in enumerate(stream, start=1):
            if not line.strip():
                continue
            row = json.loads(line)
            eval_id = str(row.get("eval_id", ""))
            answer = str(row.get("answer", ""))
            gold_smiles = str(row.get("gold_smiles", ""))
            candidates = row.get("candidates")
            if not eval_id.startswith("massspecgym:") or eval_id in seen_ids:
                raise ValueError(f"{path}:{lineno}: invalid or duplicate eval_id {eval_id!r}")
            if answer not in LABELS or not isinstance(candidates, Mapping):
                raise ValueError(f"{path}:{lineno}: invalid answer or candidates for {eval_id}")
            if tuple(candidates.keys()) != LABELS and set(candidates.keys()) != set(LABELS):
                raise ValueError(f"{path}:{lineno}: expected candidate keys {LABELS} for {eval_id}")
            clean = {label: str(candidates[label]).strip() for label in LABELS}
            if len(set(clean.values())) != len(LABELS) or any(not smi for smi in clean.values()):
                raise ValueError(f"{path}:{lineno}: candidates must be 8 distinct non-empty SMILES for {eval_id}")
            if clean[answer] != gold_smiles:
                raise ValueError(f"{path}:{lineno}: candidates[{answer}] disagrees with gold_smiles for {eval_id}")
            seen_ids.add(eval_id)
            references.append(MassSpecReference(eval_id, answer, gold_smiles, clean))
    if verify:
        digest = references_digest(references)
        if len(references) != TEST_ROWS or digest != REFERENCES_SHA256:
            raise ValueError(
                f"{path} is not the frozen MassSpecGym test split ({len(references)} rows, digest {digest})"
            )
    return references


def parse_choice(content: str, candidates: Mapping[str, str] | None = None) -> str | None:
    """Parse an exact choice letter A-H (or exact candidate SMILES) from the final answer span."""
    answer = answer_span(content).strip()
    if not answer:
        return None
    if match := _OPTION_RE.fullmatch(answer):
        return _LABEL_MAP[match.group(1).casefold()]
    if candidates is not None:
        for label in LABELS:
            if answer == candidates[label]:
                return label
    return None


class MsmsMassSpecGym(EvalDataset[MassSpecReference]):
    name = "msms-massspecgym"
    protocol = "massspecgym-v1"

    def load(self, references: Path) -> list[MassSpecReference]:
        return load_massspecgym(references)

    def metadata(self, references: Sequence[MassSpecReference]) -> dict[str, Any]:
        return {
            "source": {
                "publisher": "roman-bushuiev/MassSpecGym",
                "revision": "018a9542378725cf5620423f930608730c36dd8c",
                "files": [
                    "data/MassSpecGym.tsv",
                    "data/molecules/MassSpecGym_retrieval_candidates_formula.json",
                ],
                "split": "official MCES-disjoint test fold (1 representative spectrum per unique InChIKey14)",
                "canonicalization": "RDKit canonical 2D SMILES (isomericSmiles=False) for gold and decoys",
            },
            "references_sha256": REFERENCES_SHA256,
            "choices": list(LABELS),
            "rules": {
                "parse": "exact option letter A-H (or exact candidate SMILES) in the final answer span",
                "status": "only ok replies are parsed; missing, truncated, or invalid replies count as incorrect",
                "acc_at_1": "exact match accuracy over scored rows (12.5% uniform random chance)",
                "macro_f1": "unweighted mean of F1 over choice letters A-H present in scored rows",
            },
        }

    def score_items(
        self,
        references: Sequence[MassSpecReference],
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
            choice = parse_choice(content, ref.candidates) if status == "ok" and isinstance(content, str) else None
            hit = choice == ref.answer
            statuses[status] += 1
            actual[ref.answer] += 1
            predicted[choice] += 1
            correct[ref.answer] += hit
            rows.append(
                {
                    "eval_id": ref.eval_id,
                    "reference": ref.answer,
                    "prediction": choice,
                    "valid": choice is not None,
                    "correct": hit,
                    "status": status,
                }
            )

        per_choice: dict[str, dict[str, Any]] = {}
        for label in LABELS:
            if actual[label]:
                tp = correct[label]
                denom = actual[label] + predicted[label]
                per_choice[label] = {
                    "support": actual[label],
                    "tp": tp,
                    "fp": predicted[label] - tp,
                    "fn": actual[label] - tp,
                    "f1": 2 * tp / denom if denom else 0.0,
                }
        n = len(rows)
        accuracy = correct.total() / n if n else 0.0
        macro_f1 = sum(row["f1"] for row in per_choice.values()) / len(per_choice) if per_choice else 0.0
        return (
            {
                "metric": "Acc@1",
                "score": accuracy,
                "accuracy": accuracy,
                "acc_at_1": accuracy,
                "macro_f1": macro_f1,
                "n": n,
                "correct": correct.total(),
                "invalid": predicted[None],
                "missing": statuses["missing"],
                "statuses": dict(sorted(statuses.items())),
                "per_choice": per_choice,
            },
            rows,
        )
