"""ENCODE K562 chromatin regulatory state classification on chromosome-disjoint hg38 loci."""

from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from typing import Any

from evalkit.datasets.base import EvalDataset, answer_span

CLASSES = (
    "Active Promoter",
    "Active Enhancer",
    "CTCF Insulator",
    "Polycomb Repressed",
    "Transcribed Body",
)
TEST_CHROMS = frozenset({"chr8", "chr9"})
LOCUS_BP = 1000
TEST_ROWS = 1936
REFERENCES_SHA256 = "eace46cf06bfb16a8f5c4f79f2cad2ce838224659a281bfcb2fbaa3c6527f2e4"
_LABELS = {label.casefold(): label for label in CLASSES}


@dataclass(frozen=True)
class ChromatinReference:
    eval_id: str
    chrom: str
    start: int
    end: int
    label: str
    summary: Mapping[str, Any]


def load_epi_encode(path: Path) -> list[ChromatinReference]:
    """Read and verify the frozen chr8/chr9 ENCODE K562 chromatin state test split."""
    refs: list[ChromatinReference] = []
    seen: set[str] = set()
    with Path(path).open(encoding="utf-8") as stream:
        for lineno, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
                eval_id = str(record["eval_id"])
                chrom = str(record["chrom"])
                start = int(record["start"])
                end = int(record["end"])
                locus_bp = int(record["locus_bp"])
                label = str(record["label"])
                summary = record.get("summary", {})
            except (ValueError, KeyError, TypeError) as exc:
                raise ValueError(f"{path}:{lineno}: malformed epi-encode reference record") from exc
            if eval_id in seen or not eval_id.startswith("epi-encode:"):
                raise ValueError(f"{path}:{lineno}: invalid or duplicate eval_id {eval_id!r}")
            if label not in CLASSES or locus_bp != LOCUS_BP or end <= start or not isinstance(summary, dict):
                raise ValueError(f"{path}:{lineno}: invalid label, coordinates, locus_bp, or summary")
            if chrom not in TEST_CHROMS:
                raise ValueError(
                    f"{path}:{lineno}: chromosome {chrom!r} outside frozen test chromosomes {sorted(TEST_CHROMS)}"
                )
            seen.add(eval_id)
            refs.append(ChromatinReference(eval_id, chrom, start, end, label, summary))
    if len(refs) != TEST_ROWS:
        raise ValueError(f"{path}: expected {TEST_ROWS} frozen epi-encode test items, got {len(refs)}")
    pairs = [(ref.eval_id, ref.chrom, ref.start, ref.end, ref.label) for ref in refs]
    digest = hashlib.sha256(json.dumps(pairs, separators=(",", ":")).encode()).hexdigest()
    if digest != REFERENCES_SHA256:
        raise ValueError(f"{path} is not the frozen epi-encode test split (digest {digest})")
    return refs


class EpiEncode(EvalDataset[ChromatinReference]):
    name = "epi-encode"
    protocol = "encode-k562-chromatin-v1"

    def load(self, references: Path) -> list[ChromatinReference]:
        return load_epi_encode(references)

    def metadata(self, references: Sequence[ChromatinReference]) -> dict[str, Any]:
        return {
            "source": {
                "publisher": "ENCODE Project (GRCh38 K562 ATAC-seq, Histone & CTCF ChIP-seq)",
                "accessions": {
                    "ATAC-seq": "ENCFF558BLC",
                    "H3K4me3": "ENCFF706WUF",
                    "H3K27ac": "ENCFF544LXB",
                    "H3K4me1": "ENCFF135ZLM",
                    "H3K27me3": "ENCFF323WOT",
                    "H3K36me3": "ENCFF561OUZ",
                    "CTCF": "ENCFF362OPG",
                },
                "genome": "GRCh38 (hg38) 1-kb loci via InstaDeepAI/nucleotide_transformer_downstream_tasks_revised",
                "locus_bp": LOCUS_BP,
                "split": "chromosome-disjoint: train chr1-7,11-19,22 / val chr10,20,21 / frozen test chr8,chr9",
            },
            "references_sha256": REFERENCES_SHA256,
            "classes": list(CLASSES),
            "rules": {
                "parse": "case-insensitive exact chromatin state label in the final answer span",
                "status": "only ok replies are parsed; missing or non-ok replies count as incorrect",
                "macro_f1": "unweighted mean of F1 over reference classes present in the scored rows",
            },
        }

    def score_items(
        self,
        references: Sequence[ChromatinReference],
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
                "chrom": ref.chrom,
                "start": ref.start,
                "end": ref.end,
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
