"""10-class LHC jet decay topology tagging on official disjoint JetClass-II (jet-universe/jetclass2) shards."""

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
    "QCD",
    "Res2P_bb_cc",
    "Res2P_qq",
    "Res2P_gg",
    "Res2P_ll",
    "Res2P_tautau",
    "Res34P_4q_g",
    "Res34P_3q_g",
    "Res34P_had_lep_tau",
    "Res34P_semilep",
)
TEST_ROWS = 2500
REFERENCES_SHA256 = "0ad4c4509fbba7365cbe5c03ef9fbaa3ff4297ddf4a29c55137708775e5a80e2"
_LABELS = {label.casefold(): label for label in CLASSES}


@dataclass(frozen=True)
class JetReference:
    eval_id: str
    label: str
    jet_label: int
    shard: str


def references_digest(references: Sequence[JetReference]) -> str:
    """Deterministic SHA-256 fingerprint over ordered frozen test jet references."""
    payload = [[ref.eval_id, ref.label, ref.jet_label, ref.shard] for ref in references]
    return hashlib.sha256(json.dumps(payload, separators=(",", ":")).encode("utf-8")).hexdigest()


def _parse_reference_row(path: Path, lineno: int, line: str, seen_ids: set[str]) -> JetReference:
    try:
        row = json.loads(line)
    except json.JSONDecodeError as exc:
        raise ValueError(f"{path}:{lineno}: invalid JSON record") from exc
    if not isinstance(row, dict):
        raise ValueError(f"{path}:{lineno}: expected JSON object")
    eval_id, label, shard = str(row.get("eval_id", "")), str(row.get("label", "")), str(row.get("shard", ""))
    raw_jet_label = row.get("jet_label")
    if not eval_id.startswith("jetclass2:") or eval_id in seen_ids:
        raise ValueError(f"{path}:{lineno}: invalid or duplicate eval_id {eval_id!r}")
    if label not in CLASSES:
        raise ValueError(f"{path}:{lineno}: unknown hep-jetclass label {label!r}")
    if not isinstance(raw_jet_label, int) or isinstance(raw_jet_label, bool) or not 0 <= raw_jet_label <= 187:
        raise ValueError(f"{path}:{lineno}: invalid raw jet_label {raw_jet_label!r}")
    if not shard:
        raise ValueError(f"{path}:{lineno}: missing source shard for {eval_id}")
    seen_ids.add(eval_id)
    return JetReference(eval_id, label, raw_jet_label, shard)


def load_hep_jetclass(path: Path, *, verify: bool = True) -> list[JetReference]:
    """Read frozen JetClass-II 10-class test jet references from JSONL and verify split integrity."""
    references: list[JetReference] = []
    seen_ids: set[str] = set()
    with path.open(encoding="utf-8") as stream:
        for lineno, line in enumerate(stream, start=1):
            if line.strip():
                references.append(_parse_reference_row(path, lineno, line, seen_ids))
    if verify:
        if TEST_ROWS is not None and len(references) != TEST_ROWS:
            raise ValueError(f"{path}: expected {TEST_ROWS} frozen hep-jetclass jets, got {len(references)}")
        if REFERENCES_SHA256 is not None:
            digest = references_digest(references)
            if digest != REFERENCES_SHA256:
                raise ValueError(f"{path} is not the frozen hep-jetclass test split (digest {digest})")
    return references


def parse_label(content: str) -> str | None:
    """Parse an exact canonical 10-class jet topology name from the final answer span."""
    answer = answer_span(content).strip().strip("`").strip()
    if not answer:
        return None
    return _LABELS.get(answer.casefold())


def _extract_probs(record: Mapping[str, Any] | None) -> tuple[float, ...] | None:
    if record is None or "probs" not in record or record["probs"] is None:
        return None
    raw = record["probs"]
    if isinstance(raw, Mapping):
        if not all(label in raw for label in CLASSES):
            return None
        vals = [raw[label] for label in CLASSES]
    elif isinstance(raw, Sequence) and not isinstance(raw, (str, bytes)) and len(raw) == len(CLASSES):
        vals = list(raw)
    else:
        return None
    out: list[float] = []
    for val in vals:
        if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(val):
            return None
        out.append(float(val))
    return tuple(out)


def _binary_roc_auc(y_true: Sequence[int], y_score: Sequence[float]) -> float | None:
    """Exact tie-aware Mann-Whitney / rank ROC-AUC using pure standard library Python."""
    n_pos = sum(y_true)
    n_neg = len(y_true) - n_pos
    if n_pos == 0 or n_neg == 0:
        return None
    order = sorted(range(len(y_score)), key=y_score.__getitem__)
    pos_rank_sum = 0.0
    idx = 0
    n = len(order)
    while idx < n:
        end = idx + 1
        score_val = y_score[order[idx]]
        while end < n and y_score[order[end]] == score_val:
            end += 1
        avg_rank = 0.5 * (idx + 1 + end)
        pos_in_tie = sum(y_true[order[pos]] for pos in range(idx, end))
        pos_rank_sum += avg_rank * pos_in_tie
        idx = end
    return (pos_rank_sum - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)


class HepJetClass(EvalDataset[JetReference]):
    name = "hep-jetclass"
    protocol = "jetclass2-10class-v1"

    def load(self, references: Path) -> list[JetReference]:
        return load_hep_jetclass(references)

    def metadata(self, references: Sequence[JetReference]) -> dict[str, Any]:
        return {
            "source": {
                "publisher": "jet-universe/jetclass2",
                "license": "MIT",
                "shards": ["Res2P_0250.parquet", "Res34P_1075.parquet", "QCD_0350.parquet"],
                "split": "official disjoint JetClass-II test shards, deterministic class-balanced holdout",
                "label_field": "jet_label (188 fine-grained modes grouped into 10 LHC jet decay topologies)",
            },
            "references_sha256": REFERENCES_SHA256 or references_digest(references),
            "reference_rows": len(references),
            "classes": list(CLASSES),
            "rules": {
                "parse": "case-insensitive exact 10-class jet decay topology name in the final answer span",
                "status": "only ok replies are parsed; missing, truncated, or invalid replies count as incorrect",
                "macro_f1": "unweighted mean of F1 over reference classes present in scored rows",
                "accuracy": "exact match accuracy over scored rows (10.0% uniform random chance)",
                "macro_ovr_auc": "exact tie-aware macro One-vs-Rest ROC-AUC when ok predictions supply 10-class probs",
            },
        }

    def score_items(
        self,
        references: Sequence[JetReference],
        predictions: Mapping[str, Mapping[str, Any]],
        *,
        workers: int = 1,
    ) -> tuple[dict[str, Any], list[dict[str, Any]]]:
        rows: list[dict[str, Any]] = []
        statuses: Counter[str] = Counter()
        actual: Counter[str] = Counter()
        predicted: Counter[str | None] = Counter()
        correct: Counter[str] = Counter()
        prob_rows: list[tuple[str, tuple[float, ...]]] = []
        all_have_probs = bool(references)

        for ref in references:
            record = predictions.get(ref.eval_id)
            status = str(record.get("status", "ok")) if record is not None else "missing"
            content = record.get("content") if record is not None else None
            label = parse_label(content) if status == "ok" and isinstance(content, str) else None
            probs = _extract_probs(record) if status == "ok" else None
            if probs is not None:
                prob_rows.append((ref.label, probs))
            else:
                all_have_probs = False
            hit = label == ref.label
            statuses[status] += 1
            actual[ref.label] += 1
            predicted[label] += 1
            correct[ref.label] += hit
            rows.append(
                {
                    "eval_id": ref.eval_id,
                    "reference": ref.label,
                    "prediction": label,
                    "valid": label is not None,
                    "correct": hit,
                    "status": status,
                }
            )

        per_class: dict[str, dict[str, Any]] = {}
        class_aucs: list[float] = []
        for cls_idx, cls_name in enumerate(CLASSES):
            if actual[cls_name]:
                tp = correct[cls_name]
                denom = actual[cls_name] + predicted[cls_name]
                entry: dict[str, Any] = {
                    "support": actual[cls_name],
                    "tp": tp,
                    "fp": predicted[cls_name] - tp,
                    "fn": actual[cls_name] - tp,
                    "f1": 2 * tp / denom if denom else 0.0,
                }
                if all_have_probs:
                    y_true = [1 if true_lbl == cls_name else 0 for true_lbl, _ in prob_rows]
                    y_score = [p[cls_idx] for _, p in prob_rows]
                    auc = _binary_roc_auc(y_true, y_score)
                    if auc is not None:
                        entry["auc"] = auc
                        class_aucs.append(auc)
                per_class[cls_name] = entry

        n = len(rows)
        accuracy = correct.total() / n if n else 0.0
        macro_f1 = sum(item["f1"] for item in per_class.values()) / len(per_class) if per_class else 0.0
        macro_ovr_auc = sum(class_aucs) / len(class_aucs) if all_have_probs and class_aucs else None
        return (
            {
                "metric": "Macro-F1",
                "score": macro_f1,
                "macro_f1": macro_f1,
                "accuracy": accuracy,
                "macro_ovr_auc": macro_ovr_auc,
                "n": n,
                "correct": correct.total(),
                "invalid": predicted[None],
                "missing": statuses["missing"],
                "statuses": dict(sorted(statuses.items())),
                "per_class": per_class,
            },
            rows,
        )
