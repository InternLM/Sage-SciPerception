"""Multi-modality mixture manifests, temperature sampling schedules, and loss/gradient balance diagnostics."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
import json
import math
from pathlib import Path
from typing import Any

from trainkit import dataset as scip_dataset

MIXTURE_SCHEMA = "sage-mixture-v1"
_SCHEDULES = frozenset({"constant", "linear", "cosine"})


@dataclass(frozen=True)
class ModalitySource:
    """One modality/dataset entry in a multi-modal joint training mixture."""

    name: str
    modality_id: int
    manifest: Path
    split: str = "train"
    num_samples: int = 1
    weight: float = 1.0
    no_side: bool = False
    unfreeze_encoder: bool = False
    task_type: str = "sft"
    pair_group_key: str | None = None


@dataclass(frozen=True)
class TemperatureSchedule:
    """Temperature schedule `T(step)` governing multi-modality sampling ratios."""

    initial: float = 1.0
    final: float | None = None
    schedule: str = "constant"
    warmup_steps: int = 0
    total_steps: int = 1

    def __post_init__(self) -> None:
        if self.schedule not in _SCHEDULES or self.warmup_steps < 0 or self.total_steps < 1:
            raise ValueError(f"invalid schedule {self.schedule!r} or steps ({self.warmup_steps}, {self.total_steps})")
        if self.initial <= 0 or not math.isfinite(self.initial):
            raise ValueError(f"initial temperature must be positive finite, got {self.initial!r}")
        if self.final is not None and (self.final <= 0 or not math.isfinite(self.final)):
            raise ValueError(f"final temperature must be positive finite, got {self.final!r}")

    def temperature_at(self, step: int) -> float:
        """Return scheduled temperature `T(step)` for a non-negative training step."""
        if step < 0:
            raise ValueError(f"step must be non-negative, got {step}")
        target = self.initial if self.final is None else self.final
        if self.schedule == "constant" or step <= self.warmup_steps:
            return float(self.initial)
        progress = min(1.0, (step - self.warmup_steps) / max(1, self.total_steps - self.warmup_steps))
        factor = progress if self.schedule == "linear" else 0.5 * (1.0 - math.cos(math.pi * progress))
        return float(self.initial + (target - self.initial) * factor)


@dataclass(frozen=True)
class MixtureManifest:
    """Validated `sage-mixture-v1` multi-modality joint training manifest."""

    schema: str
    revision: str
    sources: tuple[ModalitySource, ...]
    temperature: TemperatureSchedule = field(default_factory=TemperatureSchedule)
    seed: int = 42
    metadata: dict[str, Any] = field(default_factory=dict)


def _infer_split_rows(manifest_path: Path, split: str) -> int:
    return sum(1 for path in scip_dataset.split_files(manifest_path, split) for _ in scip_dataset.read_rows(path))


def load_mixture_manifest(path: Path) -> MixtureManifest:
    """Load and validate a `sage-mixture-v1` JSON manifest."""
    manifest_path = Path(path)
    raw = json.loads(manifest_path.read_text(encoding="utf-8"))
    if raw.get("schema") != MIXTURE_SCHEMA:
        raise ValueError(f"{manifest_path} is not a {MIXTURE_SCHEMA} manifest")
    raw_sources = raw.get("sources")
    if not isinstance(raw_sources, list) or not raw_sources:
        raise ValueError("mixture manifest requires a non-empty 'sources' list")

    sources: list[ModalitySource] = []
    seen_names, seen_ids = set(), set()
    for entry in raw_sources:
        name, mid = str(entry["name"]).strip(), int(entry["modality_id"])
        if not name or name in seen_names or mid in seen_ids or mid < 0:
            raise ValueError(f"invalid or duplicate modality source {name!r} (id={mid})")
        seen_names.add(name)
        seen_ids.add(mid)
        rel = Path(str(entry["manifest"]))
        resolved, split = (rel if rel.is_absolute() else (manifest_path.parent / rel)), str(entry.get("split", "train"))
        num_samples = int(entry["num_samples"]) if "num_samples" in entry else _infer_split_rows(resolved, split)
        weight = float(entry.get("weight", 1.0))
        if num_samples <= 0 or weight <= 0 or not math.isfinite(weight):
            raise ValueError(f"source {name!r}: num_samples and weight must be positive")
        sources.append(ModalitySource(
            name, mid, resolved, split, num_samples, weight, bool(entry.get("no_side", False)),
            bool(entry.get("unfreeze_encoder", False)), str(entry.get("task_type", "sft")), entry.get("pair_group_key"),
        ))

    tc = raw.get("temperature") or {}
    temp = TemperatureSchedule(
        float(tc.get("initial", 1.0)), float(tc["final"]) if tc.get("final") is not None else None,
        str(tc.get("schedule", "constant")), int(tc.get("warmup_steps", 0)), int(tc.get("total_steps", 1)),
    )
    return MixtureManifest(
        MIXTURE_SCHEMA, str(raw.get("revision", "unversioned")), tuple(sources),
        temp, int(raw.get("seed", 42)), dict(raw.get("metadata") or {}),
    )


def sampling_weights(sources: Sequence[ModalitySource], temperature: float = 1.0) -> dict[str, float]:
    """Compute temperature-scaled probabilities `p_i(T) proportional to (w_i * N_i)^(1/T)`."""
    if not sources:
        raise ValueError("cannot compute sampling weights for empty sources")
    if temperature <= 0 or not math.isfinite(temperature):
        raise ValueError(f"temperature must be positive finite, got {temperature!r}")
    logits = {src.name: math.log(src.weight * src.num_samples) / temperature for src in sources}
    peak = max(logits.values())
    scaled = {name: math.exp(val - peak) for name, val in logits.items()}
    total = sum(scaled.values())
    return {name: value / total for name, value in scaled.items()}


def sampling_schedule(manifest: MixtureManifest, steps: Sequence[int]) -> list[dict[str, Any]]:
    """Evaluate temperature and per-modality sampling ratios along a sequence of training steps."""
    schedule = []
    for step in steps:
        temp = manifest.temperature.temperature_at(int(step))
        weights = sampling_weights(manifest.sources, temp)
        schedule.append({"step": int(step), "temperature": round(temp, 6), "weights": weights})
    return schedule


def sample_modality_plan(manifest: MixtureManifest, total_samples: int, *, step: int = 0) -> dict[str, int]:
    """Allocate `total_samples` across modalities deterministically via largest-remainder rounding."""
    if total_samples < 0:
        raise ValueError(f"total_samples must be non-negative, got {total_samples}")
    weights = sampling_weights(manifest.sources, manifest.temperature.temperature_at(step))
    raw = {name: prob * total_samples for name, prob in weights.items()}
    counts = {name: math.floor(val) for name, val in raw.items()}
    rem = max(0, total_samples - sum(counts.values()))
    for name in sorted(raw, key=lambda k: (-(raw[k] - counts[k]), k))[:rem]:
        counts[name] += 1
    return counts


def compute_gradient_conflicts(grad_vectors: Mapping[str, Sequence[float]]) -> dict[str, float]:
    """Compute pairwise cosine similarities between per-modality shared-trunk gradient vectors."""
    names, result = sorted(grad_vectors), {}
    for idx, left in enumerate(names):
        va = [float(v) for v in grad_vectors[left]]
        na = math.sqrt(sum(v * v for v in va))
        for right in names[idx + 1 :]:
            vb = [float(v) for v in grad_vectors[right]]
            if len(va) != len(vb):
                raise ValueError(f"gradient vector lengths differ for {left!r} vs {right!r}")
            nb = math.sqrt(sum(v * v for v in vb))
            cos = 0.0 if (na == 0.0 or nb == 0.0) else sum(a * b for a, b in zip(va, vb, strict=True)) / (na * nb)
            result[f"{left}::{right}"] = round(cos, 6)
    return result


def diagnose_modality_balance(
    losses: Mapping[str, float],
    grad_norms: Mapping[str, float],
    *,
    grad_vectors: Mapping[str, Sequence[float]] | None = None,
    loss_ratio_threshold: float = 3.0,
    grad_ratio_threshold: float = 5.0,
    conflict_cosine_threshold: float = -0.1,
) -> dict[str, Any]:
    """Diagnose loss dominance, gradient-norm imbalance, and negative gradient interference."""
    if not losses or set(losses) != set(grad_norms):
        raise ValueError("losses and grad_norms must be non-empty mappings over the same modalities")
    loss_vals = {k: float(v) for k, v in sorted(losses.items())}
    grad_vals = {k: float(v) for k, v in sorted(grad_norms.items())}
    loss_total = sum(abs(v) for v in loss_vals.values())
    loss_ratio = float("inf") if min(loss_vals.values()) <= 0 else max(loss_vals.values()) / min(loss_vals.values())
    grad_ratio = float("inf") if min(grad_vals.values()) <= 0 else max(grad_vals.values()) / min(grad_vals.values())
    cosines = compute_gradient_conflicts(grad_vectors) if grad_vectors is not None else {}
    conflicts = {pair: cos for pair, cos in cosines.items() if cos < conflict_cosine_threshold}
    warnings = [
        msg for cond, msg in (
            (loss_ratio > loss_ratio_threshold, f"loss imbalance ratio {loss_ratio:.2f} > {loss_ratio_threshold:.2f}"),
            (grad_ratio > grad_ratio_threshold, f"gradient norm ratio {grad_ratio:.2f} > {grad_ratio_threshold:.2f}"),
            (bool(conflicts), f"gradient interference detected on pairs: {sorted(conflicts)}"),
        ) if cond
    ]
    return {
        "modalities": sorted(loss_vals), "losses": loss_vals, "grad_norms": grad_vals,
        "loss_shares": {k: round(abs(v) / loss_total, 6) if loss_total > 0 else 0.0 for k, v in loss_vals.items()},
        "loss_max_min_ratio": round(loss_ratio, 6) if math.isfinite(loss_ratio) else None,
        "grad_max_min_ratio": round(grad_ratio, 6) if math.isfinite(grad_ratio) else None,
        "grad_cosines": cosines, "conflicting_pairs": conflicts, "balanced": not warnings, "warnings": warnings,
    }
