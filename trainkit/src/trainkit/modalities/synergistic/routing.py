"""Build, train-policy, multi-modality routing, and unfrozen-encoder hooks for synergistic projectors."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import torch
from torch import nn

from trainkit.modalities.synergistic.projector import SynergisticProjector, parse_modality_specs


def apply_synergistic_train_policy(
    model: SynergisticProjector, spec: Mapping[str, Any], *, train_core: bool = True, train_side_only: bool = False
) -> None:
    """Apply `requires_grad` policy for synergistic projectors (shared, specific, gate, fusion, side)."""
    if train_side_only:
        if model.no_side or not model.needs_side:
            raise ValueError("side-only training requires side channels with no_side=False")
        model.requires_grad_(False)
        for branch in model.branches.values():
            if hasattr(branch, "side_up"):
                branch.side_up.requires_grad_(True)
                branch.side_down.requires_grad_(True)
        return

    model.requires_grad_(True)
    if spec.get("freeze_shared", False):
        for attr in ("shared_up", "shared_blocks", "shared_exit_norm", "shared_down", "modality_embed"):
            getattr(model, attr).requires_grad_(False)
    if spec.get("freeze_specific", False):
        for branch in model.branches.values():
            branch.specific_norm.requires_grad_(False)
            branch.specific_up.requires_grad_(False)
            branch.specific_down.requires_grad_(False)
    if spec.get("freeze_gate", False):
        model.gate.requires_grad_(False)


def build_synergistic(
    spec: Mapping[str, Any], output_dim: int, *, train_core: bool = True, train_side_only: bool = False
) -> SynergisticProjector:
    """Construct a `SynergisticProjector` from a `kind: "synergistic"` spec dictionary."""
    if spec.get("kind") != "synergistic":
        raise ValueError(f"expected kind='synergistic', got {spec.get('kind')!r}")
    shared_dim = int(spec.get("shared_dim", spec.get("hidden_dim", 512)))
    hidden_dim = int(spec.get("hidden_dim", shared_dim))
    modalities = parse_modality_specs(spec.get("modalities"), int(spec.get("specific_dim", shared_dim)))
    model = SynergisticProjector(
        modalities=modalities,
        shared_dim=shared_dim,
        hidden_dim=hidden_dim,
        index_dim=int(spec.get("index_dim", 32)),
        max_atoms=int(spec.get("max_atoms", 512)),
        output_dim=output_dim,
        depth=int(spec.get("depth", 0)),
        block_mult=int(spec.get("block_mult", 2)),
        block_exit_norm=bool(spec.get("block_exit_norm", True)),
        output_scale=spec.get("output_scale"),
        gate_mode=str(spec.get("gate_mode", "adaptive")),
        gate_init_bias=float(spec.get("gate_init_bias", 0.0)),
        fusion_mode=str(spec.get("fusion_mode", "cross_instrument")),
        fusion_hidden_dim=int(spec["fusion_hidden_dim"]) if spec.get("fusion_hidden_dim") else None,
        constraint_dim=int(spec.get("constraint_dim", 0)),
        no_side=bool(spec.get("no_side", False)),
    )
    if spec.get("task_head_outputs"):
        model.task_head = nn.Sequential(nn.LayerNorm(output_dim), nn.Linear(output_dim, int(spec["task_head_outputs"])))
    apply_synergistic_train_policy(model, spec, train_core=train_core, train_side_only=train_side_only)
    return model


@dataclass(frozen=True)
class EncoderUnfreezeReport:
    """Summary of trainable vs frozen parameters across attached raw scientific encoders."""

    unfrozen_modalities: tuple[str, ...]
    trainable_parameters: int
    frozen_parameters: int
    per_modality_trainable: dict[str, int]


def apply_encoder_unfreeze_policy(
    encoders: Mapping[str, nn.Module],
    *,
    unfreeze_modalities: Sequence[str] = (),
    exclude_param_names: Mapping[str, frozenset[str]] | None = None,
    require_fp32: bool = True,
) -> EncoderUnfreezeReport:
    """Enforce end-to-end unfrozen-encoder joint training policy across one or more raw encoders."""
    if unknown := sorted(set(unfreeze_modalities) - set(encoders)):
        raise ValueError(f"cannot unfreeze unknown encoder modalities: {unknown}")
    unfreeze_set, excluded = set(unfreeze_modalities), exclude_param_names or {}
    total_trainable, total_frozen, per_modality = 0, 0, {}
    for modality, encoder in sorted(encoders.items()):
        active, skip = modality in unfreeze_set, excluded.get(modality, frozenset())
        encoder.requires_grad_(active)
        if active and skip:
            for name, param in encoder.named_parameters():
                if name in skip:
                    param.requires_grad_(False)
        encoder.train(active)
        mod_trainable = 0
        for name, param in encoder.named_parameters():
            if require_fp32 and param.dtype != torch.float32:
                raise RuntimeError(f"raw encoder {modality}.{name} has dtype {param.dtype}, expected FP32")
            if param.requires_grad:
                mod_trainable += param.numel()
            else:
                total_frozen += param.numel()
        per_modality[modality] = mod_trainable
        total_trainable += mod_trainable
    return EncoderUnfreezeReport(tuple(sorted(unfreeze_set)), total_trainable, total_frozen, per_modality)


def pad_heterogeneous_states(states: Sequence[torch.Tensor]) -> torch.Tensor:
    """Concatenate per-sample 2D feature tensors, right-zero-padding narrower modalities to max width."""
    if not states:
        raise ValueError("cannot pack empty states list")
    max_width = max(int(tensor.shape[-1]) for tensor in states)
    aligned = []
    for tensor in states:
        width = int(tensor.shape[-1])
        if width == max_width:
            aligned.append(tensor.float())
        else:
            pad = tensor.new_zeros((tensor.shape[0], max_width - width), dtype=torch.float32)
            aligned.append(torch.cat([tensor.float(), pad], dim=-1))
    return aligned[0] if len(aligned) == 1 else torch.cat(aligned, dim=0)


def collect_pack_routing(
    kept: Sequence[Mapping[str, Any]],
) -> tuple[list[int] | None, list[str | int | None] | None]:
    """Extract per-object `modality_ids` and `pair_group_id` across a collated pack."""
    has_modality = any("modality_ids" in item for item in kept)
    has_pair = any("pair_group_id" in item for item in kept)
    if not has_modality and not has_pair:
        return None, None
    modality_ids: list[int] | None = [] if has_modality else None
    pair_group_ids: list[str | int | None] | None = [] if has_pair else None
    for item in kept:
        num_objects = len(item["num_img_tokens"])
        if modality_ids is not None:
            raw_mids = item.get("modality_ids")
            if raw_mids is None:
                modality_ids.extend([0] * num_objects)
            elif isinstance(raw_mids, int) and not isinstance(raw_mids, bool):
                modality_ids.extend([raw_mids] * num_objects)
            else:
                mids = [int(value) for value in raw_mids]
                if len(mids) != num_objects:
                    raise ValueError(f"modality_ids length {len(mids)} != object count {num_objects}")
                modality_ids.extend(mids)
        if pair_group_ids is not None:
            raw_pair = item.get("pair_group_id")
            if isinstance(raw_pair, (list, tuple)):
                if len(raw_pair) != num_objects:
                    raise ValueError(f"pair_group_id length {len(raw_pair)} != object count {num_objects}")
                pair_group_ids.extend(raw_pair)
            else:
                pair_group_ids.extend([raw_pair] * num_objects)
    return modality_ids, pair_group_ids
