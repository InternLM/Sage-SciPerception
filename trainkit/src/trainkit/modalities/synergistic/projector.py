"""Unified multi-modality synergistic projector (`kind: "synergistic"`).

Combines a shared cross-modal semantic trunk with per-modality retention branches,
adaptive convex gating, optional same-object multi-instrument fusion (`pair_group_id`),
optional `side` channels (disabled in `no-side` mode), and an optional scientific-constraint
head. All parameter reads unwrap world-replicated DTensors via `whole(...)`.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import torch
from torch import nn
from torch.nn import functional as F

from trainkit.xtuner_ext.projector_blocks import OutputNorm, ResidualBlock, whole


@dataclass(frozen=True)
class ModalitySpec:
    """Architecture specification for one scientific modality branch."""

    name: str
    modality_id: int
    feature_dim: int
    specific_dim: int
    discrete_sizes: tuple[int, ...] = ()
    discrete_dim: int = 0
    side_dim: int = 0
    side_hidden_dim: int = 128

    @classmethod
    def from_mapping(cls, name: str, raw: Mapping[str, Any], default_specific_dim: int) -> ModalitySpec:
        discrete_sizes = tuple(int(size) for size in (raw.get("discrete_sizes") or ()))
        discrete_dim = int(raw.get("discrete_dim", 0))
        if bool(discrete_sizes) != bool(discrete_dim):
            raise ValueError(f"modality {name!r}: discrete_sizes and discrete_dim must be set together")
        feature_dim, modality_id = int(raw["feature_dim"]), int(raw["id"])
        specific_dim = int(raw.get("specific_dim", default_specific_dim))
        side_dim, side_hidden_dim = int(raw.get("side_dim", 0)), int(raw.get("side_hidden_dim", 128))
        if feature_dim <= 0 or specific_dim <= 0 or modality_id < 0 or side_dim < 0:
            raise ValueError(f"modality {name!r}: dimensions must be positive and id non-negative")
        return cls(
            name, modality_id, feature_dim, specific_dim, discrete_sizes, discrete_dim, side_dim, side_hidden_dim
        )


def parse_modality_specs(raw_modalities: Any, default_specific_dim: int) -> tuple[ModalitySpec, ...]:
    """Parse either a name->dict mapping or a list of modality spec dicts."""
    if isinstance(raw_modalities, Mapping):
        specs = [ModalitySpec.from_mapping(str(k), v, default_specific_dim) for k, v in raw_modalities.items()]
    elif isinstance(raw_modalities, Sequence) and not isinstance(raw_modalities, (str, bytes)):
        specs = [ModalitySpec.from_mapping(str(item["name"]), item, default_specific_dim) for item in raw_modalities]
    else:
        raise ValueError("synergistic spec requires a non-empty 'modalities' mapping or sequence")
    if not specs:
        raise ValueError("synergistic projector requires at least one modality")
    specs.sort(key=lambda item: item.modality_id)
    if len({s.modality_id for s in specs}) != len(specs) or len({s.name for s in specs}) != len(specs):
        raise ValueError("modality IDs and names must be unique")
    return tuple(specs)


def _linear(x: torch.Tensor, layer: nn.Linear) -> torch.Tensor:
    return F.linear(x, whole(layer.weight), whole(layer.bias) if layer.bias is not None else None)


def _layer_norm(x: torch.Tensor, layer: nn.LayerNorm) -> torch.Tensor:
    return F.layer_norm(x, layer.normalized_shape, whole(layer.weight), whole(layer.bias), layer.eps)


class ModalityBranch(nn.Module):  # type: ignore[misc]
    """Per-modality input adapter into shared latent space plus dedicated retention branch."""

    def __init__(
        self, spec: ModalitySpec, index_dim: int, shared_dim: int, output_dim: int, *, no_side: bool = False
    ) -> None:
        super().__init__()
        self.spec = spec
        self.feature_dim = spec.feature_dim
        self.side_dim = 0 if no_side else spec.side_dim
        self.discrete = nn.ModuleList([nn.Embedding(size, spec.discrete_dim) for size in spec.discrete_sizes])
        for embedding in self.discrete:
            nn.init.normal_(embedding.weight, std=0.02)

        width = spec.feature_dim + index_dim + spec.discrete_dim * len(self.discrete)
        self.shared_norm = nn.LayerNorm(width)
        self.shared_in = nn.Linear(width, shared_dim)
        self.specific_norm = nn.LayerNorm(width)
        self.specific_up = nn.Linear(width, spec.specific_dim)
        self.specific_down = nn.Linear(spec.specific_dim, output_dim)
        nn.init.normal_(self.specific_down.weight, std=0.001)
        nn.init.zeros_(self.specific_down.bias)

        if self.side_dim:
            self.side_up = nn.Linear(self.side_dim, spec.side_hidden_dim, bias=False)
            self.side_down = nn.Linear(spec.side_hidden_dim, output_dim, bias=False)
            nn.init.zeros_(self.side_down.weight)

    def assemble(
        self, values: torch.Tensor, pos_embeds: torch.Tensor, discrete: torch.Tensor | None = None
    ) -> torch.Tensor:
        if values.shape[-1] < self.feature_dim:
            raise ValueError(f"modality {self.spec.name!r}: width {values.shape[-1]} < {self.feature_dim}")
        parts = [values[:, : self.feature_dim].float(), pos_embeds]
        if self.discrete:
            if discrete is None or discrete.shape[-1] < len(self.discrete):
                raise ValueError(f"modality {self.spec.name!r}: discrete columns disagree with spec")
            parts.extend(F.embedding(discrete[:, col], whole(emb.weight)) for col, emb in enumerate(self.discrete))
        return torch.cat(parts, dim=-1)

    def encode_shared(self, assembled: torch.Tensor) -> torch.Tensor:
        return F.gelu(_linear(_layer_norm(assembled, self.shared_norm), self.shared_in))

    def encode_specific(self, assembled: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        latent = F.gelu(_linear(_layer_norm(assembled, self.specific_norm), self.specific_up))
        return latent, _linear(latent, self.specific_down)

    def encode_side(self, side: torch.Tensor | None) -> torch.Tensor | None:
        if not self.side_dim:
            return None
        if side is None:
            raise ValueError(f"modality {self.spec.name!r}: side measurements required when no_side=False")
        if side.shape[-1] < self.side_dim:
            raise ValueError(f"modality {self.spec.name!r}: side width {side.shape[-1]} < {self.side_dim}")
        return _linear(F.gelu(_linear(side[:, : self.side_dim].float(), self.side_up)), self.side_down)


class AdaptiveGate(nn.Module):  # type: ignore[misc]
    """Convex adaptive gate blending shared trunk and modality-specific retention outputs."""

    def __init__(self, shared_dim: int, gate_mode: str = "adaptive", gate_init_bias: float = 0.0) -> None:
        super().__init__()
        if gate_mode not in {"adaptive", "shared_only", "fixed"}:
            raise ValueError(f"unsupported gate_mode {gate_mode!r}")
        self.gate_mode = gate_mode
        self.gate_init_bias = float(gate_init_bias)
        if gate_mode == "adaptive":
            self.norm = nn.LayerNorm(shared_dim)
            self.proj = nn.Linear(shared_dim, 1)
            nn.init.zeros_(self.proj.weight)
            nn.init.constant_(self.proj.bias, self.gate_init_bias)

    def forward(
        self, shared_latent: torch.Tensor, shared_out: torch.Tensor, specific_out: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if self.gate_mode == "shared_only":
            return shared_out, shared_out.new_zeros((shared_out.shape[0], 1))
        if self.gate_mode == "fixed":
            gate = torch.sigmoid(shared_out.new_tensor(self.gate_init_bias)).expand(shared_out.shape[0], 1)
        else:
            gate = torch.sigmoid(_linear(_layer_norm(shared_latent, self.norm), self.proj))
        return (1.0 - gate) * shared_out + gate * specific_out, gate


class MultiInstrumentFusion(nn.Module):  # type: ignore[misc]
    """Leave-one-out cross-instrument residual fusion for same-object `pair_group_id` groups."""

    def __init__(self, shared_dim: int, fusion_hidden_dim: int, output_dim: int) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(shared_dim * 2)
        self.up = nn.Linear(shared_dim * 2, fusion_hidden_dim)
        self.down = nn.Linear(fusion_hidden_dim, output_dim)
        nn.init.zeros_(self.down.weight)
        nn.init.zeros_(self.down.bias)

    def forward(
        self, shared_latent: torch.Tensor, counts: list[int], pair_groups: list[str | int | None]
    ) -> tuple[torch.Tensor, int]:
        zero_touch = shared_latent.new_zeros((shared_latent.shape[0], self.down.out_features))
        zero_touch = zero_touch + (
            whole(self.norm.weight).sum() + whole(self.up.weight).sum() + whole(self.down.weight).sum()
        ) * 0.0
        if len(counts) != len(pair_groups):
            raise ValueError(f"object counts ({len(counts)}) != pair_group_id entries ({len(pair_groups)})")

        grouped: dict[str | int, list[int]] = {}
        for obj_idx, group_id in enumerate(pair_groups):
            if group_id is not None and group_id != -1:
                grouped.setdefault(group_id, []).append(obj_idx)
        multi_groups = {gid: members for gid, members in grouped.items() if len(members) >= 2}
        if not multi_groups:
            return zero_touch, 0

        offsets = [0]
        for count in counts:
            offsets.append(offsets[-1] + count)
        summaries = [shared_latent[offsets[i] : offsets[i + 1]].mean(dim=0) for i in range(len(counts))]

        delta = zero_touch.clone()
        for members in multi_groups.values():
            member_stack = torch.stack([summaries[idx] for idx in members], dim=0)
            total, denom = member_stack.sum(dim=0), float(len(members) - 1)
            for local_i, obj_idx in enumerate(members):
                peer_ctx = (total - member_stack[local_i]) / denom
                start, end = offsets[obj_idx], offsets[obj_idx + 1]
                rows = shared_latent[start:end]
                pair_in = torch.cat([rows, peer_ctx.unsqueeze(0).expand_as(rows)], dim=-1)
                delta[start:end] = delta[start:end] + _linear(
                    F.gelu(_linear(_layer_norm(pair_in, self.norm), self.up)), self.down
                )
        return delta, len(multi_groups)


class ScientificConstraintHead(nn.Module):  # type: ignore[misc]
    """Optional auxiliary head predicting physical/chemical constraints from projected tokens."""

    def __init__(self, output_dim: int, constraint_dim: int) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(output_dim)
        self.head = nn.Linear(output_dim, constraint_dim)

    def forward(self, projected: torch.Tensor, counts: Sequence[int] | None = None) -> torch.Tensor:
        target = projected if counts is None else torch.stack(
            [chunk.mean(dim=0) for chunk in projected.split(list(counts))], dim=0
        )
        return _linear(_layer_norm(target, self.norm), self.head)


class SynergisticProjector(nn.Module):  # type: ignore[misc]
    """Unified multi-modality projector with shared trunk, modality retention branches & gating."""

    def __init__(
        self,
        modalities: Sequence[ModalitySpec],
        shared_dim: int,
        hidden_dim: int,
        index_dim: int,
        max_atoms: int,
        output_dim: int,
        *,
        depth: int = 0,
        block_mult: int = 2,
        block_exit_norm: bool = True,
        output_scale: float | None = None,
        gate_mode: str = "adaptive",
        gate_init_bias: float = 0.0,
        fusion_mode: str = "cross_instrument",
        fusion_hidden_dim: int | None = None,
        constraint_dim: int = 0,
        no_side: bool = False,
    ) -> None:
        super().__init__()
        self.modality_specs = tuple(modalities)
        self.id_to_name = {spec.modality_id: spec.name for spec in self.modality_specs}
        self.name_to_id = {spec.name: spec.modality_id for spec in self.modality_specs}
        self.id_to_slot = {spec.modality_id: slot for slot, spec in enumerate(self.modality_specs)}
        self.shared_dim, self.output_dim, self.max_atoms, self.no_side = shared_dim, output_dim, max_atoms, no_side
        self.feature_dim = max(spec.feature_dim for spec in self.modality_specs)
        self.max_feature_dim = self.feature_dim
        self.side_dim = 0 if no_side else max((spec.side_dim for spec in self.modality_specs), default=0)
        self.needs_side = bool(self.side_dim)
        self.needs_counts = True
        self.needs_modality_ids = True
        self.discrete: tuple[Any, ...] = (0,) * max((len(s.discrete_sizes) for s in self.modality_specs), default=0)

        self.atom_index = nn.Embedding(max_atoms, index_dim)
        self.modality_embed = nn.Embedding(len(self.modality_specs), shared_dim)
        nn.init.normal_(self.atom_index.weight, std=0.02)
        nn.init.normal_(self.modality_embed.weight, std=0.02)
        self.branches = nn.ModuleDict({
            s.name: ModalityBranch(s, index_dim, shared_dim, output_dim, no_side=no_side) for s in self.modality_specs
        })
        self.shared_up = nn.Linear(shared_dim, hidden_dim)
        self.shared_blocks = nn.ModuleList([ResidualBlock(hidden_dim, block_mult) for _ in range(depth)])
        self.shared_exit_norm: nn.Module = nn.LayerNorm(hidden_dim) if depth and block_exit_norm else nn.Identity()
        self.shared_down = nn.Linear(hidden_dim, output_dim)
        nn.init.normal_(self.shared_down.weight, std=0.001)
        nn.init.zeros_(self.shared_down.bias)

        self.gate = AdaptiveGate(shared_dim, gate_mode=gate_mode, gate_init_bias=gate_init_bias)
        self.fusion_mode = fusion_mode
        if fusion_mode == "cross_instrument":
            self.instrument_fusion: MultiInstrumentFusion | None = MultiInstrumentFusion(
                shared_dim, fusion_hidden_dim or shared_dim, output_dim
            )
        elif fusion_mode == "none":
            self.instrument_fusion = None
        else:
            raise ValueError(f"unsupported fusion_mode {fusion_mode!r}")
        self.constraint_head: ScientificConstraintHead | None = (
            ScientificConstraintHead(output_dim, constraint_dim) if constraint_dim > 0 else None
        )
        self.output_norm: nn.Module = OutputNorm(output_scale) if output_scale else nn.Identity()

    def _normalize_inputs(
        self,
        values: torch.Tensor | Sequence[torch.Tensor],
        atom_indices: torch.Tensor | None,
        modality_ids: torch.Tensor | Sequence[int | str] | None,
        counts: torch.Tensor | Sequence[int] | None,
    ) -> tuple[list[torch.Tensor], list[int], torch.Tensor, list[int]]:
        if isinstance(values, torch.Tensor):
            total_rows = int(values.shape[0])
            count_list = (
                [int(c) for c in counts.tolist()] if isinstance(counts, torch.Tensor)
                else ([int(c) for c in counts] if counts is not None else [total_rows])
            )
            if not count_list or any(c <= 0 for c in count_list) or sum(count_list) != total_rows:
                raise ValueError(f"invalid counts {count_list!r} for {total_rows} rows")
            segments, device = list(values.split(count_list, dim=0)), values.device
        else:
            segments = list(values)
            if not segments:
                raise ValueError("synergistic projector received empty values sequence")
            count_list = [int(seg.shape[0]) for seg in segments]
            if any(c <= 0 for c in count_list):
                raise ValueError(f"segments must be non-empty, got counts {count_list!r}")
            total_rows, device = sum(count_list), segments[0].device

        if atom_indices is None:
            positions = torch.cat([torch.arange(c, dtype=torch.long, device=device) for c in count_list])
        else:
            positions = atom_indices.to(device=device, dtype=torch.long)
            if int(positions.shape[0]) != total_rows:
                raise ValueError(f"{total_rows} payload rows but {positions.shape[0]} position identities")
        return segments, count_list, positions, self._resolve_modality_ids(modality_ids, count_list, total_rows)

    def _resolve_modality_ids(
        self, modality_ids: torch.Tensor | Sequence[int | str] | None, counts: list[int], total_rows: int
    ) -> list[int]:
        if modality_ids is None:
            if len(self.modality_specs) != 1:
                raise ValueError("modality_ids is required when projector has multiple modalities")
            return [self.modality_specs[0].modality_id] * len(counts)
        if isinstance(modality_ids, bool):
            raise TypeError("modality_ids cannot be a boolean")
        if isinstance(modality_ids, (int, str)):
            raw: list[Any] = [modality_ids] * len(counts)
        else:
            raw = modality_ids.tolist() if isinstance(modality_ids, torch.Tensor) else list(modality_ids)
        mapped = [self.name_to_id[item] if isinstance(item, str) else int(item) for item in raw]
        if any(mid not in self.id_to_name for mid in mapped):
            raise ValueError(f"unknown modality_id in {mapped!r}; registered: {sorted(self.id_to_name)}")
        if len(mapped) == len(counts):
            return mapped
        if len(mapped) == total_rows:
            per_object, offset = [], 0
            for count in counts:
                chunk = mapped[offset : offset + count]
                if len(set(chunk)) != 1:
                    raise ValueError("all rows within a single scientific object must share one modality_id")
                per_object.append(chunk[0])
                offset += count
            return per_object
        raise ValueError(f"modality_ids len {len(mapped)} != objects ({len(counts)}) or rows ({total_rows})")

    def _slice_optional(
        self, channel: torch.Tensor | Sequence[torch.Tensor | None] | None, counts: list[int]
    ) -> list[torch.Tensor | None]:
        if channel is None:
            return [None] * len(counts)
        if isinstance(channel, torch.Tensor):
            return list(channel.split(counts, dim=0))
        if len(channel) != len(counts):
            raise ValueError(f"optional channel length {len(channel)} != object count {len(counts)}")
        return list(channel)

    def _shared_forward(self, shared_latent: torch.Tensor) -> torch.Tensor:
        hidden = F.gelu(_linear(shared_latent, self.shared_up))
        for block in self.shared_blocks:
            hidden = block(hidden)
        if isinstance(self.shared_exit_norm, nn.LayerNorm):
            hidden = _layer_norm(hidden, self.shared_exit_norm)
        return _linear(hidden, self.shared_down)

    def _normalize_pair_groups(
        self, pair_group_id: torch.Tensor | Sequence[int | str | None] | None, counts: list[int]
    ) -> list[str | int | None]:
        if pair_group_id is None:
            return [None] * len(counts)
        if isinstance(pair_group_id, bool):
            raise TypeError("pair_group_id cannot be a boolean")
        if isinstance(pair_group_id, (int, str)):
            return [pair_group_id] * len(counts)
        raw = pair_group_id.tolist() if isinstance(pair_group_id, torch.Tensor) else list(pair_group_id)
        if len(raw) == len(counts):
            return raw
        if len(raw) == sum(counts):
            groups, offset = [], 0
            for count in counts:
                chunk = raw[offset : offset + count]
                if len(set(chunk)) != 1:
                    raise ValueError("all rows within a single scientific object must share one pair_group_id")
                groups.append(chunk[0])
                offset += count
            return groups
        raise ValueError(f"pair_group_id length {len(raw)} does not match object count {len(counts)}")

    def forward(
        self,
        values: torch.Tensor | Sequence[torch.Tensor],
        atom_indices: torch.Tensor | None = None,
        discrete: torch.Tensor | Sequence[torch.Tensor | None] | None = None,
        *,
        side: torch.Tensor | Sequence[torch.Tensor | None] | None = None,
        counts: torch.Tensor | Sequence[int] | None = None,
        modality_ids: torch.Tensor | Sequence[int | str] | None = None,
        pair_group_id: torch.Tensor | Sequence[int | str | None] | None = None,
        return_aux: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, dict[str, Any]]:
        segments, count_list, positions, obj_modalities = self._normalize_inputs(
            values, atom_indices, modality_ids, counts
        )
        discrete_list = self._slice_optional(discrete, count_list)
        side_list = self._slice_optional(side, count_list)
        pos_chunks = list(F.embedding(positions, whole(self.atom_index.weight)).split(count_list, dim=0))
        mod_table = whole(self.modality_embed.weight)

        shared_latents, specific_outs, side_outs = [], [], []
        for seg, pos_e, mid, disc, sd in zip(segments, pos_chunks, obj_modalities, discrete_list, side_list, strict=True):  # noqa: E501
            branch: ModalityBranch = self.branches[self.id_to_name[mid]]
            assembled = branch.assemble(seg, pos_e, disc)
            shared_latents.append(branch.encode_shared(assembled) + mod_table[self.id_to_slot[mid]].unsqueeze(0))
            specific_outs.append(branch.encode_specific(assembled)[1])
            side_outs.append(None if self.no_side else branch.encode_side(sd))

        shared_latent = torch.cat(shared_latents, dim=0)
        shared_out, specific_out = self._shared_forward(shared_latent), torch.cat(specific_outs, dim=0)
        combined, gate_values = self.gate(shared_latent, shared_out, specific_out)

        fused_groups = 0
        if self.instrument_fusion is not None:
            fusion_delta, fused_groups = self.instrument_fusion(
                shared_latent, count_list, self._normalize_pair_groups(pair_group_id, count_list)
            )
            combined = combined + fusion_delta

        if any(item is not None for item in side_outs):
            combined = combined + torch.cat(
                [
                    item if item is not None else combined.new_zeros((count, self.output_dim))
                    for item, count in zip(side_outs, count_list, strict=True)
                ],
                dim=0,
            )

        output = self.output_norm(combined)
        if not return_aux:
            return output
        aux: dict[str, Any] = {
            "gate_values": gate_values, "shared_out": shared_out, "specific_out": specific_out,
            "fused_groups": fused_groups, "modality_ids": obj_modalities, "counts": count_list,
        }
        if self.constraint_head is not None:
            aux["constraint_pred"] = self.constraint_head(output, count_list)
        return output, aux
