"""Cross-modal alignment (InfoNCE + hierarchical semantic anchors) and masked-modality completion hooks.

Supports simultaneous multi-instrument injection (3D Conformer, 1H/13C NMR, IR/Raman/UV-Vis, MS/MS)
with pair-quality filtering, missing-modality dropout, and readout-free (no-side) / with-side exports.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import torch
from torch import nn
from torch.nn import functional as F

MODALITY_ORDER: tuple[str, ...] = ("mol3d", "nmr", "ir_raman_uv", "msms")
MODALITY_TO_ID: dict[str, int] = {name: idx for idx, name in enumerate(MODALITY_ORDER)}


@dataclass(frozen=True)
class AlignmentConfig:
    """Hyperparameters for MultiSpectraAligner and cross-modal training losses."""

    input_dims: dict[str, int]
    latent_dim: int = 256
    tokens_per_modality: int = 8
    num_heads: int = 4
    num_layers: int = 2
    dropout: float = 0.1
    temperature: float = 0.07
    side_dim: int = 64
    completion_weight: float = 1.0
    anchor_weight: float = 0.5
    readout_weight: float = 0.5
    min_pair_quality: float = 0.25


def symmetric_infonce_loss(
    z_a: torch.Tensor,
    z_b: torch.Tensor,
    temperature: float = 0.07,
    pair_weights: torch.Tensor | None = None,
) -> torch.Tensor:
    """Weighted symmetric InfoNCE contrastive alignment loss between two modality views."""
    if z_a.shape != z_b.shape or z_a.ndim != 2 or z_a.shape[0] < 2:
        raise ValueError(f"expected matching 2D batches with N>=2, got {tuple(z_a.shape)} and {tuple(z_b.shape)}")
    a = F.normalize(z_a.float(), dim=-1)
    b = F.normalize(z_b.float(), dim=-1)
    logits = (a @ b.T) / max(float(temperature), 1e-4)
    labels = torch.arange(a.shape[0], device=a.device)
    loss_ab = F.cross_entropy(logits, labels, reduction="none")
    loss_ba = F.cross_entropy(logits.T, labels, reduction="none")
    per_pair = 0.5 * (loss_ab + loss_ba)
    if pair_weights is None:
        return per_pair.mean()
    weights = pair_weights.to(device=per_pair.device, dtype=per_pair.dtype).clamp_min(0.0)
    denom = weights.sum().clamp_min(1e-6)
    return (per_pair * weights).sum() / denom


def hierarchical_anchor_alignment_loss(
    z_query: torch.Tensor,
    z_anchor: torch.Tensor,
    semantic_sim: torch.Tensor,
    pair_quality: torch.Tensor,
    *,
    temperature: float = 0.1,
    min_quality: float = 0.25,
) -> torch.Tensor:
    """Soft-target alignment for Tier B weakly-paired experimental <-> simulated spectra.

    `semantic_sim` is an `[N, M]` matrix in `[0, 1]` derived from hierarchical chemical anchors
    (formula match, Murcko scaffold, functional-group Jaccard, Morgan Tanimoto). Pairs below
    `min_quality` are masked out to prevent noisy sim-to-real supervision.
    """
    q = F.normalize(z_query.float(), dim=-1)
    k = F.normalize(z_anchor.float(), dim=-1)
    logits = (q @ k.T) / max(float(temperature), 1e-4)
    sim = semantic_sim.to(device=logits.device, dtype=logits.dtype).clamp(0.0, 1.0)
    valid = (pair_quality.to(device=logits.device, dtype=logits.dtype) >= min_quality) & (sim.sum(dim=-1) > 1e-6)
    if not valid.any():
        return logits.sum() * 0.0
    targets = sim[valid] / sim[valid].sum(dim=-1, keepdim=True).clamp_min(1e-6)
    log_probs = F.log_softmax(logits[valid], dim=-1)
    kl = -(targets * log_probs).sum(dim=-1)
    weights = pair_quality.to(device=logits.device, dtype=logits.dtype)[valid].clamp_min(0.0)
    return (kl * weights).sum() / weights.sum().clamp_min(1e-6)


def masked_modality_completion_loss(
    predicted: torch.Tensor,
    target: torch.Tensor,
    masked_indicator: torch.Tensor,
) -> torch.Tensor:
    """Cosine + Smooth-L1 reconstruction loss evaluated strictly on masked modalities."""
    mask = masked_indicator.to(device=predicted.device, dtype=torch.bool)
    if not mask.any():
        return predicted.sum() * 0.0
    pred = predicted[mask].float()
    tgt = target[mask].detach().float()
    cos_loss = (1.0 - F.cosine_similarity(pred, tgt, dim=-1)).mean()
    l1_loss = F.smooth_l1_loss(pred, tgt)
    return cos_loss + 0.5 * l1_loss


class _ModalityAdapter(nn.Module):  # type: ignore[misc]
    def __init__(self, in_dim: int, latent_dim: int, tokens: int, dropout: float) -> None:
        super().__init__()
        self.tokens = tokens
        self.proj = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Linear(in_dim, latent_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(latent_dim, latent_dim),
            nn.LayerNorm(latent_dim),
        )
        self.slot_queries = nn.Parameter(torch.randn(1, tokens, latent_dim) * 0.02)
        self.attn = nn.MultiheadAttention(latent_dim, num_heads=4, dropout=dropout, batch_first=True)

    def forward(
        self, x: torch.Tensor, key_padding_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if x.ndim == 2:
            x = x.unsqueeze(1)
        h = self.proj(x)
        q = self.slot_queries.expand(h.shape[0], -1, -1)
        slots, _ = self.attn(q, h, h, key_padding_mask=key_padding_mask, need_weights=False)
        pooled = slots.mean(dim=1)
        return slots, pooled


class MultiSpectraAligner(nn.Module):  # type: ignore[misc]
    """Multi-instrument molecular encoder with cross-modal fusion, masked completion, and readout."""

    def __init__(self, config: AlignmentConfig) -> None:
        super().__init__()
        self.config = config
        self.modality_names = tuple(config.input_dims.keys())
        self.adapters = nn.ModuleDict(
            {
                name: _ModalityAdapter(dim, config.latent_dim, config.tokens_per_modality, config.dropout)
                for name, dim in config.input_dims.items()
            }
        )
        self.modality_embed = nn.Embedding(len(self.modality_names), config.latent_dim)
        self.mask_token = nn.Parameter(torch.randn(1, 1, config.latent_dim) * 0.02)
        layer = nn.TransformerEncoderLayer(
            d_model=config.latent_dim,
            nhead=config.num_heads,
            dim_feedforward=config.latent_dim * 4,
            dropout=config.dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.fusion = nn.TransformerEncoder(layer, num_layers=config.num_layers, enable_nested_tensor=False)
        self.contrastive_heads = nn.ModuleDict(
            {
                name: nn.Sequential(
                    nn.LayerNorm(config.latent_dim),
                    nn.Linear(config.latent_dim, config.latent_dim),
                )
                for name in self.modality_names
            }
        )
        self.completion_heads = nn.ModuleDict(
            {
                name: nn.Sequential(
                    nn.LayerNorm(config.latent_dim),
                    nn.Linear(config.latent_dim, config.latent_dim),
                    nn.GELU(),
                    nn.Linear(config.latent_dim, config.latent_dim),
                )
                for name in self.modality_names
            }
        )
        self.readout_head = nn.Sequential(
            nn.LayerNorm(config.latent_dim),
            nn.Linear(config.latent_dim, config.latent_dim),
            nn.GELU(),
            nn.Dropout(config.dropout),
            nn.Linear(config.latent_dim, config.side_dim),
        )

    def encode_modality(self, name: str, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Encode one modality into `(slots [B, T, D], pooled [B, D], contrastive_z [B, D])`."""
        slots, pooled = self.adapters[name](x)
        z = F.normalize(self.contrastive_heads[name](pooled), dim=-1)
        return slots, pooled, z

    def forward(
        self,
        inputs: Mapping[str, torch.Tensor],
        present_mask: Mapping[str, torch.Tensor],
        *,
        drop_mask: Mapping[str, torch.Tensor] | None = None,
    ) -> dict[str, Any]:
        """Fuse available modalities, predict masked modalities, and emit aligned tokens + readout."""
        batch_size = next(iter(inputs.values())).shape[0]
        device = next(iter(inputs.values())).device
        t_per_mod = self.config.tokens_per_modality

        token_blocks: list[torch.Tensor] = []
        modality_ids: list[torch.Tensor] = []
        key_pad_blocks: list[torch.Tensor] = []
        unmasked_pooled: dict[str, torch.Tensor] = {}
        contrastive_z: dict[str, torch.Tensor] = {}
        masked_flags: dict[str, torch.Tensor] = {}

        for idx, name in enumerate(self.modality_names):
            present = present_mask[name].to(device=device, dtype=torch.bool)
            dropped = (
                drop_mask[name].to(device=device, dtype=torch.bool)
                if drop_mask is not None and name in drop_mask
                else torch.zeros(batch_size, dtype=torch.bool, device=device)
            )
            is_masked = present & dropped
            visible = present & (~dropped)
            masked_flags[name] = is_masked

            slots, pooled, z = self.encode_modality(name, inputs[name])
            unmasked_pooled[name] = pooled
            contrastive_z[name] = z

            mod_emb = self.modality_embed(torch.full((batch_size, t_per_mod), idx, dtype=torch.long, device=device))
            masked_slots = self.mask_token.expand(batch_size, t_per_mod, -1)
            chosen = torch.where(visible[:, None, None], slots, masked_slots) + mod_emb
            token_blocks.append(chosen)
            modality_ids.append(torch.full((batch_size, t_per_mod), idx, dtype=torch.long, device=device))
            # Allow fused query tokens to attend to visible modalities and predict masked ones.
            key_pad_blocks.append((~present)[:, None].expand(batch_size, t_per_mod))

        seq = torch.cat(token_blocks, dim=1)
        seq_mod_ids = torch.cat(modality_ids, dim=1)
        pad_mask = torch.cat(key_pad_blocks, dim=1)
        # Ensure at least one position is unmasked per row to avoid NaN in attention.
        all_pad = pad_mask.all(dim=1)
        if all_pad.any():
            pad_mask = pad_mask.clone()
            pad_mask[all_pad, 0] = False

        fused = self.fusion(seq, src_key_padding_mask=pad_mask)
        valid_f = (~pad_mask).float().unsqueeze(-1)
        fused_pooled = (fused * valid_f).sum(dim=1) / valid_f.sum(dim=1).clamp_min(1.0)

        completed: dict[str, torch.Tensor] = {}
        for idx, name in enumerate(self.modality_names):
            start = idx * t_per_mod
            mod_fused = fused[:, start : start + t_per_mod].mean(dim=1)
            completed[name] = self.completion_heads[name](mod_fused + fused_pooled)

        readout_logits = self.readout_head(fused_pooled)
        return {
            "fused_tokens": fused,
            "modality_ids": seq_mod_ids,
            "fused_pooled": fused_pooled,
            "unmasked_pooled": unmasked_pooled,
            "contrastive_z": contrastive_z,
            "completed": completed,
            "masked_flags": masked_flags,
            "readout_logits": readout_logits,
        }


def sample_modality_dropout(
    present_mask: Mapping[str, torch.Tensor],
    *,
    drop_prob: float = 0.25,
    generator: torch.Generator | None = None,
) -> dict[str, torch.Tensor]:
    """Randomly mask 1+ modalities per item while guaranteeing at least one modality stays visible."""
    names = list(present_mask.keys())
    stack = torch.stack([present_mask[k].bool() for k in names], dim=1)  # [B, M]
    b, m = stack.shape
    rand = torch.rand((b, m), device=stack.device, generator=generator)
    drop = (rand < drop_prob) & stack
    # Guarantee at least one visible modality whenever >= 1 modality is present.
    remaining = stack & (~drop)
    none_left = (stack.sum(dim=1) > 0) & (remaining.sum(dim=1) == 0)
    if none_left.any():
        for row in torch.nonzero(none_left, as_tuple=False).flatten().tolist():
            avail = torch.nonzero(stack[row], as_tuple=False).flatten()
            keep_col = int(avail[0].item())
            drop[row, keep_col] = False
    return {name: drop[:, i] for i, name in enumerate(names)}


def compute_alignment_step_loss(
    outputs: Mapping[str, Any],
    present_mask: Mapping[str, torch.Tensor],
    config: AlignmentConfig,
    *,
    readout_targets: torch.Tensor | None = None,
    pair_weights: Mapping[tuple[str, str], torch.Tensor] | None = None,
) -> dict[str, torch.Tensor]:
    """Compute joint InfoNCE + masked-modality completion + optional readout supervision loss."""
    names = list(outputs["contrastive_z"].keys())
    zero = outputs["fused_pooled"].sum() * 0.0
    infonce_terms: list[torch.Tensor] = []
    for i, left in enumerate(names):
        for right in names[i + 1 :]:
            both = present_mask[left].bool() & present_mask[right].bool()
            if int(both.sum()) >= 2:
                w = pair_weights.get((left, right)) if pair_weights else None
                w_sel = w[both] if w is not None else None
                infonce_terms.append(
                    symmetric_infonce_loss(
                        outputs["contrastive_z"][left][both],
                        outputs["contrastive_z"][right][both],
                        temperature=config.temperature,
                        pair_weights=w_sel,
                    )
                )
    infonce = torch.stack(infonce_terms).mean() if infonce_terms else zero

    comp_terms = [
        masked_modality_completion_loss(
            outputs["completed"][name],
            outputs["unmasked_pooled"][name],
            outputs["masked_flags"][name],
        )
        for name in names
        if bool(outputs["masked_flags"][name].any())
    ]
    completion = torch.stack(comp_terms).mean() if comp_terms else zero

    readout = (
        F.binary_cross_entropy_with_logits(outputs["readout_logits"], readout_targets.float())
        if readout_targets is not None
        else zero
    )
    total = infonce + config.completion_weight * completion + config.readout_weight * readout
    return {"total": total, "infonce": infonce, "completion": completion, "readout": readout}


def synergistic_pair_alignment_loss(
    aux: Mapping[str, torch.Tensor],
    pair_group_ids: Sequence[str | int | None],
    modality_ids: Sequence[int],
    *,
    temperature: float = 0.07,
) -> torch.Tensor:
    """InfoNCE cross-modal alignment on `SynergisticProjector(..., return_aux=True)` shared states."""
    shared = aux["shared_out"]
    if shared.ndim == 3:
        shared = shared.mean(dim=1)
    zero = shared.sum() * 0.0
    groups: dict[str | int, list[tuple[int, int]]] = {}
    for idx, (gid, mid) in enumerate(zip(pair_group_ids, modality_ids, strict=True)):
        if gid is not None:
            groups.setdefault(gid, []).append((idx, int(mid)))
    left_idx, right_idx = [], []
    for entries in groups.values():
        if len(entries) < 2:
            continue
        for i in range(len(entries)):
            for j in range(i + 1, len(entries)):
                if entries[i][1] != entries[j][1]:
                    left_idx.append(entries[i][0])
                    right_idx.append(entries[j][0])
    if len(left_idx) < 2:
        return zero
    return symmetric_infonce_loss(shared[left_idx], shared[right_idx], temperature=temperature)


def build_multi_instrument_row(
    *,
    task_id: str,
    source_object: str,
    pair_group_id: str,
    array_index: Sequence[int],
    modalities: Sequence[str],
    system: str,
    question: str,
    think: str,
    answer: str,
    ablation_arm: str = "with_side",
) -> dict[str, Any]:
    """Build a `sage-training-data-v1` row matching #20 `modality_ids` & `pair_group_id` contracts."""
    indices = [int(i) for i in array_index]
    mod_ids = (
        [MODALITY_TO_ID.get(m, 0) for m in modalities]
        if len(modalities) == len(indices)
        else [MODALITY_TO_ID.get(modalities[0], 0)] * len(indices)
    )
    return {
        "task_id": task_id,
        "source_object": source_object,
        "group_id": pair_group_id,
        "pair_group_id": pair_group_id,
        "modality_ids": mod_ids,
        "modalities": list(modalities),
        "ablation_arm": ablation_arm,
        "family": "mol_multispectra_elucidation",
        "array_index": indices,
        "system": system,
        "question": question,
        "think": think,
        "answer": answer,
    }
