"""Collate scientific-payload packs: native text plus either cached features or pure raw signals.

`build_text_ctx_labels` handles native packing, shifting and padding. When optional `discrete` or
`side` channels exist on the sample items, they are validated per sample and packed along the last
axis of `seq_ctx.pixel_values` so native `SequenceContext` serialization and SP splitting stay intact;
ordinary tasks without those channels incur zero overhead and keep the original tensor untouched.
"""

from typing import Any

import torch
from xtuner.v1.data_proto import SequenceContext
from xtuner.v1.datasets.collator import ColateItem, build_text_ctx_labels
from xtuner.v1.datasets.data_item import Glm53VLDataItem
from xtuner.v1.utils.pad import pad_to_max_length

from trainkit.xtuner_ext.data import PAYLOAD_MODALITY


class SciRawSequenceContext(SequenceContext):
    """SequenceContext subclass preserving raw signals and optional multi-modality routing across SP split/copy."""

    def __init__(
        self, *args: Any, raw_signals: list[torch.Tensor] | None = None,
        modality_ids: list[int] | None = None, pair_group_ids: list[str | int | None] | None = None,
        pack_widths: tuple[int, int, int] | None = None, **kwargs: Any,
    ) -> None:
        super().__init__(*args, **kwargs)
        self.raw_signals, self.modality_ids = raw_signals, modality_ids
        self.pair_group_ids, self.pack_widths = pair_group_ids, pack_widths

    @classmethod
    def from_sequence_context(
        cls, seq_ctx: SequenceContext, raw_signals: list[torch.Tensor] | None = None, *,
        modality_ids: list[int] | None = None, pair_group_ids: list[str | int | None] | None = None,
        pack_widths: tuple[int, int, int] | None = None,
    ) -> "SciRawSequenceContext":
        wrapped = seq_ctx.copy()
        wrapped.__class__ = cls
        wrapped.raw_signals, wrapped.modality_ids = raw_signals, modality_ids
        wrapped.pair_group_ids, wrapped.pack_widths = pair_group_ids, pack_widths
        return wrapped  # type: ignore[no-any-return]

    def split(self, sequence_parallel_mesh: Any = None) -> "SciRawSequenceContext":
        result = super().split(sequence_parallel_mesh=sequence_parallel_mesh)
        if result is not self:
            result.__class__ = type(self)
            result.raw_signals, result.modality_ids = self.raw_signals, self.modality_ids
            result.pair_group_ids, result.pack_widths = self.pair_group_ids, self.pack_widths
        return result  # type: ignore[no-any-return]

    def copy(self, **overrides: Any) -> "SciRawSequenceContext":
        raw_signals = overrides.pop("raw_signals", self.raw_signals)
        modality_ids = overrides.pop("modality_ids", self.modality_ids)
        pair_group_ids = overrides.pop("pair_group_ids", self.pair_group_ids)
        pack_widths = overrides.pop("pack_widths", self.pack_widths)
        result = super().copy(**overrides)
        result.__class__ = type(self)
        result.raw_signals, result.modality_ids = raw_signals, modality_ids
        result.pair_group_ids, result.pack_widths = pair_group_ids, pack_widths
        return result  # type: ignore[no-any-return]


def _pack_channels(
    kept: list[Glm53VLDataItem], states: list[torch.Tensor], *, synergistic: bool = False
) -> tuple[torch.Tensor, tuple[int, int, int]]:
    from trainkit.modalities.synergistic.routing import pad_heterogeneous_states

    hetero = len({int(t.shape[-1]) for t in states}) > 1
    if not any("discrete" in item or "side" in item for item in kept):
        packed = pad_heterogeneous_states(states) if hetero else (states[0] if len(states) == 1 else torch.cat(states))
        return packed, (int(packed.shape[-1]), 0, 0)

    state_tensor = pad_heterogeneous_states(states) if hetero else torch.cat(states, dim=0).float()
    parts, widths = [state_tensor], [int(state_tensor.shape[-1])]
    for key in ("discrete", "side"):
        present = [key in item for item in kept]
        if not any(present):
            widths.append(0)
            continue
        if not all(present) and not synergistic:
            raise ValueError(f"mixed {key!r} channels within a single pack")
        max_w = max(int(item[key].shape[-1]) for item in kept if key in item)
        tensors = []
        for item, state in zip(kept, states, strict=True):
            if key not in item:
                tensors.append(state.new_zeros((state.shape[0], max_w), dtype=torch.float32))
            elif item[key].shape[0] != state.shape[0]:
                raise ValueError(f"{key} rows {item[key].shape[0]} != state rows {state.shape[0]}")
            else:
                tensors.append(item[key].float())
        ch_hetero = len({int(t.shape[-1]) for t in tensors}) > 1
        packed_ch = pad_heterogeneous_states(tensors) if ch_hetero else torch.cat(tensors, dim=0)
        parts.append(packed_ch)
        widths.append(int(packed_ch.shape[-1]))
    return torch.cat(parts, dim=-1), (widths[0], widths[1], widths[2])


def sci_payload_collator(
    instances: list[list[Glm53VLDataItem]],
    pack_max_length: int,
    padding_token_idx: int,
    pack_to_max_length: bool = True,
    pad_chunk_size: int = 256,
) -> list[ColateItem]:
    batch: list[ColateItem] = []
    for pack in instances:
        seq_ctx, shifted_labels, kept = build_text_ctx_labels(
            pack, pack_max_length, padding_token_idx, pack_to_max_length, pad_chunk_size
        )
        kept = list(kept)

        modality = torch.cat([item["mm_token_type_ids"][:, : len(item["input_ids"])] for item in kept], dim=-1)
        modality = modality[:, :-1]
        if seq_ctx.num_padding > 0:
            modality = pad_to_max_length(modality, 0, max_length=pack_max_length, dim=-1)
        assert seq_ctx.input_ids is not None
        if modality.shape[-1] != seq_ctx.input_ids.shape[-1]:
            raise ValueError(
                f"payload modality length {modality.shape[-1]} != pack length {seq_ctx.input_ids.shape[-1]}"
            )

        if not kept:
            raise ValueError("cannot collate an empty payload pack")
        raw_mode = "raw_values" in kept[0]
        if any(("raw_values" in item) != raw_mode for item in kept):
            raise ValueError("mixed raw and cached-feature samples within a single pack")

        states: list[torch.Tensor] = []
        raw_signals: list[torch.Tensor] = []
        counts: list[list[int]] = []
        for item in kept:
            expected = list(item["num_img_tokens"])
            placeholders = int((item["mm_token_type_ids"][:, : len(item["input_ids"])] == PAYLOAD_MODALITY).sum())
            if raw_mode:
                values = item["raw_values"]
                expected_shape = (item["raw_length"], item["raw_channels"])
                if (
                    "pixel_values" in item
                    or values.dtype != torch.float32
                    or tuple(values.shape) != expected_shape
                    or not torch.isfinite(values).all()
                ):
                    raise ValueError(
                        f"invalid pure-raw signal with shape {tuple(values.shape)}, expected {expected_shape}"
                    )
            else:
                values = item["pixel_values"]
            if placeholders != sum(expected) or (not raw_mode and values.shape[0] != sum(expected)):
                raise ValueError(
                    f"sample with {item['num_tokens']} tokens has {placeholders} payload placeholders, "
                    f"expected {sum(expected)}; pack_max_length is too small to hold this sample's payload"
                )
            if raw_mode:
                raw_signals.append(values)
            else:
                states.append(values)
            counts.append(expected)
        total = int((modality == PAYLOAD_MODALITY).sum())
        if total != sum(sum(count) for count in counts):
            raise ValueError(f"pack holds {total} payload placeholders but {sum(map(sum, counts))} states")

        from trainkit.modalities.synergistic.routing import collect_pack_routing

        modality_ids, pair_group_ids = collect_pack_routing(kept)
        if raw_mode:
            seq_ctx.pixel_values = None
            seq_ctx.mm_token_type_ids = modality
            seq_ctx.num_img_tokens = counts
            seq_ctx = SciRawSequenceContext.from_sequence_context(
                seq_ctx, raw_signals, modality_ids=modality_ids, pair_group_ids=pair_group_ids
            )
        else:
            is_syn = modality_ids is not None or pair_group_ids is not None
            seq_ctx.pixel_values, pack_widths = _pack_channels(kept, states, synergistic=is_syn)
            seq_ctx.mm_token_type_ids = modality
            seq_ctx.num_img_tokens = counts
            if is_syn:
                seq_ctx = SciRawSequenceContext.from_sequence_context(
                    seq_ctx, None, modality_ids=modality_ids, pair_group_ids=pair_group_ids, pack_widths=pack_widths
                )
        batch.append({"seq_ctx": seq_ctx, "shifted_labels": shifted_labels})
    return batch
