"""Collate scientific-payload packs: native text context plus the pack's frozen encoder states.

`build_text_ctx_labels` is the native packing, shifting and padding. This collator only carries the
payload fields through the same transformation: `mm_token_type_ids` follows `input_ids` through the
one-token drop and the padding, the states are concatenated in sample order, and the placeholder
count of every sample is re-checked against its state count. A mismatch is a packing bug, so it
raises instead of dropping the sample.
"""

import torch
from xtuner.v1.datasets.collator import ColateItem, build_text_ctx_labels
from xtuner.v1.datasets.data_item import Glm53VLDataItem
from xtuner.v1.utils.pad import pad_to_max_length

from trainkit.xtuner_ext.data import PAYLOAD_MODALITY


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
            pack, pack_max_length, padding_token_idx, pack_to_max_length, pad_chunk_size)
        kept = list(kept)

        modality = torch.cat([item["mm_token_type_ids"][:, : len(item["input_ids"])] for item in kept], dim=-1)
        modality = modality[:, :-1]
        if seq_ctx.num_padding > 0:
            modality = pad_to_max_length(modality, 0, max_length=pack_max_length, dim=-1)
        assert seq_ctx.input_ids is not None
        if modality.shape[-1] != seq_ctx.input_ids.shape[-1]:
            raise ValueError(f"payload modality length {modality.shape[-1]} != pack length "
                             f"{seq_ctx.input_ids.shape[-1]}")

        states: list[torch.Tensor] = []
        counts: list[list[int]] = []
        for item in kept:
            expected = list(item["num_img_tokens"])
            placeholders = int((item["mm_token_type_ids"][:, : len(item["input_ids"])] == PAYLOAD_MODALITY).sum())
            if placeholders != sum(expected) or item["pixel_values"].shape[0] != sum(expected):
                raise ValueError(f"sample with {item['num_tokens']} tokens has {placeholders} payload placeholders "
                                 f"and {item['pixel_values'].shape[0]} states, expected {sum(expected)}; "
                                 "pack_max_length is too small to hold this sample's payload")
            states.append(item["pixel_values"])
            counts.append(expected)
        total = int((modality == PAYLOAD_MODALITY).sum())
        if total != sum(sum(count) for count in counts):
            raise ValueError(f"pack holds {total} payload placeholders but {sum(map(sum, counts))} states")

        seq_ctx.pixel_values = states[0] if len(states) == 1 else torch.cat(states, dim=0)
        seq_ctx.mm_token_type_ids = modality
        seq_ctx.num_img_tokens = counts
        batch.append({"seq_ctx": seq_ctx, "shifted_labels": shifted_labels})
    return batch
