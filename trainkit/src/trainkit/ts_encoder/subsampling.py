"""Legacy-compatible time-series chunk Q-Former subsampling.

Only the ``TotalFixlenSingleResChunkQformerSubsampling`` path used by the
recovered checkpoint is implemented.  In particular, this is the zero-conv,
non-self-attention path with two learned queries.  Tensor operation order is
kept intentionally close to the source model for numerical parity.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import TYPE_CHECKING

import torch
from torch import nn
from torch.nn import functional as F

if TYPE_CHECKING:
    from .encoder import TimeSeriesEncoderConfig


def expand_attention_mask(mask: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    """Expand a [B,S] validity mask exactly as the legacy BERT mask helper."""
    batch_size, source_length = mask.shape
    expanded = mask[:, None, None, :].expand(batch_size, 1, 1, source_length).to(dtype)
    inverted = 1.0 - expanded
    return inverted.masked_fill(inverted.to(torch.bool), torch.finfo(dtype).min)


def causal_attention_mask(
    batch_size: int,
    length: int,
    dtype: torch.dtype,
    device: torch.device,
) -> torch.Tensor | None:
    """Return the legacy upper-left causal mask (None for length one)."""
    if length <= 1:
        return None
    mask = torch.full((length, length), torch.finfo(dtype).min, device=device)
    condition = torch.arange(length, device=device)
    mask.masked_fill_(condition < (condition + 1).view(length, 1), 0)
    mask = mask.to(dtype)
    return mask[None, None, :, :].expand(batch_size, 1, length, length)


def eager_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attention_mask: torch.Tensor | None,
    *,
    scaling: float,
    dropout: float,
    training: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    """The legacy eager attention, including FP32 softmax."""
    weights = torch.matmul(query, key.transpose(2, 3)) * scaling
    if attention_mask is not None:
        weights = weights + attention_mask
    weights = F.softmax(weights, dim=-1, dtype=torch.float32).to(query.dtype)
    weights = F.dropout(weights, p=dropout, training=training)
    output = torch.matmul(weights, value)
    return output.transpose(1, 2).contiguous(), weights


def sdpa_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attention_mask: torch.Tensor | None,
    *,
    scaling: float,
    dropout: float,
    is_causal: bool,
) -> tuple[torch.Tensor, None]:
    """SDPA counterpart used by Transformers 5.x for these attention layers."""
    is_causal = query.shape[2] > 1 and attention_mask is None and is_causal
    output = F.scaled_dot_product_attention(
        query,
        key,
        value,
        attn_mask=attention_mask,
        dropout_p=dropout,
        scale=scaling,
        is_causal=is_causal,
    )
    return output.transpose(1, 2).contiguous(), None


class BertSelfAttention(nn.Module):
    def __init__(self, config: TimeSeriesEncoderConfig, is_causal: bool) -> None:
        super().__init__()
        hidden = config.subsampling_hidden_dim
        heads = hidden // 16
        if hidden % heads != 0:
            raise ValueError("Q-Former hidden size must be divisible by its head count")
        self.num_attention_heads = heads
        self.attention_head_size = hidden // heads
        self.all_head_size = hidden
        self.scaling = self.attention_head_size**-0.5
        self.query = nn.Linear(hidden, hidden)
        self.key = nn.Linear(hidden, hidden)
        self.value = nn.Linear(hidden, hidden)
        self.dropout = nn.Dropout(0.1)
        self.is_causal = is_causal
        self.attention_backend = config.attention_backend

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        input_shape = hidden_states.shape[:-1]
        hidden_shape = (*input_shape, -1, self.attention_head_size)
        query = self.query(hidden_states).view(*hidden_shape).transpose(1, 2)
        key = self.key(hidden_states).view(*hidden_shape).transpose(1, 2)
        value = self.value(hidden_states).view(*hidden_shape).transpose(1, 2)
        dropout = self.dropout.p if self.training else 0.0
        if self.attention_backend == "eager":
            output, weights = eager_attention(
                query, key, value, attention_mask,
                scaling=self.scaling, dropout=dropout, training=self.training,
            )
        else:
            output, weights = sdpa_attention(
                query, key, value, attention_mask,
                scaling=self.scaling, dropout=dropout, is_causal=self.is_causal,
            )
        return output.reshape(*input_shape, -1).contiguous(), weights


class BertCrossAttention(nn.Module):
    def __init__(self, config: TimeSeriesEncoderConfig) -> None:
        super().__init__()
        hidden = config.subsampling_hidden_dim
        heads = hidden // 16
        self.num_attention_heads = heads
        self.attention_head_size = hidden // heads
        self.all_head_size = hidden
        self.scaling = self.attention_head_size**-0.5
        self.query = nn.Linear(hidden, hidden)
        self.key = nn.Linear(hidden, hidden)
        self.value = nn.Linear(hidden, hidden)
        self.dropout = nn.Dropout(0.1)
        self.is_causal = False
        self.attention_backend = config.attention_backend

    def forward(
        self,
        hidden_states: torch.Tensor,
        encoder_hidden_states: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        batch_size, target_length = hidden_states.shape[:-1]
        source_length = encoder_hidden_states.shape[1]
        query_shape = (batch_size, target_length, -1, self.attention_head_size)
        kv_shape = (batch_size, source_length, -1, self.attention_head_size)
        query = self.query(hidden_states).view(*query_shape).transpose(1, 2)
        key = self.key(encoder_hidden_states).view(*kv_shape).transpose(1, 2)
        value = self.value(encoder_hidden_states).view(*kv_shape).transpose(1, 2)
        dropout = self.dropout.p if self.training else 0.0
        if self.attention_backend == "eager":
            output, weights = eager_attention(
                query, key, value, attention_mask,
                scaling=self.scaling, dropout=dropout, training=self.training,
            )
        else:
            output, weights = sdpa_attention(
                query, key, value, attention_mask,
                scaling=self.scaling, dropout=dropout, is_causal=False,
            )
        return output.reshape(batch_size, target_length, -1).contiguous(), weights


class BertSelfOutput(nn.Module):
    def __init__(self, config: TimeSeriesEncoderConfig) -> None:
        super().__init__()
        hidden = config.subsampling_hidden_dim
        self.dense = nn.Linear(hidden, hidden)
        self.LayerNorm = nn.LayerNorm(hidden, eps=1e-12)
        self.dropout = nn.Dropout(0.1)

    def forward(self, hidden_states: torch.Tensor, input_tensor: torch.Tensor) -> torch.Tensor:
        hidden_states = self.dense(hidden_states)
        hidden_states = self.dropout(hidden_states)
        return self.LayerNorm(hidden_states + input_tensor)


class BertAttention(nn.Module):
    def __init__(self, config: TimeSeriesEncoderConfig, *, is_causal: bool, cross: bool) -> None:
        super().__init__()
        self.is_cross_attention = cross
        if cross:
            self.self = BertCrossAttention(config)
        else:
            self.self = BertSelfAttention(config, is_causal=is_causal)
        self.output = BertSelfOutput(config)

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        encoder_hidden_states: torch.Tensor | None = None,
        encoder_attention_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if self.is_cross_attention:
            attention_output, _ = self.self(
                hidden_states, encoder_hidden_states, encoder_attention_mask
            )
        else:
            attention_output, _ = self.self(hidden_states, attention_mask)
        return self.output(attention_output, hidden_states)


class BertIntermediate(nn.Module):
    def __init__(self, config: TimeSeriesEncoderConfig) -> None:
        super().__init__()
        hidden = config.subsampling_hidden_dim
        self.dense = nn.Linear(hidden, hidden * 4)
        self.intermediate_act_fn = nn.GELU()

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return self.intermediate_act_fn(self.dense(hidden_states))


class BertOutput(nn.Module):
    def __init__(self, config: TimeSeriesEncoderConfig) -> None:
        super().__init__()
        hidden = config.subsampling_hidden_dim
        self.dense = nn.Linear(hidden * 4, hidden)
        self.LayerNorm = nn.LayerNorm(hidden, eps=1e-12)
        self.dropout = nn.Dropout(0.1)

    def forward(self, hidden_states: torch.Tensor, input_tensor: torch.Tensor) -> torch.Tensor:
        hidden_states = self.dense(hidden_states)
        hidden_states = self.dropout(hidden_states)
        return self.LayerNorm(hidden_states + input_tensor)


class BertLayer(nn.Module):
    def __init__(self, config: TimeSeriesEncoderConfig) -> None:
        super().__init__()
        self.attention = BertAttention(config, is_causal=True, cross=False)
        self.crossattention = BertAttention(config, is_causal=False, cross=True)
        self.intermediate = BertIntermediate(config)
        self.output = BertOutput(config)

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor | None,
        encoder_hidden_states: torch.Tensor,
        encoder_attention_mask: torch.Tensor | None,
    ) -> torch.Tensor:
        hidden_states = self.attention(hidden_states, attention_mask)
        hidden_states = self.crossattention(
            hidden_states,
            None,
            encoder_hidden_states,
            encoder_attention_mask,
        )
        intermediate = self.intermediate(hidden_states)
        return self.output(intermediate, hidden_states)


class BertEmbeddings(nn.Module):
    def __init__(self, config: TimeSeriesEncoderConfig) -> None:
        super().__init__()
        hidden = config.subsampling_hidden_dim
        max_positions = max(config.num_query_list)
        self.word_embeddings = nn.Embedding(1, hidden, padding_idx=0)
        self.position_embeddings = nn.Embedding(max_positions, hidden)
        self.token_type_embeddings = nn.Embedding(2, hidden)
        self.LayerNorm = nn.LayerNorm(hidden, eps=1e-12)
        self.dropout = nn.Dropout(0.1)
        self.register_buffer(
            "position_ids", torch.arange(max_positions).expand((1, -1)), persistent=False
        )
        self.register_buffer(
            "token_type_ids", torch.zeros(self.position_ids.size(), dtype=torch.long), persistent=False
        )

    def forward(self, inputs_embeds: torch.Tensor) -> torch.Tensor:
        batch_size, sequence_length, _ = inputs_embeds.shape
        position_ids = self.position_ids[:, :sequence_length]
        token_type_ids = torch.zeros(
            (batch_size, sequence_length), dtype=torch.long, device=self.position_ids.device
        )
        embeddings = inputs_embeds + self.token_type_embeddings(token_type_ids)
        embeddings = embeddings + self.position_embeddings(position_ids)
        return self.dropout(self.LayerNorm(embeddings))


class BertEncoder(nn.Module):
    def __init__(self, config: TimeSeriesEncoderConfig) -> None:
        super().__init__()
        self.layer = nn.ModuleList(
            [BertLayer(config) for _ in range(config.qformer_layers)]
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor | None,
        encoder_hidden_states: torch.Tensor,
        encoder_attention_mask: torch.Tensor | None,
    ) -> torch.Tensor:
        for layer in self.layer:
            hidden_states = layer(
                hidden_states, attention_mask, encoder_hidden_states, encoder_attention_mask
            )
        return hidden_states


class BertPooler(nn.Module):
    """Retained because its trained tensors are present in the source checkpoint."""

    def __init__(self, config: TimeSeriesEncoderConfig) -> None:
        super().__init__()
        hidden = config.subsampling_hidden_dim
        self.dense = nn.Linear(hidden, hidden)
        self.activation = nn.Tanh()


class BertModel(nn.Module):
    def __init__(self, config: TimeSeriesEncoderConfig) -> None:
        super().__init__()
        self.embeddings = BertEmbeddings(config)
        self.encoder = BertEncoder(config)
        self.pooler = BertPooler(config)
        self.attention_backend = config.attention_backend

    def forward(
        self,
        inputs_embeds: torch.Tensor,
        encoder_hidden_states: torch.Tensor,
        encoder_attention_mask: torch.Tensor | None,
    ) -> torch.Tensor:
        batch_size, length, _ = inputs_embeds.shape
        embedding_output = self.embeddings(inputs_embeds)
        # The legacy eager path receives an explicit causal mask; its SDPA path
        # receives None and sets is_causal inside scaled_dot_product_attention.
        if self.attention_backend == "eager":
            attention_mask = causal_attention_mask(
                batch_size, length, embedding_output.dtype, embedding_output.device
            )
        else:
            attention_mask = None
        cross_mask = (
            None
            if encoder_attention_mask is None
            else expand_attention_mask(encoder_attention_mask, embedding_output.dtype)
        )
        return self.encoder(
            embedding_output, attention_mask, encoder_hidden_states, cross_mask
        )


class MRQFormer(nn.Module):
    def __init__(self, config: TimeSeriesEncoderConfig) -> None:
        super().__init__()
        self.num_query_list = config.num_query_list
        self.hidden_size = config.subsampling_hidden_dim
        self.query_token_list = nn.ParameterList()
        for num_queries in self.num_query_list:
            self.query_token_list.append(nn.Parameter(torch.randn(1, num_queries, self.hidden_size)))
        self.transformer = BertModel(config)
        self.encoder_proj = nn.Identity()
        self.proj_out = nn.Sequential(
            nn.Linear(self.hidden_size, 4 * self.hidden_size),
            nn.ReLU(),
            nn.Linear(4 * self.hidden_size, self.hidden_size),
        )

    def forward(
        self, encoder_features: torch.Tensor, attention_mask: torch.Tensor | None = None, res_idx: int = 0
    ) -> torch.Tensor:
        batch_size = encoder_features.shape[0]
        encoder_features = self.encoder_proj(encoder_features)
        query_tokens = self.query_token_list[res_idx].expand(batch_size, -1, -1)
        outputs = self.transformer(query_tokens, encoder_features, attention_mask)
        return self.proj_out(outputs)


class FixPositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_len: int = 200000) -> None:
        super().__init__()
        pe = torch.zeros(max_len, d_model, dtype=torch.float)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2, dtype=torch.float) * (-math.log(10000.0) / d_model)
        )
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0).transpose(0, 1).to(torch.float32)
        self.register_buffer("pe", pe, persistent=True)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        inputs = inputs + self.pe[: inputs.size(0), :].to(device=inputs.device, dtype=inputs.dtype)
        return inputs.clone()


@dataclass(frozen=True)
class SubsamplingGeometry:
    """Scalar tensors produced by the original dynamic-length arithmetic."""

    stride: torch.Tensor
    patch_size: torch.Tensor
    output_length: torch.Tensor
    pad_length: int
    patch_output_length: torch.Tensor


def subsampling_geometry(
    length: int,
    subrate: torch.Tensor | float | None,
    *,
    num_queries: int = 2,
    patch: int = 50,
    num_conv_layers: int = 0,
    device: torch.device | str = "cpu",
) -> SubsamplingGeometry:
    """Reproduce the old float32 scalar length/padding operation sequence."""
    device = torch.device(device)
    patch_max = torch.tensor([patch]).to(device)
    query_max = torch.tensor([num_queries]).to(device)
    if subrate is None:
        subrate = patch_max / query_max
    elif not isinstance(subrate, torch.Tensor):
        # The old caller constructs a tensor before reaching subsampling.
        subrate = torch.tensor(subrate)
    stride = subrate * query_max
    patch_size = torch.ceil(stride)
    input_length = torch.tensor(length).to(device)
    output_length = torch.ceil((input_length - patch_size) / stride + 1)
    pad_length = torch.ceil((output_length - 1) * stride + patch_size - input_length).long().item()
    patch_stride = subrate * num_queries
    patch_output_length = torch.floor(
        output_length * stride / (patch_stride * (2**num_conv_layers))
    )
    return SubsamplingGeometry(
        stride=stride,
        patch_size=patch_size,
        output_length=output_length,
        pad_length=pad_length,
        patch_output_length=patch_output_length,
    )


def legacy_chunk_output_lengths(
    length: int,
    subrate: torch.Tensor | float,
    *,
    num_queries: int = 2,
    device: torch.device | str = "cpu",
) -> tuple[int, int]:
    """Return pre-convolution Q-Former length and post-conv encoder length."""
    geometry = subsampling_geometry(
        length, subrate, num_queries=num_queries, device=device
    )
    # This is the source model's output_lens expression for an all-valid chunk.
    input_length = torch.tensor(length).to(device)
    chunk_length = (
        torch.ceil((input_length - geometry.patch_size) / geometry.stride + 1) * num_queries
    ).long()
    return int(chunk_length.item()), int(((chunk_length + 1) // 2).item())


class ChunkQFormerSubsampling(nn.Module):
    """The recovered 12800-chunk model's single-resolution subsampler."""

    def __init__(self, config: TimeSeriesEncoderConfig) -> None:
        super().__init__()
        if config.subsampling_num_conv_layers != 0 or config.subsampling_selfatt:
            raise ValueError("Only the recovered zero-conv Q-Former configuration is supported")
        self.patch_list = [config.subsampling_patch]
        self.num_query_list = config.num_query_list
        self.num_conv_layers = 0
        hidden_dim = config.subsampling_hidden_dim
        self.conv = nn.Conv1d(1, hidden_dim - 2, kernel_size=5, stride=1, padding=2)
        self.mask_pool = None
        self.mrqformer = MRQFormer(config)
        self.transformer_encoder = None
        self.pos_encoder = FixPositionalEncoding(
            hidden_dim, max_len=config.positional_encoding_max_len
        )
        channel_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim, nhead=config.channel_encoder_heads
        )
        self.channel_encoder = nn.TransformerEncoder(channel_layer, num_layers=1)
        self.fuze_proj = nn.Linear(hidden_dim, config.ts_adapt_in_dim)

    def forward(
        self, inputs: torch.Tensor, mask: torch.Tensor | None = None,
        subrate: torch.Tensor | float | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, None, None, None]:
        if mask is None:
            mask = torch.ones(inputs.shape).to(inputs.device)
        return self.forward_patch(inputs, mask, subrate)

    def forward_patch(
        self, inputs: torch.Tensor, mask: torch.Tensor,
        subrate: torch.Tensor | float | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, None, None, None]:
        with torch.set_grad_enabled(self.training):
            seq = inputs
            mean = seq.mean(dim=1, keepdim=True)
            std = seq.std(dim=1, keepdim=True)
            mean_feat = torch.sign(mean) * torch.log(torch.abs(mean) + 1.0)
            std_feat = torch.log(std + 1e-7)
            seq = (seq - mean) / (std + 1e-7)

            query_max = torch.tensor([max(self.num_query_list)]).to(seq.device)
            geometry = subsampling_geometry(
                inputs.shape[1], subrate,
                num_queries=max(self.num_query_list), patch=max(self.patch_list),
                num_conv_layers=self.num_conv_layers, device=seq.device,
            )
            st = geometry.stride
            ps = geometry.patch_size
            seq = F.pad(seq, (0, 0, 0, geometry.pad_length, 0, 0), "constant", 0)
            padded_mask = F.pad(mask, (0, 0, 0, geometry.pad_length, 0, 0), "constant", 0)

            batch_size, length, channels = seq.shape
            seq = seq.permute(0, 2, 1).reshape(batch_size * channels, 1, length)
            seq = F.relu(self.conv(seq))
            length = seq.shape[-1]
            seq = seq.reshape(batch_size, channels, -1, length).permute(0, 3, 1, 2)
            mean_feat = mean_feat.expand([batch_size, length, channels]).unsqueeze(-1)
            std_feat = std_feat.expand([batch_size, length, channels]).unsqueeze(-1)
            seq = torch.cat([seq, mean_feat, std_feat], dim=-1)
            dimension = seq.shape[-1]

            output_list = []
            for res_idx, _ in enumerate(self.patch_list):
                num_query = self.num_query_list[res_idx]
                base_subrate = (
                    subrate
                    if subrate is not None
                    else torch.tensor([max(self.patch_list)]).to(seq.device) / query_max
                )
                stride = base_subrate * num_query
                patch = torch.ceil(stride)
                indices = (
                    torch.floor(
                        torch.arange(0, geometry.patch_output_length.item()).to(seq.device) * stride
                    ).unsqueeze(1)
                    + torch.arange(torch.ceil(patch)).to(seq.device)
                ).long()
                patched = seq[:, indices, :, :]
                _, num_patches, patch_length, _, _ = patched.shape
                patched = patched.permute(1, 2, 0, 3, 4).reshape(
                    num_patches, patch_length, -1
                ).reshape(num_patches, patch_length, batch_size, channels, dimension)
                patched = patched.permute(2, 0, 1, 3, 4).reshape(
                    batch_size * num_patches, patch_length, channels, dimension
                )
                patched_mask = padded_mask[:, indices, :].reshape(
                    batch_size * num_patches, patch_length, channels
                )
                raw_output = self.forward_encoder(patched, patched_mask, res_idx)
                output_list.append(raw_output.reshape(-1, dimension))

            outputs = self.fuze_proj(torch.cat(output_list, dim=1))
            _, output_dimension = outputs.shape

        outputs = outputs.reshape(batch_size, -1, output_dimension)
        output_lens = torch.ceil(
            (padded_mask[:, :, 0].sum(dim=-1) - ps) / st + 1
        ) * query_max
        return outputs, output_lens, None, None, None

    def forward_encoder(
        self, inputs: torch.Tensor, mask: torch.Tensor, res_idx: int = 0
    ) -> torch.Tensor:
        x = inputs
        num_patch, patch_len, channels, dimension = x.shape
        x = x.permute(1, 0, 2, 3).reshape(patch_len, num_patch * channels, -1)
        x = self.pos_encoder(x)
        mask = mask.permute(0, 2, 1).reshape(num_patch * channels, patch_len)

        chunk_size = 4096 * 8
        all_outputs = []
        for index in range(0, x.size(1), chunk_size):
            x_chunk = x[:, index : index + chunk_size, :].contiguous()
            chunk_mask = mask[index : index + chunk_size]
            x_chunk = x_chunk.permute(1, 0, 2)
            x_chunk = self.mrqformer(x_chunk, attention_mask=chunk_mask, res_idx=res_idx)
            all_outputs.append(x_chunk.permute(1, 0, 2))
        x = torch.cat(all_outputs, dim=1)
        x = x.reshape(-1, num_patch, channels, dimension).permute(2, 1, 0, 3)
        x = x.reshape(channels, -1, dimension)

        all_outputs = []
        for index in range(0, x.size(1), chunk_size):
            x_chunk = x[:, index : index + chunk_size, :].contiguous()
            x_chunk = self.channel_encoder(x_chunk).mean(0)
            all_outputs.append(x_chunk)
        x = torch.cat(all_outputs, dim=0)
        return x.reshape(num_patch, -1, dimension)


# Descriptive alias for downstream code; the state-dict root remains encoder_embed.
TimeSeriesSubsampling = ChunkQFormerSubsampling
