"""Standalone, LLM-free InternS2Preview time-series encoder.

The default configuration is the recovered 12800-chunk, two-query, dynamic-
subrate model: 17 Whisper-style layers and 1024-dimensional output features.
No Transformers model class, remote code, vision module, or forecaster is used.
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from dataclasses import asdict, dataclass, fields
import json
import math
import os
from pathlib import Path
from typing import Any

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint as _grad_checkpoint

from .subsampling import (
    ChunkQFormerSubsampling,
    causal_attention_mask,
    eager_attention,
    legacy_chunk_output_lengths,
    sdpa_attention,
)

ENCODER_LENGTH_VERSION = "interns2-preview-fixlen-qformer-v1"
ENCODER_PACKAGE_FORMAT = "ts-sft-encoder-v1"


@dataclass
class TimeSeriesEncoderConfig:
    activation_dropout: float = 0.0
    activation_function: str = "gelu"
    attention_dropout: float = 0.0
    d_model: int = 768
    dropout: float = 0.0
    encoder_attention_heads: int = 8
    encoder_ffn_dim: int = 3072
    encoder_layerdrop: float = 0.0
    encoder_layers: int = 17
    max_source_positions: int = 1500
    num_mel_bins: int = 80
    out_hidden_size: int = 4096
    scale_embedding: bool = False
    ts_adapt_in_dim: int = 256
    ts_adapt_out_dim: int = 1024
    ts_hidden_dim: int = 1024
    chunk_size: int = 12800
    chunk_step: int = 12800
    subsampling_hidden_dim: int = 128
    subsampling_nhead: int = 8
    subsampling_patch: int = 50
    subsampling_num_query: int = 2
    subsampling_num_conv_layers: int = 0
    subsampling_selfatt: bool = False
    attention_backend: str = "sdpa"
    qformer_layers: int = 6
    channel_encoder_heads: int = 32
    positional_encoding_max_len: int = 200000

    def __post_init__(self) -> None:
        self.num_query_list = [self.subsampling_num_query]
        if self.ts_adapt_out_dim != self.ts_hidden_dim:
            raise ValueError("ts_adapt_out_dim must equal ts_hidden_dim")
        if self.activation_function != "gelu":
            raise ValueError("The recovered encoder uses gelu activation")
        if self.attention_backend not in {"eager", "sdpa"}:
            raise ValueError("attention_backend must be 'eager' or 'sdpa'")
        if self.chunk_size <= 0 or self.chunk_step <= 0:
            raise ValueError("chunk_size and chunk_step must be positive")
        if self.subsampling_num_query <= 0 or self.subsampling_hidden_dim < 32:
            raise ValueError("Invalid Q-Former query count or hidden dimension")
        if self.subsampling_hidden_dim % 16 != 0:
            raise ValueError("Q-Former hidden dimension must be divisible by 16")
        if self.subsampling_hidden_dim % self.channel_encoder_heads != 0:
            raise ValueError("Channel encoder hidden dimension must be divisible by its heads")
        if self.encoder_layers <= 0 or self.qformer_layers <= 0:
            raise ValueError("Encoder layer counts must be positive")
        if self.positional_encoding_max_len <= 0:
            raise ValueError("positional_encoding_max_len must be positive")

    @classmethod
    def from_dict(cls, values: dict[str, Any]) -> TimeSeriesEncoderConfig:
        if not isinstance(values, dict):
            raise TypeError("Encoder config must be a mapping")
        unknown = sorted(set(values) - {item.name for item in fields(cls)})
        if unknown:
            raise ValueError(f"Unknown encoder config fields: {unknown}")
        return cls(**values)

    @classmethod
    def from_json(cls, path: str | Path) -> TimeSeriesEncoderConfig:
        with Path(path).open("r", encoding="utf-8") as handle:
            values = json.load(handle)
        if values.get("format") != ENCODER_PACKAGE_FORMAT:
            raise ValueError("Unsupported or missing encoder package format")
        if values.get("length_version") != ENCODER_LENGTH_VERSION:
            raise ValueError("Unsupported encoder length version")
        return cls.from_dict(values["architecture"])

    def to_dict(self) -> dict[str, Any]:
        values = asdict(self)
        values.pop("num_query_list", None)
        return {
            "format": ENCODER_PACKAGE_FORMAT,
            "length_version": ENCODER_LENGTH_VERSION,
            "architecture": values,
        }


@dataclass
class TimeSeriesEncoderOutput:
    """Projector-ready features and the future decoder's padding contract."""

    encoder_features: torch.Tensor  # [B,N,1024] for the default config
    pad_mask: torch.Tensor  # [B,N], bool, True denotes padding
    lengths: torch.Tensor  # [B], int64

    def __iter__(self) -> Iterator[torch.Tensor]:
        # Permit ``features, pad_mask, lengths = encoder(...)``.
        yield self.encoder_features
        yield self.pad_mask
        yield self.lengths

    @property
    def last_hidden_state(self) -> torch.Tensor:
        return self.encoder_features

    def validate(self) -> TimeSeriesEncoderOutput:
        if self.encoder_features.ndim != 3:
            raise ValueError("encoder_features must have shape [B,N,D]")
        batch_size, max_length, _ = self.encoder_features.shape
        if tuple(self.pad_mask.shape) != (batch_size, max_length):
            raise ValueError("pad_mask shape does not match encoder features")
        if tuple(self.lengths.shape) != (batch_size,):
            raise ValueError("lengths must have shape [B]")
        if self.pad_mask.dtype != torch.bool or self.lengths.dtype != torch.int64:
            raise TypeError("pad_mask must be bool and lengths must be int64")
        expected = torch.arange(max_length, device=self.lengths.device).unsqueeze(0) >= self.lengths.unsqueeze(1)
        if not torch.equal(self.pad_mask, expected):
            raise ValueError("pad_mask is not the suffix mask induced by lengths")
        return self


torch.utils._pytree.register_pytree_node(
    TimeSeriesEncoderOutput,
    lambda output: ([output.encoder_features, output.pad_mask, output.lengths], None),
    lambda children, _: TimeSeriesEncoderOutput(*children),
)


class TimeSeriesAttention(nn.Module):
    def __init__(self, config: TimeSeriesEncoderConfig) -> None:
        super().__init__()
        self.embed_dim = config.d_model
        self.num_heads = config.encoder_attention_heads
        self.dropout = config.attention_dropout
        self.head_dim = self.embed_dim // self.num_heads
        if self.head_dim * self.num_heads != self.embed_dim:
            raise ValueError("d_model must be divisible by encoder_attention_heads")
        self.scaling = self.head_dim**-0.5
        self.k_proj = nn.Linear(self.embed_dim, self.embed_dim, bias=False)
        self.v_proj = nn.Linear(self.embed_dim, self.embed_dim, bias=True)
        self.q_proj = nn.Linear(self.embed_dim, self.embed_dim, bias=True)
        self.out_proj = nn.Linear(self.embed_dim, self.embed_dim, bias=True)
        self.attention_backend = config.attention_backend

    def forward(
        self, hidden_states: torch.Tensor, attention_mask: torch.Tensor | None
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        batch_size, target_length = hidden_states.shape[:-1]
        query_shape = (batch_size, target_length, -1, self.head_dim)
        # Preserve the source order: scale Q before its view/transpose, then
        # invoke attention with scaling=1.0.
        query = self.q_proj(hidden_states) * self.scaling
        query = query.view(*query_shape).transpose(1, 2).contiguous()
        key = self.k_proj(hidden_states).view(
            batch_size, -1, self.num_heads, self.head_dim
        ).transpose(1, 2).contiguous()
        value = self.v_proj(hidden_states).view(
            batch_size, -1, self.num_heads, self.head_dim
        ).transpose(1, 2).contiguous()
        dropout = self.dropout if self.training else 0.0
        if self.attention_backend == "eager":
            output, weights = eager_attention(
                query, key, value, attention_mask,
                scaling=1.0, dropout=dropout, training=self.training,
            )
        else:
            output, weights = sdpa_attention(
                query, key, value, attention_mask,
                scaling=1.0, dropout=dropout, is_causal=False,
            )
        output = output.reshape(batch_size, target_length, -1).contiguous()
        return self.out_proj(output), weights


class TimeSeriesEncoderLayer(nn.Module):
    def __init__(self, config: TimeSeriesEncoderConfig) -> None:
        super().__init__()
        self.self_attn = TimeSeriesAttention(config)
        self.self_attn_layer_norm = nn.LayerNorm(config.d_model)
        self.dropout = config.dropout
        self.activation_fn = nn.GELU()
        self.activation_dropout = config.activation_dropout
        self.fc1 = nn.Linear(config.d_model, config.encoder_ffn_dim)
        self.fc2 = nn.Linear(config.encoder_ffn_dim, config.d_model)
        self.final_layer_norm = nn.LayerNorm(config.d_model)

    def forward(
        self, hidden_states: torch.Tensor, attention_mask: torch.Tensor | None
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        residual = hidden_states
        hidden_states = self.self_attn_layer_norm(hidden_states)
        hidden_states, weights = self.self_attn(hidden_states, attention_mask)
        hidden_states = F.dropout(hidden_states, p=self.dropout, training=self.training)
        hidden_states = residual + hidden_states
        residual = hidden_states
        hidden_states = self.final_layer_norm(hidden_states)
        hidden_states = self.activation_fn(self.fc1(hidden_states))
        hidden_states = F.dropout(
            hidden_states, p=self.activation_dropout, training=self.training
        )
        hidden_states = self.fc2(hidden_states)
        hidden_states = F.dropout(hidden_states, p=self.dropout, training=self.training)
        hidden_states = residual + hidden_states
        if hidden_states.dtype == torch.float16:
            clamp_value = torch.finfo(hidden_states.dtype).max - 1000
            hidden_states = torch.clamp(hidden_states, min=-clamp_value, max=clamp_value)
        return hidden_states, weights


class WhisperStyleTimeSeriesEncoder(nn.Module):
    """The old ``encoder.*`` module, without HF cache/LLM machinery."""

    def __init__(self, config: TimeSeriesEncoderConfig) -> None:
        super().__init__()
        self.config = config
        self.dropout = config.dropout
        self.layerdrop = config.encoder_layerdrop
        self.embed_dim = config.d_model
        self.num_mel_bins = config.num_mel_bins
        self.max_source_positions = config.max_source_positions
        self.embed_scale = math.sqrt(self.embed_dim) if config.scale_embedding else 1.0
        self.conv1 = nn.Conv1d(config.num_mel_bins, config.d_model, kernel_size=3, padding=1)
        self.conv2 = nn.Conv1d(config.d_model, config.d_model, kernel_size=3, stride=2, padding=1)
        self.embed_positions = nn.Embedding(config.max_source_positions, config.d_model)
        self.layers = nn.ModuleList(
            [TimeSeriesEncoderLayer(config) for _ in range(config.encoder_layers)]
        )
        self.layer_norm = nn.LayerNorm(config.d_model)
        self.gradient_checkpointing = False
        self.mask_type = None
        self.chunk_length = None
        self.adapt_in = nn.Linear(config.ts_adapt_in_dim, 80)
        self.adapt_out = nn.Linear(config.d_model, config.ts_adapt_out_dim)

    def forward(
        self,
        input_features: torch.Tensor,
        input_length: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None,
        **_: Any,
    ) -> torch.Tensor:
        input_features = input_features.permute(1, 0, 2)
        input_features = self.adapt_in(input_features).permute(1, 2, 0)
        inputs_embeds = F.gelu(self.conv1(input_features))
        inputs_embeds = F.gelu(self.conv2(inputs_embeds)).permute(0, 2, 1)
        embed_pos = self.embed_positions.weight
        if inputs_embeds.shape[1] > embed_pos.shape[0]:
            target_length = inputs_embeds.shape[1]
            embed_pos = F.pad(
                embed_pos, [0, 0, 0, target_length - embed_pos.shape[0]],
                mode="constant", value=0,
            )
            hidden_states = inputs_embeds[:, : embed_pos.shape[0], :] + embed_pos
        else:
            hidden_states = inputs_embeds + embed_pos[: inputs_embeds.shape[1], :]
        hidden_states = F.dropout(hidden_states, p=self.dropout, training=self.training)

        # The production legacy caller always uses causal=True and discards the
        # supplied padding mask inside the encoder.  Keep that behavior here.
        batch_size, length = inputs_embeds.size()[:-1]
        attention_mask = causal_attention_mask(
            batch_size, length, inputs_embeds.dtype, inputs_embeds.device
        )
        for layer in self.layers:
            to_drop = False
            if self.training:
                to_drop = bool(torch.rand([]) < self.layerdrop)
            if not to_drop:
                use_ckpt = (
                    self.gradient_checkpointing
                    or os.environ.get("SCIP_ENCODER_GRAD_CKPT", "").strip().lower()
                    in ("1", "true", "yes")
                )
                if use_ckpt and self.training and torch.is_grad_enabled():
                    hidden_states, _ = _grad_checkpoint(
                        layer, hidden_states, attention_mask, use_reentrant=False
                    )
                else:
                    hidden_states, _ = layer(hidden_states, attention_mask)
        hidden_states = hidden_states.permute(1, 0, 2)
        hidden_states = self.layer_norm(hidden_states)
        hidden_states = self.adapt_out(hidden_states)
        return hidden_states.permute(1, 0, 2)


def make_pad_mask(lengths: torch.Tensor, max_length: int | None = None) -> torch.Tensor:
    """Legacy suffix padding mask: True at and after each sample's length."""
    if lengths.ndim != 1:
        raise ValueError("lengths must be one-dimensional")
    if max_length is None:
        max_length = int(lengths.max().item())
    sequence_range = torch.arange(0, max_length, device=lengths.device)
    expanded_lengths = sequence_range.unsqueeze(0).expand(lengths.size(0), max_length)
    return expanded_lengths >= lengths.unsqueeze(-1)


def dynamic_subrate(length: int | torch.Tensor) -> torch.Tensor:
    """The old per-sample subrate ``max(T / 500, 1)`` (float32 for int T)."""
    if not isinstance(length, torch.Tensor):
        length = torch.tensor(length)
    return max(length / 500, torch.tensor(1.0))


def encoder_output_length(
    length: int,
    *,
    chunk_size: int = 12800,
    chunk_step: int = 12800,
    max_length: int | None = 240000,
) -> int:
    """Compute N_ts without constructing the model, using old scalar semantics."""
    if length <= 0:
        raise ValueError("Time-series length must be positive")
    if max_length is not None and length > max_length:
        raise ValueError(f"Time-series length exceeds the preprocessing limit {max_length}")
    subrate = dynamic_subrate(length)
    total = 0
    start = 0
    while start < length:
        end = min(start + chunk_size, length)
        _, output_length = legacy_chunk_output_lengths(end - start, subrate)
        total += output_length
        if end >= length:
            break
        start += chunk_step
    return total


class TimeSeriesEncoder(nn.Module):
    """Complete old encoder path, returning projector-ready 1024-D features."""

    def __init__(self, config: TimeSeriesEncoderConfig | None = None) -> None:
        super().__init__()
        self.config = config or TimeSeriesEncoderConfig()
        self.encoder_embed = ChunkQFormerSubsampling(self.config)
        self.encoder = WhisperStyleTimeSeriesEncoder(self.config)

    @property
    def output_dim(self) -> int:
        return self.config.ts_hidden_dim

    def make_pad_mask(self, lengths: torch.Tensor) -> torch.Tensor:
        return make_pad_mask(lengths)

    def chunk_tensor(
        self, tensor: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Old non-overlapping chunking; no fixed-size right padding is added."""
        chunks = []
        masks = []
        length = tensor.shape[0]
        start = 0
        while start < length:
            end = min(start + self.config.chunk_size, length)
            chunk = tensor[start:end, :]
            chunks.append(chunk)
            mask = torch.zeros(chunk.shape)
            mask[: end - start, :] = 1
            masks.append(mask)
            if end >= length:
                break
            start += self.config.chunk_step
        output = nn.utils.rnn.pad_sequence(chunks, batch_first=True)
        output_mask = nn.utils.rnn.pad_sequence(masks, batch_first=True).to(output.device)
        return output, output_mask

    @staticmethod
    def concat_chunks_simple(
        chunks: torch.Tensor, chunk_lengths: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, int]:
        if chunk_lengths is None:
            return chunks.reshape(-1, chunks.shape[-1]), chunks.shape[0] * chunks.shape[1]
        signals = []
        signal_length = 0
        for index in range(chunks.shape[0]):
            valid_length = int(chunk_lengths[index].item())
            signals.append(chunks[index, :valid_length, :])
            signal_length += valid_length
        return torch.cat(signals, dim=0), signal_length

    def forward(
        self,
        time_series_signals: torch.Tensor | Sequence[torch.Tensor] | None = None,
        ts_lens: torch.Tensor | Sequence[int] | None = None,
        sr: torch.Tensor | None = None,
        channels: torch.Tensor | Sequence[int] | None = None,
        **_: Any,
    ) -> TimeSeriesEncoderOutput:
        del sr  # Accepted for source-call compatibility; never used by the old model.
        if time_series_signals is None:
            raise ValueError("time_series_signals must be provided")
        if isinstance(time_series_signals, (list, tuple)) or (
            isinstance(time_series_signals, torch.Tensor) and time_series_signals.ndim == 3
        ):
            batch_iterable = list(time_series_signals)
        else:
            raise ValueError("time_series_signals must be a list of [T,C] tensors or a [B,T,C] tensor")
        batch_size = len(batch_iterable)
        if batch_size == 0:
            raise ValueError("At least one time-series signal is required")
        if ts_lens is None:
            lengths = [int(signal.shape[0]) for signal in batch_iterable]
        else:
            lengths = [int(value) for value in ts_lens]
        if channels is None:
            channel_counts = [int(signal.shape[-1]) for signal in batch_iterable]
        else:
            channel_counts = [int(value) for value in channels]
        if len(lengths) != batch_size or len(channel_counts) != batch_size:
            raise ValueError("ts_lens and channels must match the batch size")

        batch_iter = []
        for signal, length, channel_count in zip(batch_iterable, lengths, channel_counts, strict=True):
            if signal.ndim != 2 or length <= 0 or channel_count <= 0:
                raise ValueError("Each signal must be [T,C] with positive sliced T and C")
            if length > signal.shape[0] or channel_count > signal.shape[1]:
                raise ValueError("ts_lens/channels exceed the input signal shape")
            batch_iter.append(signal[:length, :channel_count])

        outputs = []
        output_lens = []
        output_chunks = []
        for signal, length in zip(batch_iter, lengths, strict=True):
            chunks, mask = self.chunk_tensor(signal)
            subrate = dynamic_subrate(length)
            use_ckpt = os.environ.get("SCIP_ENCODER_GRAD_CKPT", "").strip().lower() in (
                "1",
                "true",
                "yes",
            )
            if use_ckpt and self.training and torch.is_grad_enabled():
                chunk_output, chunk_lens, _, _, _ = _grad_checkpoint(
                    self.encoder_embed, chunks, mask, subrate, use_reentrant=False
                )
            else:
                chunk_output, chunk_lens, _, _, _ = self.encoder_embed(chunks, mask, subrate)
            outputs.append(chunk_output)
            output_lens.append(chunk_lens)
            output_chunks.append(chunk_output.shape[0])

        feature_lens = torch.cat(output_lens, dim=0).long()
        max_len = int(feature_lens.max().item())
        padded_list = []
        for output in outputs:
            pad_length = int(max_len - output.shape[1])
            padded_list.append(
                F.pad(output, (0, 0, 0, pad_length, 0, 0), mode="constant", value=0)
            )
        concatenated = torch.cat(padded_list, dim=0)
        encoded = self.encoder(concatenated, feature_lens, make_pad_mask(feature_lens))
        encoded_lens = (feature_lens + 1) // 2

        features = []
        final_lengths = []
        start = 0
        for count in output_chunks:
            end = start + count
            feature, feature_length = self.concat_chunks_simple(
                encoded[start:end], encoded_lens[start:end]
            )
            features.append(feature)
            final_lengths.append(feature_length)
            start = end
        encoder_features = nn.utils.rnn.pad_sequence(features, batch_first=True)
        final_lengths_tensor = torch.tensor(final_lengths).to(encoded.device)
        pad_mask = make_pad_mask(final_lengths_tensor)
        return TimeSeriesEncoderOutput(encoder_features, pad_mask, final_lengths_tensor)

    def output_lengths(self, lengths: Sequence[int]) -> list[int]:
        return [
            encoder_output_length(
                int(length), chunk_size=self.config.chunk_size, chunk_step=self.config.chunk_step,
                max_length=None,
            )
            for length in lengths
        ]


def load_encoder_package(
    package_path: str | Path, *, device: torch.device | str = "cpu"
) -> TimeSeriesEncoder:
    """Safely load the independent safetensors package with strict metadata checks."""
    from safetensors.torch import load_file

    package_path = Path(package_path)
    config = TimeSeriesEncoderConfig.from_json(package_path / "config.json")
    state = load_file(str(package_path / "model.safetensors"), device=str(device))
    model = TimeSeriesEncoder(config).to(device)
    expected = model.state_dict()
    missing = sorted(set(expected) - set(state))
    unexpected = sorted(set(state) - set(expected))
    if missing or unexpected:
        raise ValueError(f"Encoder package key mismatch: missing={missing}, unexpected={unexpected}")
    for key, tensor in state.items():
        reference = expected[key]
        if tensor.shape != reference.shape or tensor.dtype != reference.dtype:
            raise ValueError(
                f"Encoder package tensor mismatch for {key}: "
                f"got {tuple(tensor.shape)}/{tensor.dtype}, "
                f"expected {tuple(reference.shape)}/{reference.dtype}"
            )
    model.load_state_dict(state, strict=True)
    return model


# Explicit compatibility aliases; unlike the old module these import no LLM code.
InternS2PreviewTimeSeriesEncoder = WhisperStyleTimeSeriesEncoder
TotalFixlenSingleResChunkQformerSubsampling = ChunkQFormerSubsampling
