"""Qwen3 Dense with a trainable scientific projector and a frozen language model."""

from pathlib import Path
from typing import Any

from pydantic import ConfigDict
import torch
from torch.distributed.fsdp import MixedPrecisionPolicy
from xtuner.v1.data_proto import SequenceContext
from xtuner.v1.loss import BaseLossContext
from xtuner.v1.model.base import ModelOutputs
from xtuner.v1.model.dense.qwen3 import Qwen3Dense, Qwen3DenseConfig
from xtuner.v1.utils import log_rank0

from evalkit.glm_prompt_embeds import file_sha256
from trainkit.xtuner_ext import projector
from trainkit.xtuner_ext.model import (
    UNUSED_TS_ENCODER_PARAMETERS,
    SciGlm53,
    SciProjectorSettings,
)
from trainkit.xtuner_ext.projector_blocks import whole


class SciQwen3DenseConfig(Qwen3DenseConfig):
    """Native Qwen3 Dense fields plus the scientific projector; no compose-model fields."""

    model_config = ConfigDict(title="Qwen3 Dense with a scientific projector", extra="forbid")
    sci_projector: SciProjectorSettings
    ts_encoder_package: Path | None = None
    ts_encoder_train: bool = False

    def build(self) -> "SciQwen3Dense":
        if self.ts_encoder_train and self.ts_encoder_package is None:
            raise ValueError("ts_encoder_train requires a pure-raw ts_encoder_package")
        if self.sci_projector.output_dim != self.hidden_size:
            raise ValueError(
                f"projector output_dim {self.sci_projector.output_dim} != Qwen3 hidden_size {self.hidden_size}"
            )
        return SciQwen3Dense(self)

    @classmethod
    def from_hf(
        cls,
        hf_path: str | Path,
        sci_projector: SciProjectorSettings | None = None,
    ) -> "SciQwen3DenseConfig":
        if sci_projector is None:
            raise ValueError("the scientific projector settings are required")
        base = Qwen3DenseConfig.from_hf(hf_path)
        fields = {name: getattr(base, name) for name in type(base).model_fields}
        return cls(**fields, sci_projector=sci_projector)


class SciQwen3Dense(Qwen3Dense):
    """Replace payload placeholders in embeddings, then run the unchanged Qwen3 Dense trunk."""

    config: SciQwen3DenseConfig

    def __init__(self, config: SciQwen3DenseConfig) -> None:
        super().__init__(config)
        settings = config.sci_projector
        self.sci_projector = projector.build(
            settings.spec,
            settings.output_dim,
            train_core=settings.train_core,
            train_side_only=settings.train_side_only,
        )
        # PrecisionPolicy keeps these parameters FP32 and replicated across the world mesh.
        self.sci_projector.fp32_param_names = tuple(name for name, _ in self.sci_projector.named_parameters())
        self.ts_encoder = None
        if config.ts_encoder_package is not None:
            # Lazy import preserves the features-only runtime boundary.
            from trainkit.ts_encoder.encoder import TimeSeriesEncoder, TimeSeriesEncoderConfig

            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False
            encoder_config = TimeSeriesEncoderConfig.from_json(config.ts_encoder_package / "config.json")
            # Match TrainEngine: construct on its current (meta) device; from_hf loads real weights after sharding.
            self.ts_encoder = TimeSeriesEncoder(encoder_config)
            if self.ts_encoder.output_dim != self.sci_projector.feature_dim:
                raise ValueError(
                    f"encoder output_dim {self.ts_encoder.output_dim} != projector feature_dim "
                    f"{self.sci_projector.feature_dim}"
                )
            self.ts_encoder.fp32_buffer_names = tuple(name for name, _ in self.ts_encoder.named_buffers())
        self._enforce_train_policy()
        # Dense initialized its load spec before the projector existed.
        self._init_load_spec()

    def _enforce_train_policy(self) -> None:
        """Freeze Qwen and allow exactly projector plus an optionally trainable raw encoder."""
        self.requires_grad_(False)
        settings = self.config.sci_projector
        projector.apply_train_policy(
            self.sci_projector,
            settings.spec,
            train_core=settings.train_core,
            train_side_only=settings.train_side_only,
        )
        expected = {
            f"sci_projector.{name}": parameter
            for name, parameter in self.sci_projector.named_parameters()
            if parameter.requires_grad
        }
        declared = {f"sci_projector.{name}" for name, _ in self.sci_projector.named_parameters()}
        expected_count = projector.parameter_count(self.sci_projector, trainable_only=True)
        if self.ts_encoder is not None:
            self.ts_encoder.requires_grad_(self.config.ts_encoder_train)
            if self.config.ts_encoder_train:
                for name, parameter in self.ts_encoder.named_parameters():
                    if name in UNUSED_TS_ENCODER_PARAMETERS:
                        parameter.requires_grad_(False)
            self.ts_encoder.train(self.config.ts_encoder_train)
            if self.config.ts_encoder_train:
                expected.update(
                    {
                        f"ts_encoder.{name}": parameter
                        for name, parameter in self.ts_encoder.named_parameters()
                        if parameter.requires_grad
                    }
                )
                expected_count += sum(
                    parameter.numel() for parameter in self.ts_encoder.parameters() if parameter.requires_grad
                )

        trainable = dict(self.trainable_parameters())
        if not expected or set(trainable) != set(expected):
            raise RuntimeError(
                "Qwen3 SciTS requires exactly the configured projector/encoder train policy; "
                f"trainable={sorted(trainable)}, expected={sorted(expected)}"
            )
        trainable_count = sum(parameter.numel() for parameter in trainable.values())
        if trainable_count != expected_count:
            raise RuntimeError(f"{trainable_count} trainable parameters, expected configured {expected_count}")
        if not declared <= self.precision.param_names:
            raise RuntimeError("every projector parameter must have an FP32/world-replica declaration")
        for name, parameter in self.sci_projector.named_parameters():
            whole(parameter)  # Projector remains world-replicated and is never sharded.
            if parameter.dtype != torch.float32:
                raise RuntimeError(f"scientific projector parameter {name} is {parameter.dtype}, expected FP32")
        if self.ts_encoder is not None:
            for name, parameter in self.ts_encoder.named_parameters():
                if parameter.dtype != torch.float32:
                    raise RuntimeError(f"raw encoder parameter {name} is {parameter.dtype}, expected FP32")

    def fully_shard(self, fsdp_config: Any) -> Any:
        if self.ts_encoder is not None:
            if fsdp_config.cpu_offload:
                raise ValueError("the initial raw SciTS encoder path requires cpu_offload=False")
            # Dense performs a root shard near its end. Pre-shard this complete FP32 unit so that
            # the root treats it as already managed instead of adding a second Shard placement.
            self.fsdp_config = fsdp_config
            self._init_device_mesh(fsdp_config)
            self.precision.set_default_mp_policy(
                MixedPrecisionPolicy(param_dtype=fsdp_config.param_dtype, reduce_dtype=fsdp_config.reduce_dtype)
            )
            self.precision.pin_unit(self.ts_encoder)
            self._fully_shard(
                mesh=self.fsdp_mesh,
                reshard_after_forward=fsdp_config.reshard_after_forward,
                offload_policy=None,
                module=self.ts_encoder,
            )
        sharded = super().fully_shard(fsdp_config)
        self._enforce_train_policy()
        trainable = sum(parameter.numel() for _, parameter in self.trainable_parameters())
        encoder_trainable = (
            sum(parameter.numel() for parameter in self.ts_encoder.parameters() if parameter.requires_grad)
            if self.ts_encoder is not None
            else 0
        )
        log_rank0.info(
            f"Trainable parameters after sharding: {trainable} "
            f"(projector={trainable - encoder_trainable}, encoder={encoder_trainable}, Qwen=0)"
        )
        return sharded

    # Reuse the audited payload, raw-encoder, SP-safe write, loading and export methods
    # without inheriting any GLM compose fields.
    _payload = SciGlm53._payload
    _raw_payload = SciGlm53._raw_payload
    _write_payload = SciGlm53._write_payload
    _initialize_projector = SciGlm53._initialize_projector
    _load_ts_encoder = SciGlm53._load_ts_encoder
    save_hf = SciGlm53.save_hf
    async_save_hf = SciGlm53.async_save_hf

    def _prepare_llm_inputs(self, seq_ctx: SequenceContext) -> torch.Tensor:
        input_ids = seq_ctx.input_ids
        assert input_ids is not None
        inputs_embeds = self.embed_tokens(input_ids)
        if self.ts_encoder is not None:
            payload = self._raw_payload(seq_ctx, inputs_embeds.device)
        else:
            payload = self._payload(seq_ctx, inputs_embeds.device)
        if payload is None:
            return inputs_embeds
        return self._write_payload(inputs_embeds, seq_ctx, payload)

    def forward(
        self,
        seq_ctx: SequenceContext,
        loss_ctx: dict[str, BaseLossContext | list[BaseLossContext]] | None = None,
    ) -> ModelOutputs:
        lang_seq_ctx = seq_ctx.copy(input_ids=None, inputs_embeds=self._prepare_llm_inputs(seq_ctx))
        return super().forward(lang_seq_ctx, loss_ctx)

    def from_hf(self, hf_path: str | Path, strict: bool = True) -> Any:
        """Strictly load only the Qwen3 HF base, then initialize the separate projector."""
        if not strict:
            raise ValueError("the frozen Qwen3 base must load strictly")

        # BaseModel's strict loader quite correctly rejects an extra sci_projector as missing HF
        # weights. Temporarily detach that independent component so strictness covers exactly the
        # native Qwen3 state, including unexpected checkpoint keys, then restore it in all cases.
        components = {}
        for name in ("sci_projector", "ts_encoder"):
            if name in self._modules:
                components[name] = self._modules[name]
                del self._modules[name]
        try:
            result = super().from_hf(hf_path, strict=True)
        finally:
            self._modules.update(components)
            self._init_load_spec()

        self._load_ts_encoder()
        settings = self.config.sci_projector
        if settings.random_init:
            self._initialize_projector()
        else:
            digest = file_sha256(settings.weights)
            if settings.weights_sha256 is not None and digest != settings.weights_sha256:
                raise ValueError(f"{settings.weights} has SHA-256 {digest}, expected {settings.weights_sha256}")
            projector.load_state(self.sci_projector, projector.read_state(settings.weights))
            log_rank0.info(
                f"Loaded scientific projector {settings.weights} "
                f"({projector.parameter_count(self.sci_projector)} parameters, SHA-256 {digest})"
            )
        self._enforce_train_policy()
        return result
