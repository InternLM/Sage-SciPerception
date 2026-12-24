"""GLM-5.3-Flash with a trainable scientific projector (and optional raw TS encoder); the base model stays frozen."""

import json
from pathlib import Path
from typing import Annotated, Any

from pydantic import BaseModel, ConfigDict, Field
import torch
import torch.distributed as dist
from torch.distributed.fsdp import MixedPrecisionPolicy
from torch.distributed.tensor import DTensor, distribute_tensor
from xtuner.v1.data_proto import SequenceContext
from xtuner.v1.engine.train_engine import HFCheckpointLoader
from xtuner.v1.model.compose.glm53 import Glm53BaseConfig
from xtuner.v1.model.compose.glm53.modeling_glm53 import Glm53ForConditionalGeneration
from xtuner.v1.utils import log_rank0

from evalkit.glm_prompt_embeds import file_sha256
from trainkit.xtuner_ext import XTUNER_REVISION, projector
from trainkit.xtuner_ext.data import PAYLOAD_MODALITY
from trainkit.xtuner_ext.frozen_fp8 import FrozenExperts, bf16_frozen_weights, replace_experts
from trainkit.xtuner_ext.projector_blocks import whole

INIT_ALIASES = {"released": "released", "warm-start": "released", "random": "random"}

UNUSED_TS_ENCODER_PARAMETERS = frozenset(
    {
        "encoder_embed.mrqformer.transformer.embeddings.word_embeddings.weight",
        "encoder_embed.mrqformer.transformer.pooler.dense.weight",
        "encoder_embed.mrqformer.transformer.pooler.dense.bias",
    }
)


def resolve_init_mode(mode: str) -> str:
    """Normalize projector init modes, treating `warm-start` as an alias of `released`."""
    if mode not in INIT_ALIASES:
        raise ValueError(f"projector init must be 'released', 'warm-start', or 'random', got {mode!r}")
    return INIT_ALIASES[mode]


class SciProjectorSettings(BaseModel):
    model_config = ConfigDict(title="Scientific projector settings", extra="forbid")
    spec: Annotated[dict[str, Any], Field(description="`projector` block of the released config.json")]
    output_dim: int
    weights: Path
    weights_sha256: str | None = None
    random_init: Annotated[bool, Field(description="initialize the projector afresh instead of loading")] = False
    seed: int | None = None
    train_core: bool = False
    train_side_only: bool = False
    initialized_from: dict[str, Any] = {}
    provenance: Annotated[dict[str, Any], Field(description="run identity written into the export")] = {}
    export: Annotated[dict[str, Any], Field(description="config.json written next to the export")]


class SciGlm53Config(Glm53BaseConfig):
    model_config = ConfigDict(title="GLM-5.3-Flash with a scientific projector", extra="forbid")
    sci_projector: SciProjectorSettings
    ts_encoder_package: Path | None = None
    ts_encoder_train: bool = False
    unfreeze_modalities: tuple[str, ...] = ()
    fp8_expert_checkpoint: Path | None = None

    def build(self) -> "SciGlm53":
        if not (self.freeze_vision and self.freeze_projector and self.freeze_language):
            raise ValueError("scientific-projector SFT freezes the whole GLM base")
        if self.only_llm_forward:
            raise ValueError("only_llm_forward rewrites the freeze flags; this config sets them explicitly")
        if self.ts_encoder_train and self.ts_encoder_package is None:
            raise ValueError("ts_encoder_train requires a pure-raw ts_encoder_package")
        if self.sci_projector.output_dim != self.text_config.hidden_size:
            raise ValueError(
                f"projector output_dim {self.sci_projector.output_dim} != "
                f"GLM-5.3 hidden_size {self.text_config.hidden_size}"
            )
        if self.fp8_expert_checkpoint is not None and (
            not dist.is_initialized() or dist.get_world_size() != 8 or self.text_config.ep_size != 8
            or self.text_config.expert_tp_size != 1 or self.text_config.float8_cfg is not None
            or not self.dcp_ignore_frozen_params
        ):
            raise ValueError("frozen FP8 experts require one EP8 group, BF16 compute config and frozen-weight reload")
        return SciGlm53(self)

    @classmethod
    def from_hf(cls, hf_path: str | Path, sci_projector: SciProjectorSettings | None = None) -> "SciGlm53Config":
        base = Glm53BaseConfig.from_hf(hf_path)
        if sci_projector is None:
            raise ValueError("the scientific projector settings are required")
        fields = {name: getattr(base, name) for name in type(base).model_fields}
        return cls(
            **{
                **fields,
                "freeze_vision": True,
                "freeze_projector": True,
                "freeze_language": True,
                "sci_projector": sci_projector,
            }
        )


class SciGlm53(Glm53ForConditionalGeneration):
    config: SciGlm53Config

    def __init__(self, config: SciGlm53Config) -> None:
        super().__init__(config)
        settings = config.sci_projector
        self.sci_projector = projector.build(
            settings.spec,
            settings.output_dim,
            train_core=settings.train_core,
            train_side_only=settings.train_side_only,
        )
        # Declared relative to the module; PrecisionPolicy keeps parameters FP32 and world-replicated.
        self.sci_projector.fp32_param_names = tuple(
            name for name, _ in self.sci_projector.named_parameters()
        )
        # Run frozen-FP8 BF16 conversion before attaching ts_encoder so raw encoder weights stay FP32.
        self._frozen_experts: list[FrozenExperts] = []
        if config.fp8_expert_checkpoint is not None:
            lm = self.language_model
            self._frozen_experts = replace_experts(lm, lm.to_hf_key_list)
            if not self._frozen_experts:
                raise ValueError("the GLM checkpoint has no routed experts")
            bf16_frozen_weights(self)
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

    def _enforce_train_policy(self) -> None:
        """Freeze the entire GLM base and allow exactly projector plus an optionally trainable raw encoder."""
        for module in (self.language_model, self.vision_tower, self.multi_modal_projector):
            module.requires_grad_(False)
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
        if self.config.unfreeze_modalities:
            from trainkit.modalities.synergistic.routing import apply_encoder_unfreeze_policy

            attached = {"ts_encoder": self.ts_encoder} if self.ts_encoder is not None else {}
            apply_encoder_unfreeze_policy(
                attached, unfreeze_modalities=self.config.unfreeze_modalities,
                exclude_param_names={"ts_encoder": UNUSED_TS_ENCODER_PARAMETERS}, require_fp32=False,
            )
            if self.ts_encoder is not None:
                for n, p in self.ts_encoder.named_parameters():
                    if p.requires_grad:
                        expected[f"ts_encoder.{n}"], expected_count = p, expected_count + p.numel()
        elif self.ts_encoder is not None:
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
            raise ValueError(
                "GLM-5.3 SciTS requires exactly the configured projector/encoder train policy; "
                f"trainable={sorted(trainable)}, expected={sorted(expected)}"
            )
        trainable_count = sum(parameter.numel() for parameter in trainable.values())
        if trainable_count != expected_count:
            raise ValueError(
                f"{trainable_count} trainable parameters, expected {expected_count} "
                "(the scientific projector/encoder policy alone)"
            )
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
        """Pre-shard optional raw TS encoder in FP32, shard GLM natively, then re-assert freeze policy."""
        if self.ts_encoder is not None:
            if fsdp_config.cpu_offload:
                raise ValueError("the raw SciTS encoder path requires cpu_offload=False")
            # Pre-shard this complete FP32 unit on the world mesh before BaseComposeModel performs
            # its root shard so FSDP treats ts_encoder as already managed without a second Shard(0).
            self.fsdp_config = fsdp_config
            self.fsdp_mesh = self._init_world_mesh()
            self._world_mesh = self.fsdp_mesh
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
        if self.ts_encoder is not None:
            log_rank0.info(
                f"Trainable parameters after sharding: {trainable} "
                f"(projector={trainable - encoder_trainable}, encoder={encoder_trainable}, GLM=0)"
            )
        else:
            log_rank0.info(f"Trainable parameters after sharding: {trainable} (projector only)")
        return sharded

    def _payload(self, seq_ctx: SequenceContext, device: torch.device) -> torch.Tensor | None:
        features = seq_ctx.pixel_values
        if features is None:
            return None
        counts = [count for sample in (seq_ctx.num_img_tokens or []) for count in sample]
        if sum(counts) != features.shape[0]:
            raise ValueError(f"{features.shape[0]} payload rows but per-object counts sum to {sum(counts)}")
        positions = torch.cat([torch.arange(count, dtype=torch.long) for count in counts]).to(device)
        proj = self.sci_projector
        fdim, ndisc, sdim = proj.feature_dim, len(proj.discrete), proj.side_dim
        pw = getattr(seq_ctx, "pack_widths", None) if getattr(proj, "needs_modality_ids", False) else None
        sw, dw, sdw = pw if pw is not None else (fdim, ndisc, sdim)
        if features.shape[-1] != sw + dw + sdw or sw > fdim or dw > ndisc or sdw > sdim:
            raise ValueError(f"payload columns {features.shape[-1]} incompatible with {(sw, dw, sdw)}")
        packed = features.to(device=device, dtype=torch.float32)
        values = packed if (dw == 0 and sdw == 0) else packed[:, :sw]
        discrete = packed[:, sw : sw + dw].long() if dw else None
        side = packed[:, sw + dw : sw + dw + sdw] if sdw else None

        extra: dict[str, Any] = {}
        if self.sci_projector.needs_side:
            extra["side"] = side
        if self.sci_projector.needs_counts:
            extra["counts"] = torch.tensor(counts, dtype=torch.long, device=device)
        if getattr(self.sci_projector, "needs_modality_ids", False):
            extra["modality_ids"] = getattr(seq_ctx, "modality_ids", None)
            extra["pair_group_id"] = getattr(seq_ctx, "pair_group_ids", None)
        return self.sci_projector(values, positions, discrete, **extra)

    def _write_payload(
        self,
        inputs_embeds: torch.Tensor,
        seq_ctx: SequenceContext,
        payload: torch.Tensor,
    ) -> torch.Tensor:
        """Write the pack's payload vectors over their placeholder positions, as the native splice does."""
        modality = seq_ctx.mm_token_type_ids
        if modality is None:
            raise ValueError("a scientific pack must carry mm_token_type_ids")
        if modality.shape != inputs_embeds.shape[:-1]:
            raise ValueError(
                f"modality shape {tuple(modality.shape)} != token shape "
                f"{tuple(inputs_embeds.shape[:-1])}; the pack lost payload alignment"
            )
        mesh = seq_ctx.sequence_parallel_mesh
        start = 0
        if mesh is not None and mesh.size() > 1:
            shards = [torch.empty_like(modality) for _ in range(mesh.size())]
            dist.all_gather(shards, modality.contiguous(), group=mesh.get_group())
            start = int(sum((shard == PAYLOAD_MODALITY).sum() for shard in shards[: mesh.get_local_rank()]))
            total = int(sum((shard == PAYLOAD_MODALITY).sum() for shard in shards))
        else:
            total = int((modality == PAYLOAD_MODALITY).sum())
        if total != payload.shape[0]:
            raise ValueError(f"pack has {total} payload placeholders but {payload.shape[0]} projected rows")
        mask = modality == PAYLOAD_MODALITY
        local = int(mask.sum())
        if local == 0:
            # Keep every SP rank participating in projector/encoder backward so FSDP never hangs.
            return inputs_embeds + payload.sum().to(inputs_embeds.dtype) * 0.0
        rows = payload[start : start + local].to(inputs_embeds.dtype)
        inputs_embeds[mask] = inputs_embeds[mask] * 0.0 + rows
        return inputs_embeds

    def _raw_payload(self, seq_ctx: SequenceContext, device: torch.device) -> torch.Tensor:
        """Run the original encoder online and project only each sample's valid FP32 prefix."""
        if self.ts_encoder is None:
            raise RuntimeError("raw payload requires ts_encoder_package")
        if seq_ctx.pixel_values is not None:
            raise ValueError("pure raw mode must not receive cached pixel_values")
        raw_signals = getattr(seq_ctx, "raw_signals", None)
        if not raw_signals:
            raise ValueError("pure raw mode requires non-empty raw_signals")
        counts = [count for sample in (seq_ctx.num_img_tokens or []) for count in sample]
        if len(raw_signals) != len(counts):
            raise ValueError(f"raw signal count {len(raw_signals)} != payload object count {len(counts)}")
        if self.sci_projector.needs_side or len(self.sci_projector.discrete):
            raise ValueError("the current SciTS raw path has no side/discrete channels")

        self.ts_encoder.train(self.config.ts_encoder_train)
        signals = [signal.to(device=device, dtype=torch.float32) for signal in raw_signals]
        if self.config.ts_encoder_train:
            output = self.ts_encoder(time_series_signals=signals)
        else:
            # Freeze only the encoder; projector and LLM input gradients remain active.
            with torch.no_grad():
                output = self.ts_encoder(time_series_signals=signals)
        output.validate()
        if output.encoder_features.dtype != torch.float32:
            raise TypeError(f"raw encoder output is {output.encoder_features.dtype}, expected FP32")
        actual_counts = [int(value) for value in output.lengths.tolist()]
        if actual_counts != counts:
            raise ValueError(f"encoder output lengths {actual_counts} != placeholder counts {counts}")
        values = torch.cat(
            [output.encoder_features[index, :length] for index, length in enumerate(actual_counts)], dim=0
        )
        positions = torch.cat([torch.arange(count, dtype=torch.long, device=device) for count in actual_counts])
        extra: dict[str, Any] = {}
        if self.sci_projector.needs_counts:
            extra["counts"] = torch.tensor(actual_counts, dtype=torch.long, device=device)
        if getattr(self.sci_projector, "needs_modality_ids", False):
            extra["modality_ids"] = getattr(seq_ctx, "modality_ids", None)
            extra["pair_group_id"] = getattr(seq_ctx, "pair_group_ids", None)
        return self.sci_projector(values, positions, None, **extra)

    def _prepare_llm_inputs(self, seq_ctx: SequenceContext) -> torch.Tensor:
        input_ids = seq_ctx.input_ids
        assert input_ids is not None
        inputs_embeds = self.language_model.embed_tokens(input_ids)
        if self.ts_encoder is not None:
            payload = self._raw_payload(seq_ctx, inputs_embeds.device)
        else:
            payload = self._payload(seq_ctx, inputs_embeds.device)
        if payload is None:
            return inputs_embeds
        return self._write_payload(inputs_embeds, seq_ctx, payload)

    def _load_ts_encoder(self) -> None:
        """Strictly materialize the raw encoder after FSDP, independently of the LLM base."""
        if self.ts_encoder is None:
            return
        from safetensors.torch import load_file

        package = Path(self.config.ts_encoder_package)
        assert package is not None
        state = load_file(str(package / "model.safetensors"), device="cpu")
        if any(tensor.is_meta for tensor in self.ts_encoder.state_dict(keep_vars=True).values()):
            self.ts_encoder.to_empty(device=self.device)
        # BertEmbeddings' index buffers are non-persistent and absent from safetensors. to_empty()
        # does not initialize them, so rebuild the exact original values rather than reading garbage.
        embeddings = self.ts_encoder.encoder_embed.mrqformer.transformer.embeddings
        max_positions = max(self.ts_encoder.config.num_query_list)
        embeddings.position_ids = torch.arange(max_positions, device=self.device).expand((1, -1))
        embeddings.token_type_ids = torch.zeros_like(embeddings.position_ids)
        expected = self.ts_encoder.state_dict(keep_vars=True)
        if set(state) != set(expected):
            raise ValueError(
                f"encoder package keys differ: missing={sorted(set(expected) - set(state))}, "
                f"unexpected={sorted(set(state) - set(expected))}"
            )
        with torch.no_grad():
            for name, target in expected.items():
                value = state[name]
                if tuple(target.shape) != tuple(value.shape) or target.dtype != value.dtype:
                    raise ValueError(
                        f"encoder tensor {name} mismatch: {tuple(value.shape)}/{value.dtype} vs "
                        f"{tuple(target.shape)}/{target.dtype}"
                    )
                if isinstance(target, DTensor):
                    sharded = distribute_tensor(
                        value.to(device=target.device), target.device_mesh, target.placements
                    )
                    target.to_local().copy_(sharded.to_local())
                else:
                    target.copy_(value.to(target.device))
        log_rank0.info(
            f"Loaded original time-series encoder {package} "
            f"({sum(parameter.numel() for parameter in self.ts_encoder.parameters())} parameters, "
            f"SHA-256 {file_sha256(package / 'model.safetensors')})"
        )

    def from_hf(self, hf_path: str | Path, strict: bool = True) -> Any:
        if not strict:
            raise ValueError("the frozen GLM base must load strictly")
        result = super().from_hf(hf_path, strict=True)
        if self.config.fp8_expert_checkpoint is not None:
            loader = HFCheckpointLoader(self.config.fp8_expert_checkpoint)
            for expert in self._frozen_experts:
                expert.load(loader, torch.device(self.device))
            expert_gib = sum(expert.weight.numel() for expert in self._frozen_experts) / (2**30)
            log_rank0.info(f"Loaded {expert_gib:.2f} GiB of frozen FP8 expert values per rank")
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
                f"({projector.parameter_count(self.sci_projector)} parameters, SHA-256 {digest}); "
                f"FP32 declarations: {sorted(self.precision.param_names)}"
            )
        self._enforce_train_policy()
        return result

    def _initialize_projector(self) -> None:
        """Give the projector a fresh native initialization; no historical weights are read."""
        settings = self.config.sci_projector
        if settings.seed is None:
            raise ValueError("a random projector initialization requires an explicit seed")
        state = projector.random_state(settings.spec, settings.output_dim, settings.seed)
        shared = projector.share_state(state, self.device)
        projector.load_state(self.sci_projector, shared)
        fingerprint = projector.state_fingerprint(shared)
        log_rank0.info(
            f"Randomly initialized scientific projector with seed {settings.seed} "
            f"({projector.parameter_count(self.sci_projector)} parameters); "
            f"FP32 declarations: {sorted(self.precision.param_names)}"
        )
        log_rank0.info(f"Projector initialization fingerprint: {json.dumps(fingerprint, sort_keys=True)}")

    def save_hf(
        self,
        hf_dir: str | Path,
        save_dtype: torch.dtype = torch.bfloat16,
        safetensors_prefix: str = "model",
    ) -> None:
        """Export projector and, for raw runs, a reloadable FP32 original-encoder package."""
        directory = Path(hf_dir)
        settings = self.config.sci_projector
        tail = directory.name.rpartition("-")[2]
        provenance = {
            "step": int(tail) if tail.isdigit() else None,
            "export": directory.name,
            "xtuner_revision": XTUNER_REVISION,
            "initialized_from": settings.initialized_from,
            "trainable_parameters": projector.parameter_count(self.sci_projector, trainable_only=True),
            **settings.provenance,
        }
        if not dist.is_initialized() or dist.get_rank() == 0:
            spec = {**settings.export, "training_step": provenance["step"]}
            projector.export(self.sci_projector, directory, spec, provenance)
        if dist.is_initialized():
            dist.barrier()

        if self.ts_encoder is None:
            return
        state = {
            name: (tensor.full_tensor() if isinstance(tensor, DTensor) else tensor)
            .detach()
            .to(device="cpu", dtype=torch.float32)
            .contiguous()
            for name, tensor in self.ts_encoder.state_dict(keep_vars=True).items()
        }
        if not dist.is_initialized() or dist.get_rank() == 0:
            from safetensors.torch import save_file

            package_value = self.config.ts_encoder_package
            assert package_value is not None
            package = Path(package_value)
            encoder_dir = directory / "encoder"
            encoder_dir.mkdir()
            weights = encoder_dir / "model.safetensors"
            save_file(state, str(weights))
            (encoder_dir / "config.json").write_bytes((package / "config.json").read_bytes())
            original = json.loads((package / "manifest.json").read_text(encoding="utf-8"))
            manifest = {
                "format": original["format"],
                "length_version": original["length_version"],
                "source": {"package": str(package), **original["source"]},
                "artifacts": {"weights_sha256": file_sha256(weights)},
                "training_step": directory.name.rpartition("-")[2],
                "encoder_train": self.config.ts_encoder_train,
            }
            (encoder_dir / "manifest.json").write_text(
                json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
            )
            config_path = directory / "config.json"
            exported = json.loads(config_path.read_text(encoding="utf-8"))
            exported["scientific_inputs"] = {
                **exported["scientific_inputs"],
                "input_mode": "raw",
                "encoder_package": "encoder",
            }
            projector_trainable = projector.parameter_count(self.sci_projector, trainable_only=True)
            encoder_trainable = sum(
                parameter.numel() for parameter in self.ts_encoder.parameters() if parameter.requires_grad
            )
            exported["training"] = {
                **exported["training"],
                "trainable_parameters": projector_trainable + encoder_trainable,
                "projector_trainable_parameters": projector_trainable,
                "encoder_trainable_parameters": encoder_trainable,
            }
            config_path.write_text(json.dumps(exported, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
            for path in (weights, encoder_dir / "config.json", encoder_dir / "manifest.json", config_path):
                path.chmod(0o644)
        if dist.is_initialized():
            dist.barrier()

    def async_save_hf(self, *args: Any, **kwargs: Any) -> Any:
        raise ValueError("the projector export is synchronous; set async_hf_export=False")


def released_settings(
    projector_dir: Path,
    weights_sha256: str | None = None,
    source: dict[str, Any] | None = None,
    *,
    random_init: bool = False,
    seed: int | None = None,
    train_core: bool = False,
    train_side_only: bool = False,
) -> SciProjectorSettings:
    """Settings that initialize from a released `sage-projector-v1` checkpoint directory."""
    directory = Path(projector_dir)
    config = json.loads((directory / "config.json").read_text(encoding="utf-8"))
    export = {
        key: config[key]
        for key in (
            "component_type",
            "task",
            "weights",
            "projector",
            "output_dim",
            "base_model",
            "prompt",
            "scientific_inputs",
        )
    }
    if random_init:
        initialized_from: dict[str, Any] = {
            "method": "random",
            "seed": seed,
            "architecture_source": str(directory),
        }
    else:
        initialized_from = {**(source or {}), "training_step": config.get("training_step")}
        if weights_sha256 is not None:
            initialized_from["projector_sha256"] = weights_sha256
    return SciProjectorSettings(
        spec=config["projector"],
        output_dim=int(config["output_dim"]),
        weights=directory / config["weights"],
        weights_sha256=weights_sha256,
        random_init=random_init,
        seed=seed,
        train_core=train_core,
        train_side_only=train_side_only,
        initialized_from=initialized_from,
        export=export,
    )
