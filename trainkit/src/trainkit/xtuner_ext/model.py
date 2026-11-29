"""GLM-5.3-Flash with a trainable scientific projector; the base model stays frozen.

The only change to the native compose model is where language-width features come from: instead of
the vision tower, the payload positions of the pack receive this projector's output. XTuner keeps
the Trainer, FSDP, packing, the scheduler, native CE/MTP and the optimizer. The projector's
parameters are declared FP32 and world-replicated through the native `PrecisionPolicy`, so
`scale_and_reduce_grad` reduces their gradients exactly as FSDP reduces an ordinary shard. MTP is
left enabled (`mtp_config.frozen` would switch its loss off); GLM is frozen by `requires_grad`
alone, so the main CE and MTP CE still reach the projector.
"""

import json
from pathlib import Path
from typing import Annotated, Any

from pydantic import BaseModel, ConfigDict, Field
import torch
import torch.distributed as dist
from xtuner.v1.data_proto import SequenceContext
from xtuner.v1.model.compose.glm53 import Glm53BaseConfig
from xtuner.v1.model.compose.glm53.modeling_glm53 import Glm53ForConditionalGeneration
from xtuner.v1.utils import log_rank0

from evalkit.glm_prompt_embeds import file_sha256
from trainkit.xtuner_ext import XTUNER_REVISION, projector
from trainkit.xtuner_ext.data import PAYLOAD_MODALITY


class SciProjectorSettings(BaseModel):
    model_config = ConfigDict(title="Scientific projector settings", extra="forbid")
    spec: Annotated[dict[str, Any], Field(description="`projector` block of a published config.json")]
    output_dim: int
    random_init: Annotated[bool, Field(description="initialize the projector afresh instead of loading")] = True
    seed: int | None = None
    weights: Annotated[Path | None, Field(description="warm-start checkpoint; unused when random_init")] = None
    weights_sha256: Annotated[str | None, Field(description="expected SHA-256 of a warm-start file")] = None
    initialized_from: dict[str, Any] = {}
    provenance: Annotated[dict[str, Any], Field(description="run identity written into the export")] = {}
    export: Annotated[dict[str, Any], Field(description="config.json written next to the export")]


class SciGlm53Config(Glm53BaseConfig):
    model_config = ConfigDict(title="GLM-5.3-Flash with a scientific projector", extra="forbid")
    sci_projector: SciProjectorSettings

    def build(self) -> "SciGlm53":
        if not (self.freeze_vision and self.freeze_projector and self.freeze_language):
            raise ValueError("scientific-projector SFT freezes the whole GLM base")
        if self.only_llm_forward:
            raise ValueError("only_llm_forward rewrites the freeze flags; this config sets them explicitly")
        return SciGlm53(self)

    @classmethod
    def from_hf(cls, hf_path: str | Path, sci_projector: SciProjectorSettings | None = None) -> "SciGlm53Config":
        base = Glm53BaseConfig.from_hf(hf_path)
        if sci_projector is None:
            raise ValueError("the scientific projector settings are required")
        fields = {name: getattr(base, name) for name in type(base).model_fields}
        return cls(**{**fields, "freeze_vision": True, "freeze_projector": True, "freeze_language": True,
                      "sci_projector": sci_projector})


class SciGlm53(Glm53ForConditionalGeneration):
    config: SciGlm53Config

    def __init__(self, config: SciGlm53Config) -> None:
        super().__init__(config)
        self.sci_projector = projector.build(config.sci_projector.spec, config.sci_projector.output_dim)
        self.sci_projector.requires_grad_(True)
        # Declared relative to the module; the compose root's PrecisionPolicy keeps them FP32,
        # world-replicated and reduced, and writes them back as FP32.
        self.sci_projector.fp32_param_names = tuple(
            name for name, _ in self.sci_projector.named_parameters())

    def fully_shard(self, fsdp_config: Any) -> Any:
        """Shard natively, then re-assert the freeze that FP8 padding drops.

        `Float8Handler.pad_for_fsdp` rebuilds a padded weight as `nn.Parameter(weight)`, whose
        default `requires_grad=True` discards the parameter's frozen state, so every FP8 linear
        that needs padding becomes trainable. It only triggers when the FSDP shard group needs it
        (`world_size // ep_size > 1`), which is why a single node never showed it. The optimizer is
        built right after this call, so re-freezing here is what keeps it to the projector alone.
        """
        sharded = super().fully_shard(fsdp_config)
        for module in (self.language_model, self.vision_tower, self.multi_modal_projector):
            module.requires_grad_(False)
        self.sci_projector.requires_grad_(True)
        trainable = sum(parameter.numel() for _, parameter in self.trainable_parameters())
        expected = projector.parameter_count(self.sci_projector)
        # A wrong optimizer membership invalidates the whole run, so check it once here.
        if trainable != expected:
            raise ValueError(f"{trainable} trainable parameters after sharding, expected {expected} "
                             "(the scientific projector alone)")
        log_rank0.info(f"Trainable parameters after sharding: {trainable} (projector only)")
        return sharded

    def _payload(self, seq_ctx: SequenceContext, device: torch.device) -> torch.Tensor | None:
        features = seq_ctx.pixel_values
        if features is None:
            return None
        counts = [count for sample in (seq_ctx.num_img_tokens or []) for count in sample]
        if sum(counts) != features.shape[0]:
            raise ValueError(f"{features.shape[0]} payload rows but per-object counts sum to {sum(counts)}")
        positions = torch.cat([torch.arange(count, dtype=torch.long) for count in counts])
        return self.sci_projector(features.to(device=device, dtype=torch.float32), positions.to(device))

    def _write_payload(self, inputs_embeds: torch.Tensor, seq_ctx: SequenceContext,
                       payload: torch.Tensor) -> torch.Tensor:
        """Write the pack's payload vectors over their placeholder positions, as the native splice does."""
        modality = seq_ctx.mm_token_type_ids
        if modality is None:
            raise ValueError("a scientific pack must carry mm_token_type_ids")
        if modality.shape != inputs_embeds.shape[:-1]:
            raise ValueError(f"modality shape {tuple(modality.shape)} != token shape "
                             f"{tuple(inputs_embeds.shape[:-1])}; the pack lost payload alignment")
        mesh = seq_ctx.sequence_parallel_mesh
        start = 0
        if mesh is not None and mesh.size() > 1:
            # Under SP this rank holds a slice of the pack while `payload` covers the whole pack:
            # count the same-modality placeholders on the preceding ranks to find this slice.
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
        rows = payload[start : start + local].to(inputs_embeds.dtype)
        inputs_embeds[mask] = inputs_embeds[mask] * 0.0 + rows
        return inputs_embeds

    def _prepare_llm_inputs(self, seq_ctx: SequenceContext) -> torch.Tensor:
        input_ids = seq_ctx.input_ids
        assert input_ids is not None
        inputs_embeds = self.language_model.embed_tokens(input_ids)
        # The frozen vision tower never runs, so no rank ever issues its collectives.
        payload = self._payload(seq_ctx, inputs_embeds.device)
        if payload is None:
            return inputs_embeds
        return self._write_payload(inputs_embeds, seq_ctx, payload)

    def from_hf(self, hf_path: str | Path, strict: bool = True) -> Any:
        if not strict:
            raise ValueError("the frozen GLM base must load strictly")
        result = super().from_hf(hf_path, strict=True)
        settings = self.config.sci_projector
        if settings.random_init:
            self._initialize_projector()
            return result
        if settings.weights is None:
            raise ValueError("a warm start needs a projector checkpoint; the default is a random init")
        digest = file_sha256(settings.weights)
        # Optional, and only for a warm start: the expected value comes from the published
        # checkpoint's own listing, never from the file about to be loaded.
        if settings.weights_sha256 and digest != settings.weights_sha256:
            raise ValueError(f"{settings.weights} has SHA-256 {digest}, expected {settings.weights_sha256}")
        projector.load_state(self.sci_projector, projector.read_state(settings.weights))
        log_rank0.info(f"Loaded scientific projector {settings.weights} "
                       f"({projector.parameter_count(self.sci_projector)} parameters, SHA-256 {digest}); "
                       f"FP32 declarations: {sorted(self.precision.param_names)}")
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
        log_rank0.info(f"Randomly initialized scientific projector with seed {settings.seed} "
                       f"({projector.parameter_count(self.sci_projector)} parameters); "
                       f"FP32 declarations: {sorted(self.precision.param_names)}")
        log_rank0.info(f"Projector initialization fingerprint: {json.dumps(fingerprint, sort_keys=True)}")

    def save_hf(self, hf_dir: str | Path, save_dtype: torch.dtype = torch.bfloat16,
                safetensors_prefix: str = "model") -> None:
        """Export the projector alone; the frozen base stays where it was loaded from."""
        directory = Path(hf_dir)
        settings = self.config.sci_projector
        tail = directory.name.rpartition("-")[2]
        provenance = {"step": int(tail) if tail.isdigit() else None, "export": directory.name,
                      "xtuner_revision": XTUNER_REVISION, "initialized_from": settings.initialized_from,
                      "trainable_parameters": projector.parameter_count(self.sci_projector),
                      **settings.provenance}
        if not dist.is_initialized() or dist.get_rank() == 0:
            spec = {**settings.export, "training_step": provenance["step"]}
            projector.export(self.sci_projector, directory, spec, provenance)
        if dist.is_initialized():
            dist.barrier()

    def async_save_hf(self, *args: Any, **kwargs: Any) -> Any:
        raise ValueError("the projector export is synchronous; set async_hf_export=False")


def projector_settings(projector_dir: Path, *, random_init: bool = True, seed: int | None = None,
                       weights_sha256: str | None = None,
                       source: dict[str, Any] | None = None) -> SciProjectorSettings:
    """Settings read from a published `sage-projector-v1` component directory.

    Only `config.json` is read by default: the architecture, the output width, the prompt layout and
    the export fields. A random initialization reads no weights at all. A warm start additionally
    loads `config.json`'s `weights` file from the same directory, and checks its SHA-256 when the
    caller states the expected value.
    """
    directory = Path(projector_dir)
    config = json.loads((directory / "config.json").read_text(encoding="utf-8"))
    export = {key: config[key] for key in ("component_type", "task", "weights", "projector", "output_dim",
                                           "base_model", "prompt", "scientific_inputs")}
    return SciProjectorSettings(
        spec=config["projector"], output_dim=int(config["output_dim"]),
        random_init=random_init, seed=seed,
        weights=None if random_init else directory / config["weights"],
        weights_sha256=None if random_init else weights_sha256,
        initialized_from={"method": "random", "seed": seed, "architecture_source": str(directory)}
        if random_init else {**(source or {}), "training_step": config.get("training_step"),
                             "projector_sha256": weights_sha256},
        export=export)
