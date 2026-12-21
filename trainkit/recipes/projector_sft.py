"""SFT for scientific atom modalities and raw TS joint training on 2x8 GPUs or single-node EP8 frozen FP8.

Environment: `SCIP_MODEL_PATH`, `SCIP_MANIFEST`, `SCIP_PROJECTOR`, `SCIP_PACK_MAX_LENGTH`,
`SCIP_GLOBAL_BATCH_SIZE`, `XTUNER_WORK_DIR`, and optionally `SCIP_PROJECTOR_SHA256`,
`SCIP_PROJECTOR_INIT` (`released`, `warm-start`, or `random`), `SCIP_PROJECTOR_SEED` (required
when random), `SCIP_TRAIN_CORE`, `SCIP_TRAIN_SIDE_ONLY`, `SCIP_PACK_CHUNK_SIZE` (default 100000),
`SCIP_SP_SIZE`, `SCIP_EP_SIZE`, `SCIP_CHECKPOINT_INTERVAL`, `SCIP_CHECKPOINT_MAXKEEP`,
`SCIP_HF_INTERVAL`, `SCIP_SNAPSHOT_INTERVAL`, `SCIP_SPLIT`, `SCIP_LR` (default 8e-6),
`SCIP_ENCODER_LR`, `SCIP_LR_TYPE`, `SCIP_LR_MIN`, `SCIP_WARMUP_RATIO`, `SCIP_EXPERIMENT`,
`SCIP_TOTAL_EPOCH` (default 1), `SCIP_TOTAL_STEP` (optional validation limit),
`SCIP_TOKENIZER_CACHE`, `SCIP_INPUT_MODE` (`features` or pure `raw`), `SCIP_TRAIN_ENCODER`,
`SCIP_FP8_EXPERTS` (enables single-node EP8), `SCIP_STOP_AFTER_CHECKPOINT` (test-only
controlled resume interruption), and `SCIP_SOURCE_{REPO,REVISION,PATH}`.
"""

import hashlib
import json
import os
from pathlib import Path

import torch
from xtuner.v1.config import FSDPConfig, LRConfig
from xtuner.v1.engine.train_engine import TrainStepInfo
from xtuner.v1.float8.config import Float8Config, ScalingGranularity
from xtuner.v1.loss import CELossConfig
from xtuner.v1.model.moe.glm53.glm53 import GLM53_MOE_EP_COMPILE_CFG
from xtuner.v1.model.moe.moe import MOE_BLOCK_FORWARD
from xtuner.v1.module.mtp import MTPConfig
from xtuner.v1.train import TrainerConfig
from xtuner.v1.train.trainer import HooksConfig, LoadCheckpointConfig

from trainkit import dataset as scip_dataset
from trainkit.scits import read_raw_manifest
from trainkit.xtuner_ext import packing
from trainkit.xtuner_ext.model import SciGlm53Config, released_settings, resolve_init_mode
from trainkit.xtuner_ext.optim import SciTSMuonConfig


def required(name: str) -> str:
    value = os.environ.get(name)
    if not value:
        raise ValueError(f"{name} must be set; the preflight report fixes its value")
    return value


def flag(name: str) -> bool:
    return os.environ.get(name, "").strip().lower() in ("1", "true", "yes")


model_path = Path(required("SCIP_MODEL_PATH"))
manifest = Path(required("SCIP_MANIFEST"))
projector_dir = Path(required("SCIP_PROJECTOR"))
projector_config = json.loads((projector_dir / "config.json").read_text(encoding="utf-8"))
projector_sha256 = os.environ.get("SCIP_PROJECTOR_SHA256") or None
split = os.environ.get("SCIP_SPLIT", "train")
default_exp = f"{str(projector_config.get('task', 'projector')).replace('/', '-')}-sft"
experiment_name = os.environ.get("SCIP_EXPERIMENT", default_exp)
work_dir = Path(
    os.environ.get("XTUNER_WORK_DIR", str(Path(__file__).resolve().parent / "work_dirs" / experiment_name))
)
cache_dir = Path(os.environ.get("SCIP_TOKENIZER_CACHE", str(work_dir / "tokenizer_cache")))

ep_size = int(os.environ.get("SCIP_EP_SIZE", "8"))
sp_size = int(os.environ.get("SCIP_SP_SIZE", str(packing.SP_SIZE)))
pack_chunk_size = int(os.environ.get("SCIP_PACK_CHUNK_SIZE", str(packing.PACK_CHUNK_SIZE)))
pack_max_length = int(required("SCIP_PACK_MAX_LENGTH"))
global_batch_size = int(required("SCIP_GLOBAL_BATCH_SIZE"))
intra_layer_micro_batch = 1
configured_total_epoch = int(os.environ.get("SCIP_TOTAL_EPOCH", "1"))
total_step = int(os.environ.get("SCIP_TOTAL_STEP", "0")) or None
total_epoch = configured_total_epoch if total_step is None else None
checkpoint_interval = int(os.environ.get("SCIP_CHECKPOINT_INTERVAL", "0"))
stop_after_checkpoint = int(os.environ.get("SCIP_STOP_AFTER_CHECKPOINT", "0"))
if stop_after_checkpoint < 0 or (
    stop_after_checkpoint
    and (checkpoint_interval <= 0 or stop_after_checkpoint % checkpoint_interval != 0)
):
    raise ValueError("SCIP_STOP_AFTER_CHECKPOINT must be a positive multiple of SCIP_CHECKPOINT_INTERVAL")

loss_cfg = CELossConfig(mode="chunk", chunk_size=1024)

raw_init = os.environ.get("SCIP_PROJECTOR_INIT", "released")
projector_init = resolve_init_mode(raw_init)
projector_seed = int(required("SCIP_PROJECTOR_SEED")) if projector_init == "random" else None
source = {
    key: val
    for key, env in (
        ("repo_id", "SCIP_SOURCE_REPO"),
        ("revision", "SCIP_SOURCE_REVISION"),
        ("path", "SCIP_SOURCE_PATH"),
    )
    if (val := os.environ.get(env))
} or {"task": projector_config.get("task"), "architecture_source": str(projector_dir)}

settings = released_settings(
    projector_dir,
    projector_sha256,
    source,
    random_init=projector_init == "random",
    seed=projector_seed,
    train_core=flag("SCIP_TRAIN_CORE"),
    train_side_only=flag("SCIP_TRAIN_SIDE_ONLY"),
)

input_mode = os.environ.get("SCIP_INPUT_MODE", "features")
if input_mode not in {"features", "raw"}:
    raise ValueError("SCIP_INPUT_MODE must be 'features' or 'raw'")
train_encoder = flag("SCIP_TRAIN_ENCODER")
if input_mode != "raw" and train_encoder:
    raise ValueError("SCIP_TRAIN_ENCODER requires pure raw mode")

model_cfg = SciGlm53Config.from_hf(model_path, sci_projector=settings)
fp8_experts = os.environ.get("SCIP_FP8_EXPERTS")
if fp8_experts:
    model_cfg.fp8_expert_checkpoint = Path(fp8_experts).resolve(strict=True)
text_config = model_cfg.text_config
text_config.dispatcher = os.environ.get("SCIP_DISPATCHER", "deepep")
text_config.ep_size = ep_size
if fp8_experts:
    # Keep native attention/router compilation and run the resident expert GEMMs eagerly.
    text_config.compile_cfg = {
        key: value for key, value in GLM53_MOE_EP_COMPILE_CFG.items() if key != MOE_BLOCK_FORWARD
    }
    text_config.float8_cfg = None
else:
    text_config.compile_cfg = True
    text_config.float8_cfg = Float8Config(
        scaling_granularity_gemm=ScalingGranularity.TILEWISE,
        scaling_granularity_grouped_gemm=ScalingGranularity.TILEWISE,
    )
text_config.lm_loss_cfg = loss_cfg
text_config.attention.sparse_mla_backend = os.environ.get("SCIP_SPARSE_MLA_BACKEND", "flash_mla_cudnn")
text_config.attention.indexer_backend = os.environ.get("SCIP_INDEXER_BACKEND", "tilelang_deepselect")
text_config.attention.indexer_topk_query_chunk_size = 1024
text_config.mtp_config = MTPConfig(
    num_layers=7,
    share_weights=True,
    loss_type="ce",
    loss_scaling_factor=0.1,
    detach_mtp_inputs=False,
    detach_mtp_lm_head_weight=False,
)
text_config.freeze_routers = True

prompt = projector_config["prompt"]
if input_mode == "raw":
    manifest_spec = read_raw_manifest(manifest)
    model_cfg.ts_encoder_package = Path(manifest_spec["encoder"]["package"])
    model_cfg.ts_encoder_train = train_encoder
    dataloader_config = packing.raw_dataloader_config(
        manifest, split, prompt, pack_max_length, cache_dir, pack_chunk_size=pack_chunk_size
    )
    features_json = None
    feature_spec = {
        "encoder": manifest_spec["encoder"],
        "generator": manifest_spec["generator"],
    }
else:
    manifest_spec = scip_dataset.read_manifest(manifest)
    features_json = scip_dataset.features_file(manifest)
    feature_spec = scip_dataset.feature_cache(manifest).spec
    dataloader_config = packing.dataloader_config(
        manifest, split, prompt, pack_max_length, cache_dir, pack_chunk_size=pack_chunk_size
    )

learning_rate = float(os.environ.get("SCIP_LR", "8e-6"))
encoder_learning_rate = float(os.environ.get("SCIP_ENCODER_LR", str(learning_rate)))
lr_type = os.environ.get("SCIP_LR_TYPE", "constant")
lr_min = float(os.environ.get("SCIP_LR_MIN", "1e-6"))
warmup_ratio = float(os.environ.get("SCIP_WARMUP_RATIO", str(packing.WARMUP_RATIO)))
settings.provenance = {
    "learning_rate": learning_rate,
    "encoder_learning_rate": encoder_learning_rate,
    "lr_type": lr_type,
    "lr_min": lr_min,
    "warmup_ratio": warmup_ratio,
    "experiment": experiment_name,
    "task": projector_config.get("task"),
    "base_model_path": str(model_path.resolve()),
    "base_model_revision": os.environ.get("SCIP_MODEL_REVISION"),
    "base_model_config_sha256": hashlib.sha256((model_path / "config.json").read_bytes()).hexdigest(),
    "sparse_mla_backend": text_config.attention.sparse_mla_backend,
    "indexer_backend": text_config.attention.indexer_backend,
    "dispatcher": text_config.dispatcher,
    "pack_max_length": pack_max_length,
    "pack_chunk_size": pack_chunk_size,
    "global_batch_size": global_batch_size,
    "projector_init": raw_init,
    "projector_seed": projector_seed,
    "total_epoch": total_epoch,
    "configured_total_epoch": configured_total_epoch,
    "total_step": total_step,
    "tokenizer_cache": str(cache_dir.resolve()),
    "manifest_revision": manifest_spec["revision"],
    "dataset_json": str(Path(manifest).resolve()),
    "input_mode": input_mode,
    "encoder_training": train_encoder,
    "features_json": str(features_json.resolve()) if features_json is not None else None,
    "feature_encoder": feature_spec.get("encoder"),
    "feature_generator": feature_spec.get("generator"),
    "packing_seed": packing.SEED,
    "sp_size": sp_size,
    "ep_size": ep_size,
    "projector_encoder_parameter_dtype": "float32",
    "raw_time_series_root": manifest_spec.get("time_series_root"),
}
if model_cfg.fp8_expert_checkpoint is not None:
    settings.provenance["fp8_expert_revision"] = model_cfg.fp8_expert_checkpoint.name

optim_cfg = SciTSMuonConfig(
    lr=learning_rate,
    encoder_lr=encoder_learning_rate,
    weight_decay=0.1,
    swap_optimizer=True,
)
lr_cfg = LRConfig(lr_type=lr_type, warmup_ratio=warmup_ratio, lr_min=lr_min)
fsdp_cfg = FSDPConfig(cpu_offload=False, ep_size=ep_size, torch_compile=True)

_first_grad_reduce_done = False


def release_cache_before_first_grad_reduce(
    train_step_info: TrainStepInfo, step: int, epoch: int, total_step: int, total_epoch: int
) -> None:
    global _first_grad_reduce_done
    if not _first_grad_reduce_done:
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        _first_grad_reduce_done = True


def stop_after_committed_checkpoint(
    checkpoint: Path, step: int, epoch: int, total_step: int, total_epoch: int
) -> None:
    """Stop a resume test only after XTuner has committed and synchronized this checkpoint."""
    if stop_after_checkpoint and step == stop_after_checkpoint:
        raise RuntimeError(f"Intentional resume-test stop after committed checkpoint {checkpoint}")


trainer = TrainerConfig(
    model_cfg=model_cfg,
    load_from=str(model_path),
    tokenizer_path=str(model_path),
    strict_load=True,
    optim_cfg=optim_cfg,
    dataloader_cfg=dataloader_config,
    lr_cfg=lr_cfg,
    loss_cfg=loss_cfg,
    fsdp_cfg=fsdp_cfg,
    hooks_config=HooksConfig(
        after_train_step=release_cache_before_first_grad_reduce,
        after_save_dcp=stop_after_committed_checkpoint if stop_after_checkpoint else None,
    ),
    global_batch_size=global_batch_size,
    total_step=total_step,
    intra_layer_micro_batch=intra_layer_micro_batch,
    sp_size=sp_size,
    seed=packing.SEED,
    load_checkpoint_cfg=LoadCheckpointConfig(checkpoint_path=None, offload_optimizer_first_step=True),
    checkpoint_interval=checkpoint_interval or None,
    checkpoint_maxkeep=int(os.environ.get("SCIP_CHECKPOINT_MAXKEEP", "0")) or None,
    hf_interval=int(os.environ.get("SCIP_HF_INTERVAL", "0")) or None,
    hf_max_keep=None,
    work_dir=work_dir,
    log_dir=None,
    profile_memory=False,
    total_epoch=total_epoch,
    profile_time=False,
    debug_skip_save=False,
    exp_tracker="tensorboard",
    snapshot_interval=int(os.environ.get("SCIP_SNAPSHOT_INTERVAL", "0")) or None,
    auto_resume=True,
    async_hf_export=False,
)
