"""CPU-only tests for Qwen3 scientific-projector adaptation; no pretrained model is downloaded."""

import json
from pathlib import Path
import runpy
from typing import Any

import numpy as np
import pytest

torch = pytest.importorskip("torch")
from safetensors.torch import save_file  # noqa: E402
import torch.distributed as dist  # noqa: E402
from torch.distributed.tensor import DTensor, Replicate  # noqa: E402
from xtuner.v1.config import FSDPConfig  # noqa: E402
from xtuner.v1.data_proto import SequenceContext  # noqa: E402
from xtuner.v1.loss import CELossConfig  # noqa: E402
from xtuner.v1.model.dense.qwen3 import Qwen3Dense, Qwen3DenseConfig  # noqa: E402
from xtuner.v1.module.attention import MHAConfig  # noqa: E402

from trainkit import dataset as scip_dataset  # noqa: E402
from trainkit.xtuner_ext import projector  # noqa: E402
from trainkit.xtuner_ext.data import PAYLOAD_MODALITY  # noqa: E402
from trainkit.xtuner_ext.model import SciProjectorSettings, released_settings  # noqa: E402
from trainkit.xtuner_ext.model_qwen3 import SciQwen3DenseConfig  # noqa: E402
from trainkit.xtuner_ext.projector_blocks import whole  # noqa: E402

SPEC = {"kind": "atom", "feature_dim": 3, "hidden_dim": 8, "index_dim": 2, "max_atoms": 4}
HIDDEN_SIZE = 16


@pytest.fixture(autouse=True)
def _xtuner_cpu_memory_profiling(monkeypatch: pytest.MonkeyPatch) -> None:
    """XTuner's loader profiler has GPU-only counters; keep its timing path intact on CPU."""
    if not hasattr(torch.cpu, "reset_peak_memory_stats"):
        monkeypatch.setattr(torch.cpu, "reset_peak_memory_stats", lambda: None, raising=False)
    if not hasattr(torch.cpu, "max_memory_allocated"):
        monkeypatch.setattr(torch.cpu, "max_memory_allocated", lambda: 0, raising=False)
    if not torch.cuda.is_available():
        # BaseModel._load_params synchronizes an accelerator unconditionally after CPU copies too.
        monkeypatch.setattr(torch.accelerator, "synchronize", lambda device=None: None)


def _base_config() -> Qwen3DenseConfig:
    return Qwen3DenseConfig(
        vocab_size=32,
        max_position_embeddings=32,
        pad_token_id=0,
        bos_token_id=1,
        eos_token_id=2,
        num_hidden_layers=1,
        max_window_layers=1,
        hidden_size=HIDDEN_SIZE,
        intermediate_size=32,
        rms_norm_eps=1e-6,
        hidden_act="silu",
        attention=MHAConfig(
            num_attention_heads=2,
            num_key_value_heads=1,
            head_dim=8,
            qk_norm=True,
            attn_impl="eager_attention",
        ),
        tie_word_embeddings=False,
        compile_cfg=False,
    )


def _settings(weights: Path, *, random_init: bool = True, seed: int = 17) -> SciProjectorSettings:
    return SciProjectorSettings(
        spec=SPEC,
        output_dim=HIDDEN_SIZE,
        weights=weights,
        random_init=random_init,
        seed=seed,
        initialized_from={"method": "random" if random_init else "released", "seed": seed},
        provenance={"base_model_path": "/artificial/Qwen3-8B"},
        export={
            "component_type": "scientific_projector",
            "task": "timeseries/test",
            "weights": "projector.safetensors",
            "projector": SPEC,
            "output_dim": HIDDEN_SIZE,
            "base_model": "Qwen/Qwen3-8B",
            "prompt": {"system": "test", "names": [["signal"]]},
            "scientific_inputs": {"feature_dim": 3},
        },
    )


def _sci_config(settings: SciProjectorSettings) -> SciQwen3DenseConfig:
    base = _base_config()
    return SciQwen3DenseConfig(
        **{name: getattr(base, name) for name in type(base).model_fields},
        sci_projector=settings,
    )


def _write_release(directory: Path) -> Path:
    directory.mkdir()
    weights = projector.random_state(SPEC, HIDDEN_SIZE, seed=99)
    save_file(weights, str(directory / "projector.safetensors"))
    (directory / "config.json").write_text(
        json.dumps(
            {
                "component_type": "scientific_projector",
                "task": "timeseries/test",
                "weights": "projector.safetensors",
                "projector": SPEC,
                "output_dim": HIDDEN_SIZE,
                "base_model": "Qwen/Qwen3-8B",
                "prompt": {"system": "test", "names": [["signal"]]},
                "scientific_inputs": {"feature_dim": 3},
            }
        ),
        encoding="utf-8",
    )
    return directory


def _write_base_checkpoint(directory: Path) -> tuple[Qwen3Dense, dict[str, torch.Tensor]]:
    directory.mkdir()
    source = _base_config().build()
    state: dict[str, torch.Tensor] = {}
    for name, tensor in source.state_dict().items():
        keys = source.to_hf_key_list(name)
        assert len(keys) == 1
        state[keys[0]] = tensor.detach().cpu().contiguous()
    save_file(state, str(directory / "model.safetensors"))
    return source, state


def _sequence_context() -> SequenceContext:
    # Three placeholders belong to two objects, so their position identities must be [0, 1, 0].
    ids = torch.tensor([[1, 4, 5, 6, 7, 2]])
    ctx = SequenceContext.from_input_ids((ids[:, :-1],), device="cpu")
    ctx.pixel_values = torch.tensor(
        [[0.1, 0.2, 0.3], [0.4, 0.5, 0.6], [0.7, 0.8, 0.9]], dtype=torch.float32
    )
    ctx.num_img_tokens = [[2, 1]]
    ctx.mm_token_type_ids = torch.tensor(
        [[0, PAYLOAD_MODALITY, PAYLOAD_MODALITY, PAYLOAD_MODALITY, 0]], dtype=torch.long
    )
    return ctx


def _ce_context(ctx: SequenceContext) -> Any:
    shifted_labels = torch.tensor([[4, 5, 6, 7, 2]])
    loss_cfg = CELossConfig(mode="eager")
    loss_ctx = loss_cfg.build(data={"shifted_labels": shifted_labels}, sp_mesh=None)
    return loss_cfg.loss_ctx_cls.build_batches([loss_ctx])[0]


def test_config_has_no_glm_vision_mtp_or_moe_fields(tmp_path: Path) -> None:
    forbidden = {
        "vision_config",
        "projector_config",
        "text_config",
        "freeze_vision",
        "freeze_projector",
        "freeze_language",
        "only_llm_forward",
        "mtp_config",
        "n_routed_experts",
        "dispatcher",
        "ep_size",
        "freeze_routers",
    }
    assert forbidden.isdisjoint(SciQwen3DenseConfig.model_fields)
    bad = _settings(tmp_path / "unused.safetensors")
    bad.output_dim = HIDDEN_SIZE + 1
    with pytest.raises(ValueError, match="output_dim"):
        _sci_config(bad).build()


def test_constructor_freezes_qwen_and_only_projector_trains(tmp_path: Path) -> None:
    model = _sci_config(_settings(tmp_path / "unused.safetensors")).build()
    trainable = {name for name, parameter in model.named_parameters() if parameter.requires_grad}
    expected = {
        f"sci_projector.{name}" for name, parameter in model.sci_projector.named_parameters() if parameter.requires_grad
    }
    assert trainable == expected
    assert trainable
    assert all(not parameter.requires_grad for parameter in model.embed_tokens.parameters())
    assert all(not parameter.requires_grad for parameter in model.layers.parameters())
    assert all(not parameter.requires_grad for parameter in model.norm.parameters())
    assert all(not parameter.requires_grad for parameter in model.lm_head.parameters())
    assert all(parameter.dtype == torch.float32 for parameter in model.sci_projector.parameters())


def test_placeholder_replacement_forward_and_backward_reaches_only_projector(tmp_path: Path) -> None:
    torch.manual_seed(5)
    model = _sci_config(_settings(tmp_path / "unused.safetensors")).build()
    ctx = _sequence_context()
    values = ctx.pixel_values
    assert values is not None
    expected_payload = model.sci_projector(values, torch.tensor([0, 1, 0]), None)
    prepared = model._prepare_llm_inputs(ctx)
    mask = ctx.mm_token_type_ids == PAYLOAD_MODALITY
    torch.testing.assert_close(prepared[mask], expected_payload)
    torch.testing.assert_close(prepared[~mask], model.embed_tokens(ctx.input_ids)[~mask])
    assert prepared.requires_grad

    layer_inputs: list[torch.Tensor] = []

    def capture_input(module: torch.nn.Module, args: tuple[Any, ...]) -> None:
        hidden = args[0]
        hidden.retain_grad()
        layer_inputs.append(hidden)

    handle = model.layers["0"].register_forward_pre_hook(capture_input)
    try:
        output = model(ctx, {"lm": _ce_context(ctx)})
        assert output.loss is not None and torch.isfinite(output.loss)
        output.loss.backward()
    finally:
        handle.remove()

    assert len(layer_inputs) == 1
    input_grad = layer_inputs[0].grad
    assert input_grad is not None
    assert torch.isfinite(input_grad).all()
    assert input_grad[mask].abs().sum() > 0
    assert model.sci_projector.layers[1].weight.grad is not None
    assert model.sci_projector.layers[1].weight.grad.abs().sum() > 0
    assert model.sci_projector.atom_index.weight.grad is not None
    assert model.sci_projector.atom_index.weight.grad[:2].abs().sum() > 0
    for name, parameter in model.named_parameters():
        if not name.startswith("sci_projector."):
            assert parameter.grad is None, name


def test_strict_base_and_released_projector_loading(tmp_path: Path) -> None:
    source, base_state = _write_base_checkpoint(tmp_path / "base")
    release = _write_release(tmp_path / "release")
    settings = released_settings(release)
    model = _sci_config(settings).build()
    with torch.no_grad():
        model.embed_tokens.weight.zero_()

    loaded, unloaded, missing = model.from_hf(tmp_path / "base", strict=True)
    assert loaded == set(source.state_dict())
    assert not unloaded and not missing
    for name, expected in source.state_dict().items():
        torch.testing.assert_close(model.state_dict()[name], expected)
    expected_projector = projector.read_state(release / "projector.safetensors")
    for name, expected in expected_projector.items():
        torch.testing.assert_close(model.sci_projector.state_dict()[name], expected)
    with pytest.raises(ValueError, match="must load strictly"):
        model.from_hf(tmp_path / "base", strict=False)

    broken_dir = tmp_path / "broken"
    broken_dir.mkdir()
    broken = dict(base_state)
    broken.pop("model.embed_tokens.weight")
    save_file(broken, str(broken_dir / "model.safetensors"))
    with pytest.raises(RuntimeError, match="Missing keys"):
        model.from_hf(broken_dir, strict=True)

    unexpected_dir = tmp_path / "unexpected"
    unexpected_dir.mkdir()
    save_file({**base_state, "not_a_qwen_weight": torch.ones(1)}, str(unexpected_dir / "model.safetensors"))
    with pytest.raises(RuntimeError, match="Unexpected keys"):
        model.from_hf(unexpected_dir, strict=True)


def test_seeded_random_initialization_and_projector_only_export(tmp_path: Path) -> None:
    _write_base_checkpoint(tmp_path / "base")
    release = _write_release(tmp_path / "release")
    settings = released_settings(release, random_init=True, seed=123)
    # A random run must not read the released weights, even when the path does not exist.
    settings.weights = tmp_path / "does-not-exist.safetensors"
    settings.provenance = {"base_model_path": str((tmp_path / "base").resolve())}
    model = _sci_config(settings).build()
    model.from_hf(tmp_path / "base", strict=True)
    expected = projector.random_state(SPEC, HIDDEN_SIZE, seed=123)
    for name, tensor in model.sci_projector.state_dict().items():
        torch.testing.assert_close(tensor, expected[name])

    export_dir = tmp_path / "checkpoint-7"
    model.save_hf(export_dir)
    assert {path.name for path in export_dir.iterdir()} == {"config.json", "projector.safetensors"}
    exported = projector.read_state(export_dir / "projector.safetensors")
    assert set(exported) == set(model.sci_projector.state_dict())
    assert "model.embed_tokens.weight" not in exported
    assert "lm_head.weight" not in exported
    assert "norm.weight" not in exported
    config = json.loads((export_dir / "config.json").read_text(encoding="utf-8"))
    assert config["format_version"] == "sage-projector-v1"
    assert config["base_model"] == "Qwen/Qwen3-8B"
    assert config["output_dim"] == HIDDEN_SIZE
    assert config["training_step"] == 7
    assert config["training"]["initialized_from"]["method"] == "random"
    assert config["training"]["initialized_from"]["seed"] == 123
    assert config["training"]["base_model_path"] == str((tmp_path / "base").resolve())
    assert config["training"]["trainable_parameters"] == projector.parameter_count(
        model.sci_projector, trainable_only=True
    )


@pytest.fixture
def gloo_process_group(tmp_path: Path) -> Any:
    init_file = tmp_path / "gloo-init"
    init_file.touch()
    dist.init_process_group("gloo", init_method=init_file.as_uri(), rank=0, world_size=1)
    yield
    dist.destroy_process_group()


def test_real_cpu_fully_shard_keeps_projector_fp32_replicated_and_trainable(
    gloo_process_group: Any, tmp_path: Path
) -> None:
    _write_base_checkpoint(tmp_path / "base")
    release = _write_release(tmp_path / "release")
    settings = released_settings(release, random_init=True, seed=321)
    model = _sci_config(settings).build()
    model.fully_shard(
        FSDPConfig(
            param_dtype=torch.bfloat16,
            reduce_dtype=torch.float32,
            recompute_ratio=0,
            torch_compile=False,
        )
    )
    trainable = {name for name, parameter in model.named_parameters() if parameter.requires_grad}
    assert trainable and all(name.startswith("sci_projector.") for name in trainable)
    for parameter in model.sci_projector.parameters():
        assert isinstance(parameter, DTensor)
        assert parameter.dtype == torch.float32
        assert all(isinstance(placement, Replicate) for placement in parameter.placements)
        whole(parameter)

    # Match TrainEngine's real order: shard first, then strictly load the base and initialize the projector.
    loaded, unloaded, missing = model.from_hf(tmp_path / "base", strict=True)
    assert loaded and not unloaded and not missing
    assert all(not name.startswith("sci_projector.") for name in loaded)
    expected = projector.random_state(SPEC, HIDDEN_SIZE, seed=321)
    for name, tensor in model.sci_projector.state_dict(keep_vars=True).items():
        torch.testing.assert_close(whole(tensor), expected[name])


def test_recipe_defaults_and_real_qwen_provenance(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    model_dir = tmp_path / "qwen3"
    model_dir.mkdir()
    _base_config().hf_config.save_pretrained(model_dir)
    release = _write_release(tmp_path / "release")
    release_config = json.loads((release / "config.json").read_text(encoding="utf-8"))
    release_config["base_model"] = "stale-architecture-source-label"
    (release / "config.json").write_text(json.dumps(release_config), encoding="utf-8")

    features = tmp_path / "data" / "features"
    features.mkdir(parents=True)
    np.save(features / "offsets.npy", np.array([0, 2], dtype=np.int64))
    np.save(features / "nodes.npy", np.ones((2, 3), dtype=np.float32))
    (features / "features.json").write_text(
        json.dumps({"feature_dim": 3, "encoder": {"name": "test"}, "generator": {"test": True}}),
        encoding="utf-8",
    )
    (tmp_path / "data" / "train.jsonl").write_text("", encoding="utf-8")
    manifest = tmp_path / "data" / "dataset.json"
    manifest.write_text(
        json.dumps(
            {
                "schema": scip_dataset.SCHEMA,
                "revision": "qwen-recipe-test",
                "features": "features/features.json",
                "splits": {"train": ["train.jsonl"]},
            }
        ),
        encoding="utf-8",
    )

    for name in (
        "SCIP_SP_SIZE",
        "SCIP_EP_SIZE",
        "SCIP_PROJECTOR_SHA256",
        "SCIP_TRAIN_CORE",
        "SCIP_TRAIN_SIDE_ONLY",
        "SCIP_SOURCE_REPO",
        "SCIP_SOURCE_REVISION",
        "SCIP_SOURCE_PATH",
        "SCIP_STOP_AFTER_CHECKPOINT",
    ):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("SCIP_MODEL_PATH", str(model_dir))
    monkeypatch.setenv("SCIP_MANIFEST", str(manifest))
    monkeypatch.setenv("SCIP_PROJECTOR", str(release))
    monkeypatch.setenv("SCIP_PACK_MAX_LENGTH", "128")
    monkeypatch.setenv("SCIP_GLOBAL_BATCH_SIZE", "1")
    monkeypatch.setenv("SCIP_PROJECTOR_INIT", "random")
    monkeypatch.setenv("SCIP_PROJECTOR_SEED", "20261202")
    monkeypatch.setenv("XTUNER_WORK_DIR", str(tmp_path / "work"))

    recipe_path = Path(__file__).parents[1] / "recipes" / "qwen3_projector_sft.py"
    namespace = runpy.run_path(str(recipe_path))
    trainer = namespace["trainer"]
    model_cfg = namespace["model_cfg"]
    fsdp_cfg = namespace["fsdp_cfg"]
    optim_cfg = namespace["optim_cfg"]
    settings = namespace["settings"]
    assert isinstance(model_cfg, SciQwen3DenseConfig)
    assert trainer.strict_load and trainer.sp_size == 1
    assert fsdp_cfg.ep_size == 1 and not fsdp_cfg.torch_compile
    assert fsdp_cfg.param_dtype == torch.bfloat16 and fsdp_cfg.reduce_dtype == torch.bfloat16
    assert model_cfg.compile_cfg is False and model_cfg.float8_cfg is None
    assert isinstance(model_cfg.lm_loss_cfg, CELossConfig)
    assert optim_cfg.lr == 8e-6 and optim_cfg.weight_decay == 0.1
    assert optim_cfg.momentum == 0.95 and optim_cfg.betas == (0.9, 0.95)
    assert optim_cfg.adjust_lr == "rms_norm" and not optim_cfg.use_triton and optim_cfg.swap_optimizer
    assert settings.random_init and settings.seed == 20261202
    assert settings.export["base_model"] == "Qwen/Qwen3-8B"
    assert settings.provenance["base_model_path"] == str(model_dir.resolve())
    assert settings.provenance["base_model_type"] == "qwen3"
    assert settings.provenance["base_model_architectures"] == ["Qwen3ForCausalLM"]
    assert settings.provenance["base_model_hidden_size"] == HIDDEN_SIZE
    assert settings.provenance["sp_size"] == 1 and settings.provenance["ep_size"] == 1
    assert settings.provenance["manifest_revision"] == "qwen-recipe-test"
    assert trainer.hooks_config.after_save_dcp is None

    monkeypatch.setenv("SCIP_CHECKPOINT_INTERVAL", "5")
    monkeypatch.setenv("SCIP_STOP_AFTER_CHECKPOINT", "2")
    with pytest.raises(ValueError, match="positive multiple"):
        runpy.run_path(str(recipe_path))

    monkeypatch.setenv("SCIP_CHECKPOINT_INTERVAL", "1")
    monkeypatch.setenv("SCIP_STOP_AFTER_CHECKPOINT", "1")
    interrupted = runpy.run_path(str(recipe_path))
    hook = interrupted["stop_after_committed_checkpoint"]
    hook(Path("unused"), 0, 0, 3, 1)
    with pytest.raises(RuntimeError, match="Intentional resume-test stop after committed checkpoint"):
        hook(Path("checkpoint-1"), 1, 1, 3, 1)
